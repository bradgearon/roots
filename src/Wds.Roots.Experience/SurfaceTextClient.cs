// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Globalization;
using System.Text;
using Wds.Roots.Api.LanguageDetection;
using Wds.Roots.Api.Surface;

internal sealed class SurfaceTextClient : IAsyncDisposable
{
    private const int ParallelTranslations=4;
    private readonly object gate=new();
    private readonly SemaphoreSlim classifySignal=new(0,1),translateSignal=new(0,ParallelTranslations),deliverySignal=new(0,1);
    private readonly CancellationTokenSource stop;
    private readonly SurfaceCommandWriter native;
    private readonly string target;
    private readonly string? ocrProfile;
    private readonly SurfaceTranslationSocket socket;
    private readonly Task classifier,delivery;
    private readonly Task[] workers;
    private record Classification(bool Original,string? Source,double Priority);
    private record Work(SurfaceTextPacket Request,Classification Language,CancellationTokenSource Deadline);
    private readonly Dictionary<ulong,Work> active=new();
    private readonly HashSet<string> activeTexts=new(StringComparer.Ordinal);
    private readonly Dictionary<string,Classification> labels=new(StringComparer.Ordinal);
    private readonly Queue<string> labelOrder=new();
    private long lastReport,lastFailureReport,requests,translated,unchanged,retries,stale,classified;
    private Dictionary<ulong,SurfaceTextPacket>? incoming;
    private string sceneSource="",incomingSource="";
    private Dictionary<ulong,SurfaceTextPacket> scene=new();
    private readonly Dictionary<ulong,byte> completed=new();
    private readonly Dictionary<ulong,long> retryAt=new();
    private readonly Dictionary<string,(byte Kind,string Text)> cache=new(StringComparer.Ordinal);
    private readonly Queue<string> cacheOrder=new();

    public SurfaceTextClient(SurfaceCommandWriter native,string target,string tokenPath,CancellationToken ct,string? ocrProfile=null)
    {
        if(!SurfaceWire.LanguageValid(target))throw new ArgumentException("Invalid target language.");
        this.native=native;this.target=target;this.ocrProfile=ocrProfile;
        stop=CancellationTokenSource.CreateLinkedTokenSource(ct);
        socket=new SurfaceTranslationSocket(tokenPath,stop.Token);
        classifier=Task.Run(ClassifyAsync);delivery=Task.Run(DeliveryAsync);
        workers=Enumerable.Range(0,ParallelTranslations).Select(_=>Task.Run(TranslateAsync)).ToArray();
    }
    public bool Consume(string line)
    {
        if(!line.StartsWith('@'))return false;
        if(line=="@begin"||line.StartsWith("@begin\t",StringComparison.Ordinal)){
            incoming=new();incomingSource="";
            if(line.Length>6){
                var source=line.Split('\t');
                if(source.Length!=4||!uint.TryParse(source[1],NumberStyles.None,CultureInfo.InvariantCulture,out _)||
                   !ulong.TryParse(source[2],NumberStyles.None,CultureInfo.InvariantCulture,out _)||
                   !ulong.TryParse(source[3],NumberStyles.None,CultureInfo.InvariantCulture,out _))
                    throw new InvalidDataException("Invalid presentation source.");
                incomingSource=line[7..];
            }
            return true;
        }
        if(line=="@end"){
            if(incoming==null)throw new InvalidDataException("Missing scene start.");
            lock(gate){
                var previous=scene;scene=incoming;incoming=null;
                // A brief OCR miss within the same window is not a reason to
                // cancel translation. Finish and cache it even if the element
                // briefly disappears. Actual foreground changes still cancel.
                bool sourceChanged=incomingSource.Length>0&&sceneSource!=incomingSource;
                sceneSource=incomingSource;
                if(sourceChanged)foreach(var work in active.Values)work.Deadline.Cancel();
                foreach(var id in completed.Keys.Where(id=>!scene.TryGetValue(id,out var current)||
                    !previous.TryGetValue(id,out var prior)||!SameText(prior,current)).ToArray())
                    completed.Remove(id);
                foreach(var id in retryAt.Keys.Where(id=>!scene.ContainsKey(id)).ToArray())retryAt.Remove(id);
            }
            WakeClassification();WakeTranslations();WakeDelivery();return true;
        }
        if(incoming==null||line.Length>18000||incoming.Count>=256)throw new InvalidDataException("Invalid scene item.");
        var p=line.Split('\t');
        if(p.Length!=10||p[0]!="@item")throw new InvalidDataException("Unknown scene item.");
        static int I(string s)=>int.Parse(s,CultureInfo.InvariantCulture);
        static uint U(string s)=>uint.Parse(s,NumberStyles.None,CultureInfo.InvariantCulture);
        var packet=new SurfaceTextPacket(SurfaceWire.Observe,ulong.Parse(p[1],CultureInfo.InvariantCulture),
            I(p[2]),I(p[3]),I(p[4]),I(p[5]),ushort.Parse(p[6],CultureInfo.InvariantCulture),
            U(p[7]),U(p[8]),target,new UTF8Encoding(false,true).GetString(Convert.FromHexString(p[9])));
        // Validate before queuing; malformed presentation input is never written to the Tree.
        _=SurfaceWire.EncodeText(packet);
        if(!incoming.TryAdd(packet.Element,packet))throw new InvalidDataException("Repeated scene element.");
        return true;
    }
    private static bool SameText(SurfaceTextPacket a,SurfaceTextPacket b)=>a.Text==b.Text&&a.Language==b.Language;
    private static bool Kana(string s)=>s.Any(c=>c is >= '\u3041' and <= '\u3096' or >= '\u30a1' and <= '\u30fa');
    private static bool Cjk(string s)=>s.Any(c=>c is >= '\u3040' and <= '\u30ff' or >= '\u3400' and <= '\u9fff');
    private void WakeClassification(){try{classifySignal.Release();}catch(SemaphoreFullException){}}
    private void WakeTranslations(){for(int i=0;i<ParallelTranslations;++i)try{translateSignal.Release();}catch(SemaphoreFullException){break;}}
    private void WakeDelivery(){try{deliverySignal.Release();}catch(SemaphoreFullException){}}
    private void Remember(string text,(byte Kind,string Text) result){
        if(cache.TryAdd(text,result))cacheOrder.Enqueue(text);else cache[text]=result;
        while(cache.Count>2048&&cacheOrder.Count>0)cache.Remove(cacheOrder.Dequeue());
    }
    private void RememberLabel(string text,Classification result){
        if(labels.TryAdd(text,result))labelOrder.Enqueue(text);else labels[text]=result;
        while(labels.Count>2048&&labelOrder.Count>0)labels.Remove(labelOrder.Dequeue());
    }
    private async Task ClassifyAsync()
    {
        var ct=stop.Token;
        bool warned=false;
        try{
            // Load the existing pinned model without waiting for a game crop.
            try{await FastTextLanguageDetectionService.Shared.DetectAsync("Language detector initialization.",ct);}
            catch(OperationCanceledException) when(ct.IsCancellationRequested){return;}
            catch(Exception){warned=true;Console.Error.WriteLine("Surface: language detector unavailable; using script and automatic source fallback");}
            while(!ct.IsCancellationRequested){
                SurfaceTextPacket? request;
                lock(gate)request=scene.Values.Where(p=>!labels.ContainsKey(p.Text)&&!cache.ContainsKey(p.Text))
                    .OrderByDescending(p=>target!="ja"&&Cjk(p.Text)).ThenBy(p=>p.Y).ThenBy(p=>p.X).ThenBy(p=>p.Element).FirstOrDefault();
                if(request==null){await classifySignal.WaitAsync(ct);continue;}
                var text=request.Text;
                Classification classification;
                bool kana=Kana(text),compact=SurfaceShortLabel.IsCompact(text);
                string? hint=SurfaceShortLabel.SourceHint(text,ocrProfile,(request.Element&1UL)!=0);
                try{
                    if(!text.Any(char.IsLetter))classification=new(true,null,2);
                    else{
                        var detector=FastTextLanguageDetectionService.Shared;
                        var detected=compact&&detector is FastTextLanguageDetectionService fastText
                            ?await fastText.DetectSurfaceAsync(text,ct):await detector.DetectAsync(text,ct);
                        bool reliable=detected.Language!="und"&&SurfaceWire.LanguageValid(detected.Language)&&
                            (detected.Reliable||(text.Count(char.IsLetter)>=3&&detected.Confidence>=.85));
                        string? source=kana?"ja":hint??(reliable?detected.Language:null);
                        if(source==target)
                            classification=new(true,null,2);
                        else{
                            // Short CJK is a legitimate UI word even when
                            // language confidence is intrinsically ambiguous.
                            double priority=kana?1.0:compact ? .90:reliable?Math.Clamp(detected.Confidence,.7,1):Cjk(text) ? .65 : .2;
                            classification=new(false,source,priority);
                        }
                    }
                }catch(OperationCanceledException) when(ct.IsCancellationRequested){break;}
                catch(Exception){
                    if(!warned){warned=true;Console.Error.WriteLine("Surface: language scoring failed; using automatic source fallback");}
                    string? source=kana?"ja":hint;
                    classification=new(!text.Any(char.IsLetter)||source==target,source,kana?1:compact ? .90 : Cjk(text) ? .65 : .2);
                }
                lock(gate){
                    RememberLabel(text,classification);++classified;
                    if(classification.Original)Remember(text,(SurfaceWire.Original,""));
                }
                // A high-score result is immediately visible to every
                // translation worker; scoring the rest never waits on PLaMo.
                WakeTranslations();WakeDelivery();
                Report();
            }
        }catch(OperationCanceledException) when(ct.IsCancellationRequested){}
    }
    private Work? Reserve(out long? retryDeadline){
        lock(gate){
            long now=Environment.TickCount64;
            var candidates=scene.Values.Where(p=>!completed.ContainsKey(p.Element)&&!cache.ContainsKey(p.Text)&&
                !active.ContainsKey(p.Element)&&!activeTexts.Contains(p.Text)).ToArray();
            retryDeadline=null;
            bool unscored=candidates.Any(p=>!labels.ContainsKey(p.Text));
            foreach(var p in candidates.Where(p=>labels.ContainsKey(p.Text))
                .OrderByDescending(p=>labels[p.Text].Priority).ThenBy(p=>p.Y).ThenBy(p=>p.X).ThenBy(p=>p.Element)){
                var label=labels[p.Text];
                if(label.Original){Remember(p.Text,(SurfaceWire.Original,""));WakeDelivery();continue;}
                if(unscored&&label.Priority<.7)continue;
                if(retryAt.TryGetValue(p.Element,out long until)&&until>now){
                    retryDeadline=retryDeadline.HasValue?Math.Min(retryDeadline.Value,until):until;
                    continue;
                }
                var deadline=CancellationTokenSource.CreateLinkedTokenSource(stop.Token);
                deadline.CancelAfter(TimeSpan.FromSeconds(45));
                Work work=new(p,label,deadline);
                active[p.Element]=work;activeTexts.Add(p.Text);return work;
            }
            return null;
        }
    }
    private bool Live(SurfaceTextPacket request){
        lock(gate)return scene.TryGetValue(request.Element,out var current)&&SameText(current,request)&&!completed.ContainsKey(request.Element);
    }
    private async Task<bool> DeliverAsync(SurfaceTextPacket request,(byte Kind,string Text) result,CancellationToken ct){
        if(!Live(request))return false;
        if(result.Kind==SurfaceWire.Translated){
            string text="T\t"+request.Element.ToString(CultureInfo.InvariantCulture)+"\t"+
                Convert.ToHexString(Encoding.UTF8.GetBytes(result.Text));
            await native.SendAsync(text,ct);
        }else if(result.Kind==SurfaceWire.Original){
            await native.SendAsync("O\t"+request.Element.ToString(CultureInfo.InvariantCulture),ct);
        }
        lock(gate){
            if(scene.TryGetValue(request.Element,out var current)&&SameText(current,request))completed[request.Element]=result.Kind;
            retryAt.Remove(request.Element);
        }
        return true;
    }
    // Cached results fan out to all currently matching elements without
    // consuming any of the four active network/inference workers.
    private async Task DeliveryAsync(){
        var ct=stop.Token;
        try{
            while(!ct.IsCancellationRequested){
                SurfaceTextPacket? p;
                (byte Kind,string Text) result=default;
                lock(gate){
                    p=scene.Values.FirstOrDefault(x=>!completed.ContainsKey(x.Element)&&cache.ContainsKey(x.Text));
                    if(p!=null)result=cache[p.Text];
                }
                if(p==null){await deliverySignal.WaitAsync(ct);continue;}
                if(await DeliverAsync(p,result,ct))
                    lock(gate){if(result.Kind==SurfaceWire.Translated)++translated;else ++unchanged;}
            }
        }catch(OperationCanceledException) when(ct.IsCancellationRequested){}
        catch(IOException ex){Console.Error.WriteLine("Surface: delivery stopped: "+ex.GetType().Name);stop.Cancel();}
    }
    private void Report(){
        long now=Environment.TickCount64;
        lock(gate){
            if(now-lastReport<1000)return;lastReport=now;
            int ready=scene.Values.Count(p=>!completed.ContainsKey(p.Element)&&!active.ContainsKey(p.Element)&&labels.ContainsKey(p.Text));
            Console.WriteLine($"Surface translation: {scene.Count} visible; {completed.Count} resolved; scored {classified}; ready {ready}; active {active.Count}; requests {requests}; translated {translated}; original {unchanged}; retries {retries}; stale {stale}.");
        }
    }
    private async Task TranslateAsync(){
        var ct=stop.Token;
        try{
            while(!ct.IsCancellationRequested){
                var work=Reserve(out long? retryDeadline);
                if(work==null){
                    // Scene changes, scoring, and model replies signal the
                    // queue. A failed item has one explicit retry deadline.
                    // Never rescan the queue on a fixed polling interval.
                    if(retryDeadline is long due){
                        long remaining=Math.Max(0,due-Environment.TickCount64);
                        if(remaining>0)await translateSignal.WaitAsync(TimeSpan.FromMilliseconds(remaining),ct);
                    }else await translateSignal.WaitAsync(ct);
                    continue;
                }
                var p=work.Request;
                try{
                    lock(gate)++requests;
                    var response=await socket.RequestAsync(p,work.Language.Source,work.Deadline.Token);
                    if(response.Kind==SurfaceWire.Retry)throw new IOException("Translation retry requested.");
                    lock(gate){
                        Remember(p.Text,(response.Kind,response.Text));
                        if(!scene.Values.Any(current=>SameText(current,p)))++stale;
                    }
                    WakeDelivery();
                }catch(OperationCanceledException) when(ct.IsCancellationRequested){break;}
                 catch(Exception ex){
                    lock(gate){
                        var matching=scene.Values.Where(current=>SameText(current,p)&&!completed.ContainsKey(current.Element)).ToArray();
                        long now=Environment.TickCount64;
                        if(!work.Deadline.IsCancellationRequested&&matching.Length>0&&(lastFailureReport==0||now-lastFailureReport>=5000)){
                            lastFailureReport=now;
                            Console.Error.WriteLine("Surface: translation request failed: "+ex.GetType().Name);
                        }
                        if(matching.Length>0){
                            ++retries;
                            foreach(var item in matching)retryAt[item.Element]=Environment.TickCount64+3000;
                        }else ++stale;
                    }
                }finally{
                    lock(gate){active.Remove(p.Element);activeTexts.Remove(p.Text);}
                    work.Deadline.Dispose();WakeTranslations();Report();
                }
            }
        }catch(OperationCanceledException) when(ct.IsCancellationRequested){}
    }
    public async ValueTask DisposeAsync(){
        stop.Cancel();WakeClassification();WakeTranslations();WakeDelivery();
        try{await Task.WhenAll(workers.Append(classifier).Append(delivery));}catch(OperationCanceledException){}
        finally{await socket.DisposeAsync();classifySignal.Dispose();translateSignal.Dispose();deliverySignal.Dispose();stop.Dispose();}
    }
}
