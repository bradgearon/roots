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
    private readonly SurfaceTranslationSocket socket;
    private readonly ILanguageDetectionService detector;
    private readonly Task classifier,delivery;
    private readonly FastTextLanguageDetectionService languageDetector=new();
    private readonly Task[] workers;
    private record Classification(bool Original,string? Source,double Priority);
    private record Work(SurfaceTextPacket Request,Classification Language,CancellationTokenSource Deadline);
    private readonly Dictionary<ulong,Work> active=new();
    private readonly HashSet<string> activeTexts=new(StringComparer.Ordinal);
    private readonly Dictionary<string,Classification> labels=new(StringComparer.Ordinal);
    private readonly Queue<string> labelOrder=new();
    private long lastReport,lastFailureReport,requests,translated,unchanged,retries,stale,classified,deliveryBatches,deliveredContent;
    private Dictionary<ulong,SurfaceTextPacket>? incoming;
    private string sceneSource="",incomingSource="";
    private Dictionary<ulong,SurfaceTextPacket> scene=new();
    private readonly Dictionary<ulong,byte> completed=new();
    private readonly Dictionary<string,long> visibleSince=new(StringComparer.Ordinal);
    private long classificationMs,requestMs,requestCount,queueMs;
    private readonly Dictionary<ulong,long> retryAt=new();
    private readonly Dictionary<string,(byte Kind,string Text)> cache=new(StringComparer.Ordinal);
    private readonly Queue<string> cacheOrder=new();

    public SurfaceTextClient(SurfaceCommandWriter native,string target,string tokenPath,CancellationToken ct,Uri? endpoint=null,ILanguageDetectionService? detector=null)
    {
        if(!SurfaceWire.LanguageValid(target))throw new ArgumentException("Invalid target language.");
        this.native=native;this.target=target;
        stop=CancellationTokenSource.CreateLinkedTokenSource(ct);
        socket=new SurfaceTranslationSocket(tokenPath,stop.Token,endpoint);
        this.detector=detector??FastTextLanguageDetectionService.Shared;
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
        if(line=="@end"){CommitScene();return true;}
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
    public bool ConsumeBinary(ReadOnlySpan<byte> frame)
    {
        switch(SurfaceNativePipe.Type(frame)){
            case SurfaceNativePipe.SceneBegin:
                if(incoming!=null)throw new InvalidDataException("Overlapping native scenes.");
                var source=SurfaceNativePipe.ReadSceneBegin(frame);
                incoming=new();incomingSource=FormattableString.Invariant($"{source.Pid}\t{source.Created}\t{source.Window}");return true;
            case SurfaceNativePipe.SceneItem:
                if(incoming==null||incoming.Count>=256)throw new InvalidDataException("Invalid scene item.");
                var p=SurfaceNativePipe.ReadSceneItem(frame,target);
                if(!incoming.TryAdd(p.Element,p))throw new InvalidDataException("Repeated scene element.");return true;
            case SurfaceNativePipe.SceneEnd:
                SurfaceNativePipe.CheckSceneEnd(frame);CommitScene();return true;
            default:return false;
        }
    }
    private void CommitScene()
    {
            if(incoming==null)throw new InvalidDataException("Missing scene start.");
            lock(gate){
                var previous=scene;scene=incoming;incoming=null;
                long now=Environment.TickCount64;
                var visibleTexts=scene.Values.Select(x=>x.Text).ToHashSet(StringComparer.Ordinal);
                foreach(var text in visibleSince.Keys.Where(x=>!visibleTexts.Contains(x)).ToArray())visibleSince.Remove(text);
                foreach(var text in visibleTexts)visibleSince.TryAdd(text,now);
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
            WakeClassification();WakeTranslations();WakeDelivery();

    }
    private static bool SameText(SurfaceTextPacket a,SurfaceTextPacket b)=>a.Text==b.Text&&a.Language==b.Language;
    private static bool HasLetter(string text){
        foreach(var rune in text.EnumerateRunes())if(Rune.IsLetter(rune))return true;
        return false;
    }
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
            try{languageDetector.DetectSurface("Language detector initialization.",ct);}
            catch(OperationCanceledException) when(ct.IsCancellationRequested){return;}
            catch(Exception){warned=true;Console.Error.WriteLine("Surface: language detector unavailable; using automatic source fallback");}
            while(!ct.IsCancellationRequested){
                SurfaceTextPacket? request;
                lock(gate)request=scene.Values.Where(p=>!labels.ContainsKey(p.Text)&&!cache.ContainsKey(p.Text))
                    .OrderByDescending(p=>p.Element).FirstOrDefault();
                if(request==null){await classifySignal.WaitAsync(ct);continue;}
                var text=request.Text;
                long classificationStarted=Environment.TickCount64;
                Classification classification;
                try{
                    // FastText is the only language decision for text. No
                    // extra script/length heuristics; uncertain labels still
                    // reach PLaMo with automatic source language selection.
                    if(!HasLetter(text))classification=new(true,null,2);
                    else{
                        var detected=languageDetector.DetectSurface(text,ct);
                        bool reliable=detected.Reliable&&detected.Language!="und"&&SurfaceWire.LanguageValid(detected.Language);
                        if(reliable&&detected.Language==target)
                            classification=new(true,null,2);
                        else
                            classification=new(false,reliable?detected.Language:null,
                                double.IsFinite(detected.Confidence)?Math.Clamp(detected.Confidence,0,1):0);
                    }
                }catch(OperationCanceledException) when(ct.IsCancellationRequested){break;}
                catch(Exception){
                    if(!warned){warned=true;Console.Error.WriteLine("Surface: language scoring failed; using automatic source fallback");}
                    classification=new(!HasLetter(text),null,0);
                }
                lock(gate){
                    RememberLabel(text,classification);++classified;
                    classificationMs+=Environment.TickCount64-classificationStarted;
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
            foreach(var p in candidates.Where(p=>labels.ContainsKey(p.Text))
                // New popups get available slots ahead of routine labels.
                // Age queued items so uncertain short text cannot starve.
                .OrderByDescending(p=>now-visibleSince.GetValueOrDefault(p.Text,now)>=1000)
                .ThenByDescending(p=>now-visibleSince.GetValueOrDefault(p.Text,now)<250)
                .ThenByDescending(p=>labels[p.Text].Priority)
                .ThenBy(p=>visibleSince.GetValueOrDefault(p.Text,now)).ThenBy(p=>p.Element)){
                var label=labels[p.Text];
                if(label.Original){Remember(p.Text,(SurfaceWire.Original,""));WakeDelivery();continue;}
                // Priority orders ready work; it is not an admission gate.
                // Continuous new OCR observations must not starve an already
                // scored short/uncertain label.
                if(retryAt.TryGetValue(p.Element,out long until)&&until>now){
                    retryDeadline=retryDeadline.HasValue?Math.Min(retryDeadline.Value,until):until;
                    continue;
                }
                var deadline=CancellationTokenSource.CreateLinkedTokenSource(stop.Token);
                deadline.CancelAfter(TimeSpan.FromSeconds(45));
                Work work=new(p,label,deadline);
                active[p.Element]=work;activeTexts.Add(p.Text);
                queueMs+=Math.Max(0,now-visibleSince.GetValueOrDefault(p.Text,now));
                return work;
            }
            return null;
        }
    }
    // This lane handles every available cached result as a batch, without
    // waiting to accumulate a batch or acquiring a model-worker slot.
    private async Task DeliveryAsync(){
        const int batchLimit=262144;
        var ct=stop.Token;
        try{
            while(!ct.IsCancellationRequested){
                var ready=new Dictionary<string,(byte Kind,string Text)>(StringComparer.Ordinal);
                lock(gate){
                    foreach(var p in scene.Values)
                        if(!completed.ContainsKey(p.Element)&&cache.TryGetValue(p.Text,out var result))
                            ready.TryAdd(p.Text,result);
                }
                if(ready.Count==0){await deliverySignal.WaitAsync(ct);continue;}
                var sent=new Dictionary<string,byte>(StringComparer.Ordinal);
                if(native.Binary){
                    var entries=ready.Select(x=>(x.Key,x.Value.Kind==SurfaceWire.Translated?x.Value.Text:"")).ToArray();
                    var batch=SurfaceNativePipe.EncodeContentBatch(entries);
                    foreach(var (source,_) in entries.Take(batch.Count))sent.Add(source,ready[source].Kind);
                    await native.SendBinaryAsync(batch.Frame,ct);
                }else{
                    var batch=new StringBuilder("B");
                    foreach(var (source,result) in ready){
                        string original=Convert.ToHexString(Encoding.UTF8.GetBytes(source));
                        string replacement=result.Kind==SurfaceWire.Translated?
                            Convert.ToHexString(Encoding.UTF8.GetBytes(result.Text)):"";
                        if(batch.Length+original.Length+replacement.Length+2>batchLimit)break;
                        batch.Append('\t').Append(original).Append('\t').Append(replacement);
                        sent.Add(source,result.Kind);
                    }
                    // Single results fit the existing per-text wire bounds.
                    if(sent.Count==0)throw new InvalidDataException("Surface cache result too large.");
                    await native.SendAsync(batch.ToString(),ct);
    
                }
                lock(gate){
                    // The native compositor attaches content only to its
                    // current admitted geometry, not to an old element ID.
                    foreach(var p in scene.Values)
                        if(sent.TryGetValue(p.Text,out byte kind)){
                            completed[p.Element]=kind;
                            retryAt.Remove(p.Element);
                        }
                    foreach(var kind in sent.Values)
                        if(kind==SurfaceWire.Translated)++translated;else ++unchanged;
                    ++deliveryBatches;
                    deliveredContent+=sent.Count;
                }
                Report();
                // Drain any remaining ready items immediately. If no work
                // exists, the next iteration blocks on the existing signal.
            }
        }catch(OperationCanceledException) when(ct.IsCancellationRequested){}
        catch(IOException ex){Console.Error.WriteLine("Surface: delivery stopped: "+ex.GetType().Name);stop.Cancel();}
    }
    private void Report(){
        long now=Environment.TickCount64;
        lock(gate){
            if(now-lastReport<1000)return;lastReport=now;
            int ready=scene.Values.Count(p=>!completed.ContainsKey(p.Element)&&!active.ContainsKey(p.Element)&&labels.ContainsKey(p.Text));
            Console.WriteLine($"Surface translation: {scene.Count} visible; {completed.Count} resolved; scored {classified}; ready {ready}; active {active.Count}; requests {requests}; translated {translated}; original {unchanged}; retries {retries}; stale {stale}; delivery batches {deliveryBatches}; delivered content {deliveredContent}; mean score ms {classificationMs/(double)Math.Max(1,classified):F1}; mean queue ms {queueMs/(double)Math.Max(1,requests):F1}; mean request ms {requestMs/(double)Math.Max(1,requestCount):F1}.");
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
                long requestStarted=Environment.TickCount64;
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
                    lock(gate){
                        active.Remove(p.Element);activeTexts.Remove(p.Text);
                        requestMs+=Environment.TickCount64-requestStarted;++requestCount;
                    }
                    work.Deadline.Dispose();WakeTranslations();Report();
                }
            }
        }catch(OperationCanceledException) when(ct.IsCancellationRequested){}
    }
    public async ValueTask DisposeAsync(){
        stop.Cancel();WakeClassification();WakeTranslations();WakeDelivery();
        try{await Task.WhenAll(workers.Append(classifier).Append(delivery));}catch(OperationCanceledException){}
        finally{languageDetector.Dispose();await socket.DisposeAsync();classifySignal.Dispose();translateSignal.Dispose();deliverySignal.Dispose();stop.Dispose();}
    }
}
