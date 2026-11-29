// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Globalization;
using System.Net.Http.Json;
using System.Text;
using Wds.Roots.Api.LanguageDetection;
using Wds.Roots.Api.Surface;
using Wds.Roots.Api.Translation;

internal sealed class SurfaceTextClient : IAsyncDisposable
{
    private const int ParallelTranslations=4;
    private readonly object gate=new();
    private readonly SemaphoreSlim classifySignal=new(0,1),translateSignal=new(0,ParallelTranslations);
    private readonly CancellationTokenSource stop;
    private readonly SurfaceCommandWriter native;
    private readonly string target,tokenPath;
    private readonly HttpClient http=new(new SocketsHttpHandler{
        UseProxy=false,AllowAutoRedirect=false,MaxConnectionsPerServer=ParallelTranslations
    }){BaseAddress=new Uri("http://127.0.0.1:8224/"),Timeout=Timeout.InfiniteTimeSpan};
    private readonly Task classifier;
    private readonly Task[] workers;
    private record Classification(bool Original,string? Source,double Priority);
    private record Work(SurfaceTextPacket Request,Classification Language,CancellationTokenSource Deadline,
                        (byte Kind,string Text)? Cached);
    private readonly Dictionary<ulong,Work> active=new();
    private readonly HashSet<string> activeTexts=new(StringComparer.Ordinal);
    private readonly Dictionary<string,Classification> labels=new(StringComparer.Ordinal);
    private readonly Queue<string> labelOrder=new();
    private long lastReport,requests,translated,unchanged,retries,stale,classified;
    private Dictionary<ulong,SurfaceTextPacket>? incoming;
    private string sceneSource="",incomingSource="";
    private Dictionary<ulong,SurfaceTextPacket> scene=new();
    private readonly Dictionary<ulong,byte> completed=new();
    private readonly Dictionary<ulong,long> retryAt=new();
    private readonly Dictionary<string,(byte Kind,string Text)> cache=new(StringComparer.Ordinal);
    private readonly Queue<string> cacheOrder=new();

    public SurfaceTextClient(SurfaceCommandWriter native,string target,string tokenPath,CancellationToken ct)
    {
        if(!SurfaceWire.LanguageValid(target))throw new ArgumentException("Invalid target language.");
        this.native=native;this.target=target;this.tokenPath=tokenPath;
        stop=CancellationTokenSource.CreateLinkedTokenSource(ct);
        classifier=Task.Run(ClassifyAsync);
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
            WakeClassification();WakeTranslations();return true;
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
                bool kana=Kana(text);
                try{
                    if(!text.Any(char.IsLetter))classification=new(true,null,2);
                    else{
                        var detected=await FastTextLanguageDetectionService.Shared.DetectAsync(text,ct);
                        bool reliable=detected.Language!="und"&&SurfaceWire.LanguageValid(detected.Language)&&
                            (detected.Reliable||(text.Count(char.IsLetter)>=3&&detected.Confidence>=.85));
                        if((kana&&target=="ja")||(!kana&&reliable&&detected.Language==target))
                            classification=new(true,null,2);
                        else{
                            string? source=kana?"ja":reliable?detected.Language:null;
                            double priority=kana?1.0:reliable?Math.Clamp(detected.Confidence,.7,1):Cjk(text) ? .65 : .2;
                            classification=new(false,source,priority);
                        }
                    }
                }catch(OperationCanceledException) when(ct.IsCancellationRequested){break;}
                catch(Exception){
                    if(!warned){warned=true;Console.Error.WriteLine("Surface: language scoring failed; using automatic source fallback");}
                    classification=new(!text.Any(char.IsLetter)||(kana&&target=="ja"),kana?"ja":null,kana?1:Cjk(text) ? .65 : .2);
                }
                lock(gate){
                    RememberLabel(text,classification);++classified;
                    if(classification.Original)Remember(text,(SurfaceWire.Original,""));
                }
                // A high-score result is immediately visible to every
                // translation worker; scoring the rest never waits on PLaMo.
                WakeTranslations();
                Report();
            }
        }catch(OperationCanceledException) when(ct.IsCancellationRequested){}
    }
    private Work? Reserve(out bool waiting){
        lock(gate){
            waiting=false;long now=Environment.TickCount64;
            var candidates=scene.Values.Where(p=>!completed.ContainsKey(p.Element)&&!active.ContainsKey(p.Element)).ToArray();
            waiting=candidates.Length>0;
            bool unscored=candidates.Any(p=>!cache.ContainsKey(p.Text)&&!labels.ContainsKey(p.Text));
            foreach(var p in candidates
                .Where(p=>cache.ContainsKey(p.Text)||labels.ContainsKey(p.Text))
                .OrderByDescending(p=>cache.ContainsKey(p.Text)?3:labels[p.Text].Priority)
                .ThenBy(p=>p.Y).ThenBy(p=>p.X).ThenBy(p=>p.Element)){
                if(retryAt.TryGetValue(p.Element,out long until)&&until>now)continue;
                bool cached=cache.TryGetValue(p.Text,out var result);
                var label=labels.TryGetValue(p.Text,out var scored)?scored:new Classification(false,null,0);
                if(!cached&&label.Original){result=(SurfaceWire.Original,"");cached=true;}
                // Give the lightweight scoring lane time to identify better
                // requests before dispatching uncertain ones.
                if(!cached&&(activeTexts.Contains(p.Text)||(unscored&&label.Priority<.7)))continue;
                var deadline=CancellationTokenSource.CreateLinkedTokenSource(stop.Token);
                deadline.CancelAfter(TimeSpan.FromSeconds(45));
                Work work=new(p,label,deadline,cached?result:null);
                active[p.Element]=work;if(!cached)activeTexts.Add(p.Text);
                return work;
            }
            return null;
        }
    }
    private bool Live(SurfaceTextPacket request){
        lock(gate)return scene.TryGetValue(request.Element,out var current)&&SameText(current,request)&&!completed.ContainsKey(request.Element);
    }
    private async Task DeliverAsync(SurfaceTextPacket request,(byte Kind,string Text) result,CancellationToken ct){
        if(!Live(request))return;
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
                var work=Reserve(out bool waiting);
                if(work==null){
                    if(waiting)await translateSignal.WaitAsync(TimeSpan.FromMilliseconds(250),ct);
                    else await translateSignal.WaitAsync(ct);
                    continue;
                }
                var p=work.Request;
                try{
                    if(!Live(p))continue;
                    var local=work.Deadline.Token;
                    var result=work.Cached;
                    if(result==null){
                        // Reuse the existing authenticated loopback HTTP
                        // endpoint with the locally scored source language.
                        // The host no longer has to score each item serially.
                        string secret=(await File.ReadAllTextAsync(tokenPath,local)).Trim();
                        if(secret.Length!=64||!secret.All(Uri.IsHexDigit))throw new InvalidDataException("Invalid local token.");
                        using var message=new HttpRequestMessage(HttpMethod.Post,"api/translation/v1/translate"){
                            Content=JsonContent.Create(new TranslationRequest{
                                Text=p.Text,SourceLang=work.Language.Source,TargetLang=target,MaxTokens=512
                            })
                        };
                        message.Headers.Add("X-SixStars-Token",secret);
                        lock(gate)++requests;
                        using var response=await http.SendAsync(message,HttpCompletionOption.ResponseHeadersRead,local);
                        response.EnsureSuccessStatusCode();
                        var value=await response.Content.ReadFromJsonAsync<TranslationResponse>(cancellationToken:local);
                        if(value==null||string.IsNullOrWhiteSpace(value.Translation))throw new InvalidDataException("Empty translation.");
                        string translatedText=value.Translation.Trim();
                        result=string.Equals(translatedText,p.Text,StringComparison.Ordinal)?(SurfaceWire.Original,""):(SurfaceWire.Translated,translatedText);
                        _=SurfaceWire.EncodeText(p with {Kind=result.Value.Kind,Text=result.Value.Text});
                        lock(gate)Remember(p.Text,result.Value);
                    }
                    if(Live(p)){
                        await DeliverAsync(p,result.Value,local);
                        lock(gate){if(result.Value.Kind==SurfaceWire.Translated)++translated;else ++unchanged;}
                    }else lock(gate)++stale;
                }catch(OperationCanceledException) when(ct.IsCancellationRequested){break;}
                 catch(Exception){
                    lock(gate){
                        if(scene.TryGetValue(p.Element,out var current)&&SameText(current,p)&&!completed.ContainsKey(p.Element)){
                            ++retries;retryAt[p.Element]=Environment.TickCount64+1500;
                        }else ++stale;
                    }
                }finally{
                    lock(gate){
                        active.Remove(p.Element);if(work.Cached==null)activeTexts.Remove(p.Text);
                    }
                    work.Deadline.Dispose();WakeTranslations();Report();
                }
            }
        }catch(OperationCanceledException) when(ct.IsCancellationRequested){}
    }
    public async ValueTask DisposeAsync(){
        stop.Cancel();WakeClassification();WakeTranslations();
        try{await Task.WhenAll(workers.Append(classifier));}catch(OperationCanceledException){}
        http.Dispose();classifySignal.Dispose();translateSignal.Dispose();stop.Dispose();
    }
}
