// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Globalization;
using System.Net.WebSockets;
using System.Text;
using Wds.Roots.Api.Surface;

internal sealed class SurfaceTextClient : IAsyncDisposable
{
    private readonly object gate=new();
    private readonly SemaphoreSlim signal=new(0,1);
    private readonly CancellationTokenSource stop;
    private readonly SurfaceCommandWriter native;
    private readonly string target;
    private readonly string tokenPath;
    private readonly Task worker;
    private CancellationTokenSource? inFlight;
    private SurfaceTextPacket? inFlightRequest;
    private long lastReport,requests,translated,unchanged,retries,stale;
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
        worker=Task.Run(RunAsync);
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
                if(inFlightRequest is { } old&&
                    (sourceChanged||(sceneSource.Length==0&&!scene.Values.Any(p=>SameText(old,p)))))
                    inFlight?.Cancel();
                foreach(var id in completed.Keys.Where(id=>!scene.TryGetValue(id,out var current)||
                    !previous.TryGetValue(id,out var prior)||!SameText(prior,current)).ToArray())
                    completed.Remove(id);
                foreach(var id in retryAt.Keys.Where(id=>!scene.ContainsKey(id)).ToArray())retryAt.Remove(id);
            }
            Wake();return true;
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
    private static bool SameText(SurfaceTextPacket a,SurfaceTextPacket b)=>
        a.Text==b.Text&&a.Language==b.Language;
    private static bool JapaneseScript(string text)=>
        text.Any(c=>c is >= '\u3040' and <= '\u30ff' or >= '\u3400' and <= '\u9fff');
    private void Remember(string text,(byte Kind,string Text) result){
        if(cache.TryAdd(text,result))cacheOrder.Enqueue(text);
        else cache[text]=result;
        while(cache.Count>2048&&cacheOrder.Count>0)cache.Remove(cacheOrder.Dequeue());
    }
    private void Wake(){try{signal.Release();}catch(SemaphoreFullException){}}
    private SurfaceTextPacket? Pending(out bool waiting)
    {
        lock(gate){
            waiting=false;long now=Environment.TickCount64;
            // Complete already cached labels first, then fairly advance through
            // stable visible IDs. New labels cannot starve older visible ones.
            foreach(var p in scene.Values.OrderBy(p=>cache.TryGetValue(p.Text,out var saved)&&saved.Kind==SurfaceWire.Translated?0:
                    target!="ja"&&JapaneseScript(p.Text)?1:cache.ContainsKey(p.Text)?2:3)
                .ThenBy(p=>p.Element)){
                if(completed.ContainsKey(p.Element))continue;
                waiting=true;
                if(!retryAt.TryGetValue(p.Element,out long until)||until<=now)return p;
            }
            return null;
        }
    }
    private bool Live(SurfaceTextPacket request)
    {
        lock(gate)return scene.TryGetValue(request.Element,out var current)&&SameText(current,request)&&!completed.ContainsKey(request.Element);
    }
    private async Task DeliverAsync(SurfaceTextPacket request,(byte Kind,string Text) result,CancellationToken ct)
    {
        if(!Live(request))return;
        if(result.Kind==SurfaceWire.Translated){
            // Native capture owns all placement and rechecks that the ID is
            // still in its scene. A delayed response cannot create a new item.
            string text="T\t"+request.Element.ToString(CultureInfo.InvariantCulture)+"\t"+
                Convert.ToHexString(Encoding.UTF8.GetBytes(result.Text));
            await native.SendAsync(text,ct);
        }
        lock(gate){if(scene.TryGetValue(request.Element,out var current)&&SameText(current,request))completed[request.Element]=result.Kind;retryAt.Remove(request.Element);}
    }
    private void Report(){
        long now=Environment.TickCount64;
        if(now-lastReport<5000)return;
        lastReport=now;
        lock(gate)Console.WriteLine($"Surface translation: {scene.Count} visible; {completed.Count} resolved ({completed.Values.Count(x=>x==SurfaceWire.Translated)} translated on current screen); requests {requests}; translated {translated}; original {unchanged}; retries {retries}; stale {stale}.");
    }
    private async Task RunAsync()
    {
        ClientWebSocket? ws=null;
        var ct=stop.Token;
        try{
            while(!ct.IsCancellationRequested){
                var request=Pending(out bool waiting);
                if(request==null){
                    if(waiting)await signal.WaitAsync(TimeSpan.FromMilliseconds(500),ct);
                    else await signal.WaitAsync(ct);
                    continue;
                }
                if(!Live(request))continue;
                using var deadline=CancellationTokenSource.CreateLinkedTokenSource(ct);
                deadline.CancelAfter(TimeSpan.FromSeconds(24));
                lock(gate){
                    if(!scene.TryGetValue(request.Element,out var active)||!SameText(active,request))continue;
                    inFlight=deadline;inFlightRequest=request;
                }
                try{
                    var local=deadline.Token;
                    if(!cache.TryGetValue(request.Text,out var result)){
                        if(ws==null||ws.State!=WebSocketState.Open){
                            ws?.Dispose();ws=new ClientWebSocket();
                            string secret=(await File.ReadAllTextAsync(tokenPath,local)).Trim();
                            if(secret.Length!=64||!secret.All(Uri.IsHexDigit))throw new InvalidDataException("Invalid local token.");
                            ws.Options.SetRequestHeader("X-SixStars-Token",secret);
                            await ws.ConnectAsync(new Uri("ws://127.0.0.1:8224/api/surface/v1/text"),local);
                        }
                        ++requests;
                        await SurfaceWire.SendAsync(ws,SurfaceWire.EncodeText(request),local);
                        var bytes=await SurfaceWire.ReceiveAsync(ws,local)??throw new IOException("Text socket ended.");
                        var response=SurfaceWire.DecodeText(bytes);
                        if(response.Kind is not (SurfaceWire.Translated or SurfaceWire.Original or SurfaceWire.Retry)||
                           (response with {Kind=request.Kind,Text=request.Text})!=request)
                            throw new InvalidDataException("Text element reply does not match its request.");
                        result=(response.Kind,response.Text);
                        if(result.Kind==SurfaceWire.Retry){
                            ++retries;
                            lock(gate){if(scene.ContainsKey(request.Element))retryAt[request.Element]=Environment.TickCount64+5000;}
                            Report();continue;
                        }
                        Remember(request.Text,result);
                    }
                    if(Live(request)){
                        await DeliverAsync(request,result,ct);
                        if(result.Kind==SurfaceWire.Translated)++translated;else ++unchanged;
                    }else ++stale;
                    Report();
                }catch(OperationCanceledException) when(ct.IsCancellationRequested){break;}
                 catch(Exception){
                    ws?.Abort();ws?.Dispose();ws=null;
                    if(Live(request)){
                        ++retries;
                        lock(gate){if(scene.ContainsKey(request.Element))retryAt[request.Element]=Environment.TickCount64+2500;}
                        await Task.Delay(250,ct);
                    }else ++stale;
                    Report();
                }finally{
                    lock(gate){inFlight=null;inFlightRequest=null;}
                }
            }
        }catch(OperationCanceledException) when(ct.IsCancellationRequested){}
        finally{ws?.Dispose();}
    }
    public async ValueTask DisposeAsync()
    {
        stop.Cancel();Wake();
        try{await worker;}catch(OperationCanceledException){}
        signal.Dispose();stop.Dispose();
    }
}
