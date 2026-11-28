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
    private readonly StreamWriter native;
    private readonly string target;
    private readonly string tokenPath;
    private readonly Task worker;
    private Dictionary<ulong,SurfaceTextPacket>? incoming;
    private Dictionary<ulong,SurfaceTextPacket> scene=new();
    private readonly HashSet<ulong> completed=new();
    private readonly Dictionary<ulong,long> retryAt=new();
    private readonly Dictionary<string,(byte Kind,string Text)> cache=new(StringComparer.Ordinal);

    public SurfaceTextClient(StreamWriter native,string target,string tokenPath,CancellationToken ct)
    {
        if(!SurfaceWire.LanguageValid(target))throw new ArgumentException("Invalid target language.");
        this.native=native;this.target=target;this.tokenPath=tokenPath;
        stop=CancellationTokenSource.CreateLinkedTokenSource(ct);
        worker=Task.Run(RunAsync);
    }
    public bool Consume(string line)
    {
        if(!line.StartsWith('@'))return false;
        if(line=="@begin"){incoming=new();return true;}
        if(line=="@end"){
            if(incoming==null)throw new InvalidDataException("Missing scene start.");
            lock(gate){
                scene=incoming;incoming=null;
                completed.RemoveWhere(id=>!scene.ContainsKey(id));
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
    private void Wake(){try{signal.Release();}catch(SemaphoreFullException){}}
    private SurfaceTextPacket? Pending(out bool waiting)
    {
        lock(gate){
            waiting=false;long now=Environment.TickCount64;
            // Prefer the newest still-visible elements after a scroll/change.
            foreach(var p in scene.Values.Reverse()){
                if(completed.Contains(p.Element))continue;
                waiting=true;
                if(!retryAt.TryGetValue(p.Element,out long until)||until<=now)return p;
            }
            return null;
        }
    }
    private bool Live(SurfaceTextPacket request)
    {
        lock(gate)return scene.TryGetValue(request.Element,out var current)&&current==request&&!completed.Contains(request.Element);
    }
    private async Task DeliverAsync(SurfaceTextPacket request,(byte Kind,string Text) result,CancellationToken ct)
    {
        if(!Live(request))return;
        if(result.Kind==SurfaceWire.Translated){
            // Native capture owns all placement and rechecks that the ID is
            // still in its scene. A delayed response cannot create a new item.
            string text="T\t"+request.Element.ToString(CultureInfo.InvariantCulture)+"\t"+
                Convert.ToHexString(Encoding.UTF8.GetBytes(result.Text));
            await native.WriteLineAsync(text.AsMemory(),ct);
            await native.FlushAsync(ct);
        }
        lock(gate){if(scene.ContainsKey(request.Element))completed.Add(request.Element);retryAt.Remove(request.Element);}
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
                try{
                    using var deadline=CancellationTokenSource.CreateLinkedTokenSource(ct);
                    deadline.CancelAfter(TimeSpan.FromSeconds(30));
                    var local=deadline.Token;
                    if(!cache.TryGetValue(request.Text,out var result)){
                        if(ws==null||ws.State!=WebSocketState.Open){
                            ws?.Dispose();ws=new ClientWebSocket();
                            string secret=(await File.ReadAllTextAsync(tokenPath,local)).Trim();
                            if(secret.Length!=64||!secret.All(Uri.IsHexDigit))throw new InvalidDataException("Invalid local token.");
                            ws.Options.SetRequestHeader("X-SixStars-Token",secret);
                            await ws.ConnectAsync(new Uri("ws://127.0.0.1:8224/api/surface/v1/text"),local);
                        }
                        await SurfaceWire.SendAsync(ws,SurfaceWire.EncodeText(request),local);
                        var bytes=await SurfaceWire.ReceiveAsync(ws,local)??throw new IOException("Text socket ended.");
                        var response=SurfaceWire.DecodeText(bytes);
                        if(response.Kind is not (SurfaceWire.Translated or SurfaceWire.Original)||
                           (response with {Kind=request.Kind,Text=request.Text})!=request)
                            throw new InvalidDataException("Text element reply does not match its request.");
                        result=(response.Kind,response.Text);
                        if(cache.Count>=512)cache.Clear();
                        cache[request.Text]=result;
                    }
                    await DeliverAsync(request,result,local);
                }catch(OperationCanceledException) when(ct.IsCancellationRequested){break;}
                 catch(Exception){
                    ws?.Abort();ws?.Dispose();ws=null;
                    lock(gate){if(scene.ContainsKey(request.Element))retryAt[request.Element]=Environment.TickCount64+2500;}
                    await Task.Delay(250,ct);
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
