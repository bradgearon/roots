// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Diagnostics;
using System.Net.WebSockets;
using Wds.Roots.Api.Surface;

// Explicit diagnostic only. Normal model-free tests never contact a host.
internal static class SurfaceSocketProbe
{
    public static async Task<int> RunAsync()
    {
        var uri=new Uri("ws://127.0.0.1:8224/api/surface/v2/text");
        string tokenPath=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),"Roots","translation-token.txt");
        Console.WriteLine("Surface socket probe: "+uri);
        string token;
        try{
            token=(await File.ReadAllTextAsync(tokenPath)).Trim();
            if(token.Length!=64||!token.All(Uri.IsHexDigit))throw new InvalidDataException("Invalid token file.");
        }catch(Exception ex){
            Console.Error.WriteLine("Local token unavailable or invalid ("+ex.GetType().Name+"). Start the Roots host under this Windows user.");
            return 1;
        }
        using var ws=new ClientWebSocket();
        ws.Options.Proxy=null;
        ws.Options.CollectHttpResponseDetails=true;
        ws.Options.SetRequestHeader("X-SixStars-Token",token);
        var timer=Stopwatch.StartNew();
        try{
            using var timeout=new CancellationTokenSource(TimeSpan.FromSeconds(5));
            await ws.ConnectAsync(uri,timeout.Token);
        }catch(Exception ex){
            int status=(int)ws.HttpStatusCode;
            string reason=status switch{
                404=>"The running listener does not expose the v2 Surface route. Rebuild and restart the Roots host; check the owner of port 8224.",
                401 or 403=>"The listener refused authorization. Check the host and local token file.",
                503=>"The host refused the connection because socket capacity or service availability is insufficient.",
                _=>ex.GetType().Name
            };
            Console.Error.WriteLine($"WebSocket upgrade failed: HTTP {status} ({reason}); {timer.ElapsedMilliseconds} ms.");
            return 2;
        }
        Console.WriteLine($"WebSocket connected: HTTP {(int)ws.HttpStatusCode}; {timer.ElapsedMilliseconds} ms.");
        // Use the exact production codec, and synthetic text only.
        var request=new SurfaceTextPacket(SurfaceWire.Observe,1,0,0,120,20,320,0xffeeeeee,0xff222222,"en","こんにちは。");
        try{
            using var timeout=new CancellationTokenSource(TimeSpan.FromSeconds(45));
            timer.Restart();
            await SurfaceWire.SendAsync(ws,SurfaceScoredWire.Encode(request,"ja"),timeout.Token);
            Console.WriteLine("Sent correlated request 1; waiting for socket reply.");
            var bytes=await SurfaceWire.ReceiveAsync(ws,timeout.Token);
            if(bytes==null)throw new IOException("Socket closed before reply.");
            var reply=SurfaceWire.DecodeText(bytes);
            if((reply with{Kind=request.Kind,Text=request.Text})!=request)
                throw new InvalidDataException("Mismatched reply.");
            Console.WriteLine($"Reply: request {reply.Element}, kind {reply.Kind}; {timer.ElapsedMilliseconds} ms.");
            if(reply.Kind!=SurfaceWire.Translated||string.IsNullOrWhiteSpace(reply.Text)){
                Console.Error.WriteLine("The socket works, but the host did not return a translated result for the Japanese test sentence.");
                return 3;
            }
            Console.WriteLine("Translation: "+reply.Text);
            Console.WriteLine("PASS: WebSocket upgrade, binary request, inference and correlated reply.");
            return 0;
        }catch(Exception ex){
            Console.Error.WriteLine($"Socket connected, but translation reply failed: {ex.GetType().Name}; {timer.ElapsedMilliseconds} ms.");
            return 3;
        }finally{
            if(ws.State==WebSocketState.Open){
                try{using var timeout=new CancellationTokenSource(TimeSpan.FromSeconds(1));await ws.CloseOutputAsync(WebSocketCloseStatus.NormalClosure,"Probe complete",timeout.Token);}catch{}
            }
        }
    }
}
