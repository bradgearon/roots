// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
// Real Kestrel loopback, real production clients/routes/codecs/PCM reader.
// Only the inference provider and native capture/device are controlled.
using System.Buffers.Binary;
using System.Collections.Concurrent;
using System.Net;
using System.Net.WebSockets;
using System.Security.Cryptography;
using System.Text;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Wds.Roots.Api.LanguageDetection;
using Wds.Roots.Api.Lotus;
using Wds.Roots.Api.Surface;
using Wds.Roots.Api.Translation;
using Wds.Roots.Host;

static void Check(bool value,string why){if(!value)throw new Exception(why);}
static async Task Until(Func<bool> condition,CancellationToken token)
{
    while(!condition())await Task.Delay(10,token);
}
static SurfaceTextPacket Text(string text)=>new(SurfaceWire.Observe,99,10,20,120,26,320,0xffeeeeee,0xff222222,"en",text);
static byte[] Stereo(int frames,short l,short r)
{
    byte[] bytes=new byte[frames*4];
    for(int i=0;i<frames;i++){
        BinaryPrimitives.WriteInt16LittleEndian(bytes.AsSpan(i*4),l);
        BinaryPrimitives.WriteInt16LittleEndian(bytes.AsSpan(i*4+2),r);
    }
    return bytes;
}
static SurfaceAudioPacket Audio(byte kind,ulong epoch,ulong element,uint ordinal,uint frames,byte[]? bytes=null)=>
    new(kind,epoch,element,ordinal,frames,0,0,bytes??[]);
static async Task<SurfaceAudioPacket> ReceiveAudio(ClientWebSocket socket,CancellationToken token)=>
    SurfaceWire.DecodeAudio(await SurfaceWire.ReceiveAsync(socket,token)??throw new IOException("Audio lane closed."));
static async Task SendAudio(ClientWebSocket socket,SurfaceAudioPacket packet,CancellationToken token)=>
    await SurfaceWire.SendAsync(socket,SurfaceWire.EncodeAudio(packet),token);

using var deadline=new CancellationTokenSource(TimeSpan.FromSeconds(35));
var ct=deadline.Token;
string secret=Convert.ToHexString(RandomNumberGenerator.GetBytes(32)).ToLowerInvariant();
string path=Path.Combine(Path.GetTempPath(),"roots-transport-"+Guid.NewGuid().ToString("N"));
Directory.CreateDirectory(path);
string tokenPath=Path.Combine(path,"token.txt");
await File.WriteAllTextAsync(tokenPath,secret,ct);
var provider=new ControlledProvider();
var detector=new ControlledDetector();
var lotus=new LocalTranslationLotus(provider,16);
var builder=WebApplication.CreateBuilder(new WebApplicationOptions{Args=[]});
builder.Logging.ClearProviders();
builder.WebHost.ConfigureKestrel(k=>k.Listen(IPAddress.Loopback,0));
await using var app=builder.Build();
app.UseWebSockets();
SurfaceRoutes.Map(app,secret,provider,lotus,detector);
await app.StartAsync(ct);
string address=app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.Single();
string wsBase=address.Replace("http://","ws://",StringComparison.Ordinal);
var textEndpoint=new Uri(wsBase+"/api/surface/v2/text");
var audioEndpoint=new Uri(wsBase+"/api/surface/v1/audio");
try
{
    using(var unauthorized=new ClientWebSocket())
    {
        unauthorized.Options.Proxy=null;
        unauthorized.Options.CollectHttpResponseDetails=true;
        try{await unauthorized.ConnectAsync(textEndpoint,ct);throw new Exception("Unauthorized socket accepted.");}
        catch(WebSocketException){Check((int)unauthorized.HttpStatusCode==403,"Missing token must be denied.");}
    }
    // This exact translation client is linked into both Surface and speech.
    await using(var client=new SurfaceTranslationSocket(tokenPath,ct,textEndpoint))
    {
        string[] labels=["短い","こんにちは。","会話です","扉"];
        var tasks=labels.Select(label=>client.RequestAsync(Text(label),"ja",ct)).ToArray();
        await Until(()=>labels.All(provider.Entered),ct);
        Check(lotus.Status().Active==4,"Four independent inference operations through production socket.");
        provider.Reply(labels[2],"Conversation");
        var result=await tasks[2].WaitAsync(ct);
        Check(result.Text=="Conversation"&&result.Kind==SurfaceWire.Translated&&!tasks[0].IsCompleted,"Out-of-order reply delivered.");
        provider.Reply(labels[0],"Short");provider.Reply(labels[1],"Hello.");provider.Reply(labels[3],"Door");
        var replies=await Task.WhenAll(tasks).WaitAsync(ct);
        Check(replies.Select(p=>p.Element).Distinct().Count()==4&&replies[3].Text=="Door","Real client correlation and geometry.");
        using var cancel=CancellationTokenSource.CreateLinkedTokenSource(ct);
        var cancelled=client.RequestAsync(Text("中止"),"ja",cancel.Token);
        await Until(()=>provider.Entered("中止"),ct);
        cancel.Cancel();
        try{await cancelled;throw new Exception("Cancelled request completed.");}catch(OperationCanceledException){}
        await Until(()=>provider.Cancelled.ContainsKey("中止"),ct);
        var after=client.RequestAsync(Text("再開"),"ja",ct);
        await Until(()=>provider.Entered("再開"),ct);
        provider.Reply("再開","Resume");
        Check((await after.WaitAsync(ct)).Text=="Resume","Cancellation did not tear down unrelated work.");
    }

    // Actual four-worker scene scheduler and actual renderer command writer.
    // This stops at the native stdin command boundary; no live OCR/window.
    {
        // StreamWriter writes serialized complete batches to this synchronized sink.
        using var sink=new LineSink();
        using var nativeWriter=new StreamWriter(sink,new UTF8Encoding(false),1024,true);
        await using var scene=new SurfaceTextClient(new SurfaceCommandWriter(nativeWriter),"en",tokenPath,ct,textEndpoint,detector);
        string[] labels=["あ","い","う","え"];
        scene.Consume("@begin\t1\t1\t1");
        for(int i=0;i<labels.Length;i++)
            scene.Consume("@item\t"+(i+1)+"\t0\t"+(i*30)+"\t120\t26\t320\t4293848814\t4280427042\t"+Convert.ToHexString(Encoding.UTF8.GetBytes(labels[i])));
        scene.Consume("@end");
        await Until(()=>labels.All(provider.Entered),ct);
        provider.Reply("う","Third");
        string pair="\t"+Convert.ToHexString(Encoding.UTF8.GetBytes("う"))+"\t"+Convert.ToHexString(Encoding.UTF8.GetBytes("Third"));
        await Until(()=>sink.Text.Contains(pair,StringComparison.Ordinal),ct);
        Check(lotus.Status().Active>=2,"Renderer receives a finished translation while others remain active.");
        provider.Reply("あ","First");provider.Reply("い","Second");provider.Reply("え","Fourth");
        await Until(()=>sink.Text.Contains(Convert.ToHexString(Encoding.UTF8.GetBytes("Fourth")),StringComparison.Ordinal),ct);
        int count=provider.CallCount;
        scene.Consume("@begin\t1\t1\t1");
        scene.Consume("@item\t9\t50\t100\t120\t26\t320\t4293848814\t4280427042\t"+Convert.ToHexString(Encoding.UTF8.GetBytes("う")));
        scene.Consume("@end");
        await Until(()=>sink.Text.Split(pair,StringSplitOptions.None).Length>=3,ct);
        Check(provider.CallCount==count,"Moved element reuses the actual renderer cache.");
    }

    // Production routed audio client and server. The provider emits the same
    // PCM/epoch/ordinal format as the real separator/voice pipeline.
    const ulong epoch=71;
    using var audioProvider=new ClientWebSocket();
    audioProvider.Options.Proxy=null;
    audioProvider.Options.SetRequestHeader("X-SixStars-Token",secret);
    audioProvider.Options.SetRequestHeader("X-Roots-Surface-Role","provider");
    await audioProvider.ConnectAsync(audioEndpoint,ct);
    await using var renderer=await SurfaceAudioSession.ConnectAsync(secret,epoch,0,ct,audioEndpoint);
    var reset=await ReceiveAudio(audioProvider,ct);
    Check(reset.Kind==SurfaceWire.Reset&&reset.Epoch==epoch,"Real audio session reset.");
    byte[] original=Stereo(2400,1200,900);
    Check(renderer.SubmitOriginal(original),"Actual audio capture submission.");
    var input=await ReceiveAudio(audioProvider,ct);
    Check(input.Kind==SurfaceWire.OriginalPcm&&input.Ordinal==0&&input.Pcm.SequenceEqual(original),"Capture PCM reaches provider unchanged.");
    await SendAudio(audioProvider,Audio(SurfaceWire.Reset,epoch,0,0,0),ct);
    await SendAudio(audioProvider,Audio(SurfaceWire.BackgroundPcm,epoch,0,0,2400,Stereo(2400,100,200)),ct);
    await SendAudio(audioProvider,Audio(SurfaceWire.Pcm,epoch-1,5,0,960,Stereo(960,9000,9000)),ct);
    await SendAudio(audioProvider,Audio(SurfaceWire.Pcm,epoch,1,0,960,Stereo(960,500,600)),ct);
    await SendAudio(audioProvider,Audio(SurfaceWire.Silence,epoch,1,1,240),ct);
    await SendAudio(audioProvider,Audio(SurfaceWire.End,epoch,1,2,0),ct);
    // A separate complete utterance proves END was processed in FIFO order.
    await SendAudio(audioProvider,Audio(SurfaceWire.Pcm,epoch,2,0,480,Stereo(480,700,800)),ct);
    await SendAudio(audioProvider,Audio(SurfaceWire.End,epoch,2,1,0),ct);
    await Until(()=>renderer.Reader.BufferedSpeechFrames==1680&&renderer.Reader.LastCompletedElement==2,ct);
    await SendAudio(audioProvider,Audio(SurfaceWire.Reset,epoch-1,0,0,0),ct);
    short[] samples=new short[2400*2];renderer.Reader.Read(samples);
    Check(samples[400*2]==600&&samples[400*2+1]==800,"Actual renderer mix contains translated PCM and background.");
    Check(samples[1050*2]==100&&samples[1050*2+1]==200,"Silence preserves original background.");
    Check(samples[^2]==100&&samples[^1]==200,"Background continues after translated speech.");
    Check(renderer.SubmitOriginal(Stereo(10,1200,900)),"Original source still available.");
    audioProvider.Abort();
    await Until(()=>renderer.Failed,ct);
    samples=new short[20];renderer.Reader.Read(samples);
    Check(samples[0]==1200&&samples[1]==900,"Provider disconnect restores original source.");
    Console.WriteLine("Production Surface/speech translation socket, four-worker native command delivery, routed PCM and fail-safe checks passed.");
}
finally
{
    using var stop=new CancellationTokenSource(TimeSpan.FromSeconds(5));
    await app.StopAsync(stop.Token);
    Directory.Delete(path,true);
}

sealed class ControlledProvider:ITranslationService
{
    readonly ConcurrentDictionary<string,TaskCompletionSource<TranslationResponse>> calls=new();
    public ConcurrentDictionary<string,bool> Cancelled{get;}=new();
    int count;
    public int CallCount=>Volatile.Read(ref count);
    public bool Entered(string text)=>calls.ContainsKey(text);
    public async Task<TranslationResponse> TranslateAsync(TranslationRequest request,CancellationToken token)
    {
        Interlocked.Increment(ref count);
        var completion=new TaskCompletionSource<TranslationResponse>(TaskCreationOptions.RunContinuationsAsynchronously);
        if(!calls.TryAdd(request.Text,completion))throw new InvalidOperationException("Unexpected repeated model invocation.");
        try{return await completion.Task.WaitAsync(token);}
        catch(OperationCanceledException){Cancelled[request.Text]=true;throw;}
    }
    public void Reply(string text,string output)=>calls[text].SetResult(new(){Translation=output});
}
sealed class ControlledDetector:ILanguageDetectionService
{
    public Task<LanguageDetectionResult> DetectAsync(string text,CancellationToken token=default)=>
        Task.FromResult(new LanguageDetectionResult("ja",.99,true,"controlled",1));
}
sealed class LineSink:Stream
{
    readonly object gate=new();readonly MemoryStream bytes=new();
    public string Text{get{lock(gate)return Encoding.UTF8.GetString(bytes.ToArray());}}
    public override bool CanRead=>false;public override bool CanSeek=>false;public override bool CanWrite=>true;
    public override long Length=>throw new NotSupportedException();
    public override long Position{get=>throw new NotSupportedException();set=>throw new NotSupportedException();}
    public override void Flush(){}
    public override int Read(byte[] b,int o,int n)=>throw new NotSupportedException();
    public override long Seek(long o,SeekOrigin s)=>throw new NotSupportedException();
    public override void SetLength(long n)=>throw new NotSupportedException();
    public override void Write(byte[] b,int o,int n){lock(gate)bytes.Write(b,o,n);}
    public override void Write(ReadOnlySpan<byte> b){lock(gate)bytes.Write(b);}
    public override ValueTask WriteAsync(ReadOnlyMemory<byte> b,CancellationToken ct=default){ct.ThrowIfCancellationRequested();Write(b.Span);return ValueTask.CompletedTask;}
    protected override void Dispose(bool disposing){if(disposing)bytes.Dispose();base.Dispose(disposing);}
}
