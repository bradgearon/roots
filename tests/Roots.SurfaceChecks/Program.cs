using System.Buffers.Binary;
using Wds.Roots.Api.Surface;

if(args is ["--socket-probe"]){
    Environment.ExitCode=await SurfaceSocketProbe.RunAsync();
    return;
}

static void Check(bool ok,string message){if(!ok)throw new Exception(message);}
static byte[] Stereo(int frames,short left,short right){
    byte[] b=new byte[frames*4];
    for(int i=0;i<frames;i++){
        BinaryPrimitives.WriteInt16LittleEndian(b.AsSpan(i*4),left);
        BinaryPrimitives.WriteInt16LittleEndian(b.AsSpan(i*4+2),right);
    }
    return b;
}
static SurfaceAudioPacket Audio(byte kind,ulong epoch,ulong id,uint ordinal,uint frames,
    ushort head=0,ushort tail=0,short l=0,short r=0)=>
    new(kind,epoch,id,ordinal,frames,head,tail,
        kind is SurfaceWire.Pcm or SurfaceWire.OriginalPcm or SurfaceWire.BackgroundPcm?Stereo((int)frames,l,r):[]);
static void Reject(Action action){
    try{action();}catch(InvalidDataException){return;}
    throw new Exception("Malformed packet accepted");
}
var small=new SurfaceTextPacket(SurfaceWire.Observe,17,-24,200,320,26,400,
    0xffeeeeee,0xff222222,"ja","The gate opens.");
var encoded=SurfaceWire.EncodeText(small);
Check(encoded[5]==0&&SurfaceWire.DecodeText(encoded)==small,"Compact small text failed");
var large=small with{Text=string.Concat(Enumerable.Repeat("Translated dialogue. 会話。 ",100))};
encoded=SurfaceWire.EncodeText(large);
Check(encoded[5]==1&&SurfaceWire.DecodeText(encoded)==large,"Compressed UTF-8 text round trip failed");
Reject(()=>SurfaceWire.DecodeText(encoded[..^1]));
Reject(()=>SurfaceWire.EncodeText(small with{Width=0}));
var same=small with{Kind=SurfaceWire.Original,Text=""};
Check(SurfaceWire.DecodeText(SurfaceWire.EncodeText(same))==same,"Original/no paint reply failed");

var scored=SurfaceScoredWire.Decode(SurfaceScoredWire.Encode(small,"ja"));
Check(scored.Packet==small&&scored.Source=="ja","Scored binary request");
Check(SurfaceScoredWire.TryCancel(SurfaceScoredWire.Cancel(17),out var cancelled)&&cancelled==17,"Cancel correlation");
var promises=new SurfaceReplyPromises();
var first=promises.Register(17);var second=promises.Register(18);
Check(promises.Complete(same with{Element=18})&&!first.IsCompleted&&second.IsCompleted,"Out of order completion");
Check(promises.Complete(same)&&first.IsCompleted&&promises.Count==0,"Independent promise completion");
var dropped=promises.Register(19);promises.Remove(19);
Check(dropped.IsCanceled&&!promises.Complete(same with{Element=19}),"Late reply cannot resolve cancelled promise");
var silence=Audio(SurfaceWire.Silence,1,2,1,960);
byte[] packet=SurfaceWire.EncodeAudio(silence);
Check(packet.Length==36&&SurfaceWire.DecodeAudio(packet).Frames==960,"Silence must be compact");
Reject(()=>SurfaceWire.EncodeAudio(silence with{Pcm=[0,0,0,0]}));
var reader=new SmartSurfaceAudioReader(0);reader.Begin(1);
Check(reader.PushOriginal(Audio(SurfaceWire.OriginalPcm,1,0,0,2400,l:1200,r:900)),"Original input");
Check(reader.Accept(Audio(SurfaceWire.Reset,1,0,0,0),0),"Ready");
Check(reader.Accept(Audio(SurfaceWire.BackgroundPcm,1,0,0,2400,l:100,r:200),0),"Background");
Check(reader.Accept(Audio(SurfaceWire.Pcm,1,1,0,960,head:240,tail:120,l:500,r:600),1),"Speech PCM");
Check(reader.Accept(Audio(SurfaceWire.Silence,1,1,1,240),2),"Silence");
Check(reader.Accept(Audio(SurfaceWire.End,1,1,2,0),3),"Element end");
Check(reader.BufferedSpeechFrames==1560,"Head, body, tail and gap length");
var output=new short[2400*2];reader.Read(output);
Check(output[0]==100&&output[1]==200,"Head should preserve the music");
Check(output[400*2]==600&&output[400*2+1]==800,"Speech should mix with both stereo background channels");
Check(output[1300*2]==100&&output[1300*2+1]==200,"Tail/silence must not mute background");
Check(output[^2]==100&&output[^1]==200,"Background continues after speech ends");
Check(reader.BufferedSpeechFrames==0,"Speech fully drained");
Check(reader.PushOriginal(Audio(SurfaceWire.OriginalPcm,1,0,2400,10,l:1200,r:900)),"Next source");
reader.Disconnect();output=new short[20];reader.Read(output);
Check(output[0]==1200&&output[1]==900,"Provider failure must pass original audio");
reader.Begin(2);Check(!reader.Accept(Audio(SurfaceWire.Reset,1,0,0,0),0),"Stale epoch accepted");
Check(reader.Accept(Audio(SurfaceWire.Reset,2,0,0,0),0),"New epoch not accepted");
Check(!reader.Accept(Audio(SurfaceWire.Pcm,2,1,1,20),0)&&!reader.ReplacementReady,"Out-of-order speech did not fail closed");
Console.WriteLine("Surface binary and audio reader checks passed.");

 // Interpretation is independent of original/background routing and leaves the
 // original application untouched. Short complete phrases must still drain.
reader.Begin(3);
Check(reader.Accept(Audio(SurfaceWire.Reset,3,0,0,0),0),"Interpretation ready");
Check(reader.Accept(Audio(SurfaceWire.Pcm,3,1,0,960,l:800,r:600),1),"Interpretation PCM");
output=new short[960*2];reader.ReadInterpretation(output);
Check(output.All(x=>x==0),"No early start before reservoir or producer end");
Check(reader.Accept(Audio(SurfaceWire.End,3,1,1,0),2),"Interpretation end");
reader.ReadInterpretation(output);
Check(output[400*2]==800&&output[400*2+1]==600,"Interpretation drains without source PCM");
reader.Disconnect();reader.ReadInterpretation(output);
Check(output.All(x=>x==0),"Failed interpretation must be silent");
// The next unfinished phrase may already have a packet queued when the
// previous short, completed phrase drains. Do not consume that next packet
// until the adaptive reservoir fills or the provider marks it complete.
reader.Begin(4);
Check(reader.Accept(Audio(SurfaceWire.Reset,4,0,0,0),0),"Next phrase reset");
Check(reader.Accept(Audio(SurfaceWire.Pcm,4,1,0,960,l:800,r:600),1),"First phrase PCM");
Check(reader.Accept(Audio(SurfaceWire.End,4,1,1,0),2),"First phrase end");
Check(reader.Accept(Audio(SurfaceWire.Pcm,4,2,0,960,l:1600,r:1200),3),"Second phrase partial PCM");
output=new short[1920*2];
Check(reader.ReadInterpretation(output)==960,"First phrase delivered without consuming second phrase reserve");
Check(output[1919*2]==0&&reader.BufferedSpeechFrames==960,"Second phrase PCM retained");
Check(reader.Accept(Audio(SurfaceWire.End,4,2,1,0),4),"Second phrase end");
output=new short[960*2];
Check(reader.ReadInterpretation(output)==960&&output[400*2]==1600&&output[^2]==1600,"Second phrase tail delivered");
Check(reader.BufferedSpeechFrames==0&&reader.ReadInterpretation(output)==0,"Idle callback does not count as speech delivery");
Console.WriteLine("Independent continuous interpretation checks passed.");

Wds.Roots.Speech.SpeechChecks.Run();

 // Synthetic signals only: exercise deterministic pitch bands and silence rejection.
static byte[] AcousticTone(double hz){
    var pcm=new byte[160000];
    for(int i=0;i<pcm.Length/2;i++)
        BinaryPrimitives.WriteInt16LittleEndian(pcm.AsSpan(i*2),(short)(6000*Math.Sin(2*Math.PI*hz*i/16000)));
    return pcm;
}
var low=Wds.Roots.Host.AcousticVoiceDescription.Describe(AcousticTone(100),CancellationToken.None);
var high=Wds.Roots.Host.AcousticVoiceDescription.Describe(AcousticTone(250),CancellationToken.None);
Check(low.StartsWith("low pitch")&&high.StartsWith("high pitch"),"Measured acoustic pitch bands");
Reject(()=>Wds.Roots.Host.AcousticVoiceDescription.Describe(new byte[160000],CancellationToken.None));
Check(Wds.Roots.Host.AcousticVoiceDescription.Revision.Length==40,"Acoustic algorithm revision contract");
Console.WriteLine("Native acoustic description checks passed.");
