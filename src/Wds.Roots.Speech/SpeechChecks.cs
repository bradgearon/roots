using System.Buffers.Binary;
using Wds.Roots.Api.Surface;

namespace Wds.Roots.Speech;
internal static class SpeechChecks
{
    private static void Check(bool value,string message){if(!value)throw new Exception(message);}
    public static void Run(){
        byte[] h=new byte[16];
        BinaryPrimitives.WriteUInt32LittleEndian(h,960);
        BinaryPrimitives.WriteUInt64LittleEndian(h.AsSpan(8),12345);
        Check(SpeechPcm.Header(h)==(960u,12345ul,0u),"Capture framing");
        h[4]=1;
        Check(SpeechPcm.Header(h)==(960u,12345ul,1u),"Capture coverage flag");
        h[4]=2;
        try{SpeechPcm.Header(h);throw new Exception("Bad frame accepted");}catch(InvalidDataException){}
        Check(SpeechPcm.Mono([0,1,0,255]).SequenceEqual(new byte[]{0,0}),"Stereo average");
        var pcm=new Pcm24ToStereo48();
        var first=pcm.Convert([0,0]);
        var next=pcm.Convert([0,4]);
        Check(first.Length==8&&next.Length==8&&BinaryPrimitives.ReadInt16LittleEndian(next)==512&&
            BinaryPrimitives.ReadInt16LittleEndian(next.AsSpan(4))==1024,"Continuous interpolation across windows");
        try{SpeechEndpoint.Loopback("https://example.com");throw new Exception("Nonlocal endpoint accepted");}catch(ArgumentException){}
        Check(SpeechEndpoint.Loopback("http://127.0.0.1:8101")=="http://127.0.0.1:8101","Local endpoint");
        Check(SpeechSetup.CaptureScope(null,false,false,false)==((int?)null,false),"Default mix without recording");
        Check(SpeechSetup.CaptureScope(null,true,true,false)==((int?)null,true),"Explicit mix recording");
        Check(SpeechSetup.CaptureScope(null,true,false,true)==((int?)null,false),"Explicit mix without recording");
        int other=Environment.ProcessId==12345?12346:12345;
        Check(SpeechSetup.CaptureScope(other.ToString(),false,false,false)==((int?)other,true),"Legacy process selection");
        try{SpeechSetup.CaptureScope(other.ToString(),true,false,false);throw new Exception("Conflicting capture scopes accepted");}catch(ArgumentException){}
        try{SpeechSetup.CaptureScope(null,true,true,true);throw new Exception("Conflicting recording flags accepted");}catch(ArgumentException){}
        string absent=Path.Combine(Path.GetTempPath(),"roots-speech-"+Guid.NewGuid().ToString("N"));
        try{SpeechSetup.RequireFile(absent,"test model","Configure the model.");throw new Exception("Missing setup file accepted");}
        catch(SpeechSetupException ex){Check(ex.Message.Contains("test model")&&ex.Message.Contains(absent),"Named setup diagnostic");}
        var queue=new AudioFrameQueue(1,"test");
        var audio=new CaptureFrame(0,4800,DateTimeOffset.UtcNow,new byte[19200]);
        for(uint i=0;i<10;i++)queue.Add(audio with{Offset=i*4800});
        Check(queue.BufferedFrames==48000,"Audio queue uses sample duration");
        Check(queue.Add(audio with{Offset=48000})==24000,"Overload trims stale PCM without throwing");
        Check(queue.BufferedFrames==28800&&queue.DroppedFrames==24000,"Bounded queue accounts for discarded frames");
        queue.Complete();
        var enumerator=queue.ReadAllAsync(CancellationToken.None).GetAsyncEnumerator();
        Check(enumerator.MoveNextAsync().AsTask().GetAwaiter().GetResult()&&enumerator.Current.Offset==24000,
            "Overload preserves actual recent sample offsets");
        enumerator.DisposeAsync().AsTask().GetAwaiter().GetResult();
        queue.DiscardPending();
        Check(queue.BufferedFrames==0,"Queue release accounting");
        var profileA=new SpeakerProfile("a",[1f,0f,0f]);
        var profileB=new SpeakerProfile("b",[0f,1f,0f]);
        SpeakerProfile[] profiles=[profileA,profileB];
        var weak=SpeakerProfileIndex.Decide([.50f,.51f,(float)Math.Sqrt(1-.25-.2601)],profiles,"a",0);
        Check(weak.Id=="a"&&!weak.Learn&&!weak.Create,"Weak check retains the established voice");
        var different=SpeakerProfileIndex.Decide([.40f,.80f,(float)Math.Sqrt(.20)],profiles,"a",0);
        Check(different.Id=="b"&&!different.Create,"Stronger known speaker switches without creating a new voice");
        var novel=SpeakerProfileIndex.Decide([0f,0f,1f],profiles,"a",0);
        Check(novel.Id=="a"&&novel.NovelChecks==1&&!novel.Collect,"First novel result retains cached playback but pauses sample collection");
        Check(SpeakerProfileIndex.Decide([0f,0f,1f],profiles,"a",novel.NovelChecks).Create,"Repeated novel checks allow a new speaker");
        var example=new float[]{.80f,0f,.60f};
        var confirmed=SpeakerProfileIndex.Decide(example,profiles,"a",0);
        Check(confirmed.Learn,"Confirmed alternate acoustic example may enrich profile");
        SpeakerProfileIndex.Learn(profileA,example);
        Check(profileA.Id=="a"&&SpeakerProfileIndex.Score(profileA,example)>.99,"Profile evolution preserves stable identity");
        Check(SpeakerProfileIndex.Decide(example,profiles,null,0).Id=="a","Returning speaker resolves through a stored example");
        var date=DateTimeOffset.UnixEpoch.AddDays(2);
        SpeakerProfileIndex.Observe(profileA,date);
        SpeakerProfileIndex.Observe(profileA,date.AddDays(1));
        Check(profileA.FirstSeenUtc==date&&profileA.LastSeenUtc==date.AddDays(1),"Dates are metadata rather than identity");
        var timeline=new SpeakerTimeline();
        timeline.Add(0,48000,"a");
        Check(timeline.Match(0,48000)=="a"&&timeline.Match(48000,96000)==null,"Speaker selection is timestamp aligned");
        timeline.Add(48000,96000,"b");
        Check(timeline.Match(0,96000)==null,"Mixed speakers retain fallback voice");
        var turns=timeline.Partition(0,96000);
        Check(turns.Count==2&&turns[0]==new SpeakerSlice(0,48000,"a")&&
            turns[1]==new SpeakerSlice(48000,96000,"b"),"Mixed utterance splits into ordered speaker turns");
        var early=new SpeakerTimeline();
        early.Add(0,48000,null,17);early.Add(48000,96000,"a",17);
        Check(early.Match(0,96000)=="a","Confirmation resolves recent unbound slot evidence");
        early.Add(96000,144000,null,33);
        Check(early.Match(0,144000)==null,"Different unresolved stream channel cannot inherit a voice");
        var shortReply=new SpeakerTimeline();
        shortReply.Add(14400,48000,"a",17);
        Check(shortReply.Match(0,72000)=="a","ASR pre-roll and trailing silence do not prevent confirmed voice");
        var brief=new SpeakerTimeline();
        brief.Add(24000,36000,"a",17);
        Check(brief.Match(0,60000)=="a","Short confirmed reply survives VAD padding");
        brief.Add(36000,60000,null,18);
        Check(brief.Match(0,60000)==null,"Unresolved different channel cannot borrow confirmed voice");
        var alternating=new SpeakerTimeline();
        alternating.Add(0,48000,"a",17);alternating.Add(48000,96000,"b",18);
        alternating.Add(96000,144000,"a",17);
        var alternatingTurns=alternating.Partition(0,144000);
        Check(alternatingTurns.Select(x=>x.Track).SequenceEqual(new[]{"a","b","a"}),"Reuse the returning confirmed voice");
        Check(alternatingTurns[0].First==0&&alternatingTurns[^1].End==144000&&
            alternatingTurns.Zip(alternatingTurns.Skip(1)).All(x=>x.First.End==x.Second.First),"Turn boundaries account for all PCM");
        var quiet=new byte[SurfaceWire.AudioRate/2];
        Check(!SpeakerActivity.HasSignal(quiet),"Silent audio must not wake speaker inference");
        for(int i=0;i<SurfaceWire.AudioRate/50;i++)
            BinaryPrimitives.WriteInt16LittleEndian(quiet.AsSpan((i+1000)*2),(short)(i%2==0?1000:-1000));
        Check(SpeakerActivity.HasSignal(quiet),"Brief speech activity must wake speaker inference");
        Check(SpeakerActivity.QuietHoldFrames==3*SurfaceWire.AudioRate,"Conversational speaker continuity budget");
        Check(SpeechSetup.SpeakerBackend()==("cuda",0),"Default speaker GPU without environment configuration");
        Check(SpeechSetup.SpeakerBackend(" "," ")==("cuda",0),"Empty overrides use automatic CUDA defaults");
        Check(SpeechSetup.SpeakerBackend("cpu")==("cpu",-1)&&SpeechSetup.SpeakerBackend(null,"-1")==("cpu",-1),
            "Explicit CPU override");
        Check(SpeechSetup.SpeakerBackend("cuda","1")==("cuda",1),"Explicit alternate GPU");
        try{SpeechSetup.SpeakerBackend("cpu","0");throw new Exception("Conflicting backend accepted");}catch(SpeechSetupException){}
        Check(SpeechSetup.OutputBackend(null)=="wasapi"&&SpeechSetup.OutputBackend("directsound")=="directsound"&&SpeechSetup.OutputBackend("wasapi")=="wasapi","Playback backend selection");
        try{SpeechSetup.OutputBackend("invalid");throw new Exception("Invalid backend accepted");}catch(SpeechSetupException){}
        Check(!SpeechSetup.ShouldStartPlayback(0,24000,true)&&!SpeechSetup.ShouldStartPlayback(4800,24000,false),
            "Do not start an idle or underfilled device");
        Check(SpeechSetup.ShouldStartPlayback(24000,24000,false)&&SpeechSetup.ShouldStartPlayback(4800,24000,true),
            "Start on adaptive lead or a short complete phrase");
        Check(SpeechSetup.SpeechMaxSegmentMs==12000&&SpeechSetup.SpeechSilenceEndMs==800&&SpeechSetup.SpeechProviderStallMs==30000,
            "Longer natural speech boundaries and independent provider inactivity limit");
        var reading=new VoiceReading(VoicePresentation.Male,.9f);
        var readingPcm=new byte[SurfaceVoiceReadingWire.MinBytes];
        var readingRequest=SurfaceVoiceReadingWire.ReadRequest(SurfaceVoiceReadingWire.Request(7,readingPcm));
        Check(readingRequest.Id==7&&readingRequest.Pcm.SequenceEqual(readingPcm),"Bounded neural request correlation");
        Check(SurfaceVoiceReadingWire.ReadReply(SurfaceVoiceReadingWire.Reply(7,reading))==(7ul,reading),"Neural reply correlation");
        try{SurfaceVoiceReadingWire.Request(7,new byte[2]);throw new Exception("Tiny neural request accepted");}catch(InvalidDataException){}
        var m=new VoicePreset("astral-stream","male","","");
        var f=new VoicePreset("Elusiaa","female","","");
        var forged=new VoicePreset("forged-x","forged-x","","");
        Check(VoicePreset.Select(null,reading,m,f,f)==m,"Male-class provisional fallback");
        Check(VoicePreset.Select(null,new VoiceReading(VoicePresentation.Female,.9f),m,f,m)==f,"Female-class provisional fallback");
        Check(VoicePreset.Select(forged,reading,m,f,f)==forged,"Ready synthetic voice always wins");
        Check(VoicePreset.Select(null,reading,null,f,f)==f,"Missing preset retains configured fallback");
        CheckNeuralTurnsAsync().GetAwaiter().GetResult();
        CheckNeuralPromotionAsync().GetAwaiter().GetResult();
        CheckNeuralAlternationAsync().GetAwaiter().GetResult();
        CheckInterpretationOutput();
        Console.WriteLine("Speech framing, PCM, capture scope, setup, buffering, output startup and local service boundary checks passed.");
    }
    // Drive the actual renderer callback without opening a physical device.
    // Exact production conversion, packets, FIFO, startup/end and accounting.
    private static void CheckInterpretationOutput(){
        using var stop=new CancellationTokenSource(TimeSpan.FromSeconds(5));
        const ulong epoch=97;
        using var output=new InterpretationOutput(epoch,stop,startDevice:false);
        byte[] Mono(short sample){
            byte[] bytes=new byte[480*2];
            for(int i=0;i<480;i++)BinaryPrimitives.WriteInt16LittleEndian(bytes.AsSpan(i*2),sample);
            return bytes;
        }
        var resampler=new Pcm24ToStereo48();
        byte[] pcm=resampler.Convert(Mono(1000));
        output.Submit(new(SurfaceWire.Pcm,epoch,1,0,(uint)(pcm.Length/4),0,0,pcm),stop.Token);
        byte[] buffer=new byte[960*4];
        Check(output.Read(buffer,0,buffer.Length)==buffer.Length&&buffer.All(x=>x==0)&&output.DeliveredFrames==0,
            "Underfilled phrase must not be consumed by real renderer callback.");
        output.Submit(new(SurfaceWire.End,epoch,1,1,0,0,0,[]),stop.Token);
        Array.Clear(buffer);output.Read(buffer,0,buffer.Length);
        Check(BinaryPrimitives.ReadInt16LittleEndian(buffer.AsSpan(400*4))==1000&&
            BinaryPrimitives.ReadInt16LittleEndian(buffer.AsSpan(400*4+2))==1000&&output.DeliveredFrames==960,
            "Real callback drains exact resampled stereo speech.");
        byte[] second=new Pcm24ToStereo48().Convert(Mono(-2000));
        output.Submit(new(SurfaceWire.Pcm,epoch,2,0,(uint)(second.Length/4),0,0,second),stop.Token);
        output.Submit(new(SurfaceWire.End,epoch,2,1,0,0,0,[]),stop.Token);
        output.Read(buffer,0,buffer.Length);
        Check(BinaryPrimitives.ReadInt16LittleEndian(buffer.AsSpan(400*4))==-2000&&
            output.DeliveredFrames==1920&&output.SubmittedFrames==1920&&output.QueuedFrames==0,
            "Next phrase arrives in order through the same callback.");
        output.Read(buffer,0,buffer.Length);
        Check(buffer.All(x=>x==0)&&output.DeliveredFrames==1920,"Idle callback produces silence, not stale PCM.");
        try{output.Submit(new(SurfaceWire.Pcm,epoch-1,3,0,960,0,0,pcm),stop.Token);throw new Exception("Stale epoch accepted");}
        catch(InvalidDataException){}
    }
    private static async Task CheckNeuralTurnsAsync(){
        var answer=new TaskCompletionSource<VoiceReading>(TaskCreationOptions.RunContinuationsAsynchronously);
        var second=new TaskCompletionSource<VoiceReading>(TaskCreationOptions.RunContinuationsAsynchronously);
        int requests=0;
        await using var readings=new SpeakerNeuralReadings((_,ct)=>
            (Interlocked.Increment(ref requests)==1?answer.Task:second.Task).WaitAsync(ct),CancellationToken.None);
        var pcm=new byte[SurfaceVoiceReadingWire.MaxBytes];
        readings.Observe(0,48000,17,null,pcm,false); // before CAM++ identity exists
        readings.Observe(48000,96000,18,"known",pcm,true);
        answer.SetResult(new(VoicePresentation.Male,.9f));
        for(int i=0;i<100&&readings.Get(null,0,48000)==null;i++)await Task.Delay(10);
        Check(readings.Get(null,0,48000)?.Presentation==VoicePresentation.Male,"Unknown turn resolves asynchronously");
        Check(readings.Get("known",48000,96000)==null,"Late result cannot cross channel/turn");
        Check(readings.Get(null,0,96000)==null,"Mixed turns do not borrow a reading");
        readings.Observe(96000,144000,33,null,pcm,false);
        Check(readings.Get(null,96000,144000)==null,"New generation never inherits old provisional result");
    }
    private static async Task CheckNeuralAlternationAsync(){
        int calls=0;
        var pcm=new byte[SurfaceVoiceReadingWire.MaxBytes];
        var shortPcm=new byte[8000]; // 250 ms exclusive speech
        var result=new VoiceReading(VoicePresentation.Male,.99f);
        await using var readings=new SpeakerNeuralReadings((_,_)=>{
            Interlocked.Increment(ref calls);return Task.FromResult(result);
        },CancellationToken.None);
        readings.Observe(0,48000,17,"a",pcm,false);
        Check(await readings.GetForRenderAsync("a",0,48000,CancellationToken.None)==result,"First speaker classified");
        for(int i=0;i<3;i++){
            long start=48000+i*60000;
            readings.Observe(start,start+12000,18,null,shortPcm,false);
            readings.Observe(start+12000,start+60000,17,"a",pcm,false);
        }
        Check(await readings.GetForRenderAsync(null,168000,180000,CancellationToken.None)==result,"Short second-speaker replies accumulate a separate reading");
        readings.Observe(228000,240000,18,null,shortPcm,false);
        Check(readings.Get(null,228000,240000)==result,"Returning unbound channel reuses provisional class");
        readings.Observe(240000,252000,18,"b",shortPcm,false);
        Check(readings.Get("b",240000,252000)==result,"Second track inherits its channel reading on confirmation");
        Check(readings.Get(null,228000,252000)==result,"Known class survives brief interjections");
        Check(calls==2,"Exactly one reading per alternating channel");
        readings.Observe(252000,264000,18,"c",shortPcm,true);
        Check(readings.Get("c",252000,264000)==null,"Recycled channel cannot borrow old class after track change");
        readings.Observe(264000,276000,34,null,shortPcm,false);
        Check(readings.Get(null,264000,276000)==null,"Unbound new generation cannot inherit channel class");
        readings.Observe(276000,288000,34,"b",shortPcm,false);
        Check(readings.Get("b",276000,288000)==result,"Second confirmed track keeps class across generations");
        readings.Observe(288000,300000,33,"a",shortPcm,false);
        Check(readings.Get(null,276000,300000)==result,"Mixed identities with matching classes use common provisional preset");
        var p=new SpeakerProfile("p",[1f,0f]);
        var q=new SpeakerProfile("q",[0f,-1f]);
        var usable=SpeakerProfileIndex.Decide([.65f,(float)Math.Sqrt(1-.65*.65)],[p,q],null,0);
        Check(usable.Id=="p"&&usable.Collect&&!usable.Learn,"Moderate returning match can collect but not alter embedding");
    }

    private static async Task CheckNeuralPromotionAsync(){
        var answer=new TaskCompletionSource<VoiceReading>(TaskCreationOptions.RunContinuationsAsynchronously);
        var pcm=new byte[SurfaceVoiceReadingWire.MaxBytes];
        int calls=0;
        await using var readings=new SpeakerNeuralReadings((_,ct)=>{
            Interlocked.Increment(ref calls);return answer.Task.WaitAsync(ct);
        },CancellationToken.None);
        readings.Observe(0,48000,17,null,pcm,false);
        readings.Observe(48000,96000,17,"a",pcm,false);
        var rendering=readings.GetForRenderAsync("a",0,96000,CancellationToken.None);
        answer.SetResult(new(VoicePresentation.Male,.95f));
        Check((await rendering)?.Presentation==VoicePresentation.Male,"In-flight provisional promise follows confirmed track");
        readings.Observe(96000,100800,0,null,[],false);
        readings.Observe(144000,192000,33,"a",pcm,false);
        Check(readings.Get("a",144000,192000)?.Presentation==VoicePresentation.Male,"Confirmed reading survives a new generation");
        Check(calls==1,"A confirmed cached reading avoids duplicate inference");
        readings.Observe(192000,240000,34,"b",pcm,true);
        Check(readings.Get("b",192000,240000)==null,"Different speaker cannot inherit cached reading");
        Check(readings.Get("a",144000,240000)==null,"Conflicting tracks reject cached presentation");

        await using var prior=new SpeakerNeuralReadings((_,_)=>Task.FromResult(new VoiceReading(VoicePresentation.Female,.95f)),CancellationToken.None);
        prior.Observe(0,48000,17,null,pcm,false);
        for(int i=0;i<100&&prior.Get(null,0,48000)==null;i++)await Task.Delay(10);
        Check(prior.Get(null,0,48000)?.Presentation==VoicePresentation.Female,"Reading can arrive before identity");
        prior.Observe(48000,50400,0,null,[],false);
        prior.Observe(50400,98400,17,"a",pcm,false);
        prior.Observe(144000,192000,33,"a",pcm,false);
        Check(prior.Get("a",144000,192000)?.Presentation==VoicePresentation.Female,"Completed reading promoted on later confirmation");

        var never=new TaskCompletionSource<VoiceReading>(TaskCreationOptions.RunContinuationsAsynchronously);
        await using var slow=new SpeakerNeuralReadings((_,ct)=>never.Task.WaitAsync(ct),CancellationToken.None);
        slow.Observe(0,48000,17,null,pcm,false);
        Check(await slow.GetForRenderAsync(null,0,48000,CancellationToken.None)==null,"Slow classifier never indefinitely blocks rendering");
    }
}
