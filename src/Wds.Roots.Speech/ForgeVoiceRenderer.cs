// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Text.Json;
using NAudio.Wave;
using NAudio.CoreAudioApi;
using Wds.Roots.Api.Surface;
using Wds.SixStars.Api.Forge.Contracts;
using Wds.SixStars.Api.Voice;

namespace Wds.Roots.Speech;

internal sealed record VoicePreset(string Actor,string VoiceId,string Reference,string ReferenceText)
{
    public static VoicePreset Load(string root,string selection,string? id,string? reference,string? referenceText)
    {
        if(selection=="astral"&&!string.IsNullOrWhiteSpace(id))
            return Validate(new("astral-stream",id,reference??"",referenceText??""));
        if(selection is "elusiaa" or "astral"){
            // Referenced project content is copied beside the built application.
            // Never require a developer checkout at runtime.
            // Six Stars' default Astral Sun voice template borrows Benaveil;
            // the actor identity stays astral-stream.
            string profileName=selection=="astral"?"benaveil":"elusiaa";
            string profilePath=SpeechSetup.RequireFile(Path.Combine(root,"Content","Stars",profileName+".json"),
                profileName+" voice profile","Rebuild with build-speech.cmd or select an existing registered voice with --voice default --voice-id ID.");
            using var profile=JsonDocument.Parse(File.ReadAllText(profilePath));
            var p=profile.RootElement;
            string actor=selection=="astral"?"astral-stream":p.GetProperty("actorId").GetString()!;
            string clone=p.GetProperty("voiceCloneAudioFile").GetString()!;
            return Validate(new(actor,id??p.GetProperty("voiceId").GetString()!,
                reference??(id==null?Path.Combine(root,"Content","VoiceClones",clone):""),
                referenceText??(id==null&&p.TryGetProperty("voiceCloneRefText",out var refText)?refText.GetString()??"":"")));
        }
        if(selection=="default"&&!string.IsNullOrWhiteSpace(id))
            return Validate(new("Default",id,reference??"",referenceText??""));
        throw new ArgumentException("Choose elusiaa, astral, or default with an existing --voice-id.");
    }
    public static VoicePreset? TryNeuralPreset(string selection){
        try{
            string? id=selection=="astral"?Environment.GetEnvironmentVariable("ROOTS_ASTRAL_VOICE_ID"):null;
            return Load(AppContext.BaseDirectory,selection,string.IsNullOrWhiteSpace(id)?null:id,null,null);
        }catch(Exception ex){
            Console.Error.WriteLine($"Neural voice preset {selection} unavailable ({ex.GetType().Name}); retaining configured fallback.");
            return null;
        }
    }
    public static VoicePreset Select(VoicePreset? ready,VoiceReading? reading,VoicePreset? astral,VoicePreset? elusiaa,VoicePreset fallback)=>
        ready??(reading?.Presentation switch{
            VoicePresentation.Male=>astral,
            VoicePresentation.Female=>elusiaa,
            _=>null
        })??fallback;
    private static VoicePreset Validate(VoicePreset p){
        if(string.IsNullOrWhiteSpace(p.VoiceId)||p.VoiceId.Length>128)
            throw new SpeechSetupException("A valid registered voice ID is required.");
        if(p.Reference.Length!=0)SpeechSetup.RequireFile(p.Reference,"Voice reference WAV",
            "Supply --voice-reference with an existing WAV, or use a voice ID already registered with your local TTS service.");
        return p;
    }
}

// A narrow Forge operation, not actor.respond or conversational generation.
// Bind the existing in-process Forge request/actor envelope to Six Stars'
// actual local IStreamingVoiceGenerator. No character state/review mutation.
internal sealed class ForgeVoiceRenderer(IStreamingVoiceGenerator generator,VoicePreset preset)
{
    // Share the existing generator and its in-memory registered voice cache.
    public ForgeVoiceRenderer WithPreset(VoicePreset selected)=>selected==preset?this:new(generator,selected);
    public async Task RenderAsync(ForgeServiceRequest request,ulong epoch,ulong element,
        Action<SurfaceAudioPacket> emit,CancellationToken ct)
    {
        if(request.SchemaVersion!=1||request.Operation!=ForgeOperations.VoiceRender||
            request.Actor.ForgeId!="six-stars"||request.Actor.ActorId!=preset.Actor||
            !request.Input.TryGetValue("text",out string? text)||string.IsNullOrWhiteSpace(text)||
            text.Length>4096||!request.Input.TryGetValue("language",out string? language)||
            !VoiceLanguageNormalizer.IsSupported(language)||language=="auto")
            throw new ArgumentException("Invalid Forge voice.render request.");
        uint ordinal=0;
        int nextChunk=0;
        bool completed=false;
        Exception? error=null;
        var resampler=new Pcm24ToStereo48();
        void Chunk(object? sender,AudioChunkEventArgs e){
            ct.ThrowIfCancellationRequested();
            if(e.ChunkIndex!=nextChunk++||!e.IsStreamingPcmWindow||
                e.AudioData.Length==0||e.AudioData.Length>1024*1024)
                throw new InvalidDataException("Unexpected Six Stars streaming PCM window.");
            using var wav=new WaveFileReader(new MemoryStream(e.AudioData,false));
            if(wav.WaveFormat.SampleRate!=24000||wav.WaveFormat.Channels!=1||
                wav.WaveFormat.BitsPerSample!=16||wav.WaveFormat.Encoding!=WaveFormatEncoding.Pcm||
                wav.Length<=0||wav.Length>24000*2*5||wav.Length%2!=0)
                throw new InvalidDataException("Expected local Qwen PCM16 24 kHz mono.");
            byte[] pcm=new byte[(int)wav.Length];wav.ReadExactly(pcm);
            byte[] stereo=resampler.Convert(pcm);
            for(int at=0;at<stereo.Length;){
                int bytes=Math.Min(SurfaceWire.MaxAudioFrames*4,stereo.Length-at);
                emit(new(SurfaceWire.Pcm,epoch,element,ordinal++,(uint)(bytes/4),0,0,stereo.AsSpan(at,bytes).ToArray()));
                at+=bytes;
            }
        }
        void Complete(object? sender,GenerationCompleteEventArgs e){
            completed=!e.WasCancelled&&e.TotalChunks==nextChunk&&nextChunk>0;
        }
        void Error(object? sender,GenerationErrorEventArgs e){
            error=e.Exception??new IOException("Six Stars voice generator reported failure.");
        }
        generator.AudioChunkReady+=Chunk;generator.GenerationComplete+=Complete;generator.GenerationError+=Error;
        try{
            using var cancel=ct.Register(generator.CancelGeneration);
            await generator.GenerateStreamingAsync(new VoiceSynthesisRequest{
                SessionId=request.RequestId,StarId=preset.Actor,Text=text,TextParts=[text],
                VoiceSettings=new StarVoiceSettings{
                    StarId=preset.Actor,VoiceId=preset.VoiceId,Language=VoiceLanguageNormalizer.Normalize(language),
                    VoiceCloneAudioFile=preset.Reference,VoiceCloneRefText=preset.ReferenceText,
                    XVectorOnly=string.IsNullOrWhiteSpace(preset.ReferenceText)
                }
            },ct);
            ct.ThrowIfCancellationRequested();
            if(error!=null||!completed||ordinal==0)throw new IOException("Incomplete Forge voice rendering.",error);
            emit(new(SurfaceWire.End,epoch,element,ordinal,0,0,0,[]));
        }finally{
            generator.AudioChunkReady-=Chunk;generator.GenerationComplete-=Complete;generator.GenerationError-=Error;
        }
    }
}

// One output for the entire session, created only when translated PCM is
// ready. No device churn between phrases; the reader emits silence when idle.
internal sealed class InterpretationOutput : IWaveProvider,IDisposable
{
    private readonly SmartSurfaceAudioReader reader=new();
    private readonly AutoResetEvent consumed=new(false);
    private readonly object deviceGate=new();
    private IWavePlayer? device;
    private SpeechRuntimeException? failure;
    private readonly CancellationTokenSource stop;
    private readonly ulong epoch;
    private readonly string backend;
    private readonly bool startDevice;
    private int disabled,firstRead;
    private long submittedFrames,deliveredFrames;
    public WaveFormat WaveFormat {get;}=new(SurfaceWire.AudioRate,16,2);
    public long Underflows=>reader.Underflows;
    public int QueuedFrames=>reader.BufferedSpeechFrames;
    public int StartupFrames=>reader.StartupFrames;
    public SpeechRuntimeException? Failure=>Volatile.Read(ref failure);
    public string Backend=>backend;
    public bool CallbackActive=>Volatile.Read(ref firstRead)!=0;
    public long SubmittedFrames=>Interlocked.Read(ref submittedFrames);
    public long DeliveredFrames=>Interlocked.Read(ref deliveredFrames);
    public InterpretationOutput(ulong epoch,CancellationTokenSource stop,bool startDevice=true){
        this.epoch=epoch;this.stop=stop;this.startDevice=startDevice;
        backend=SpeechSetup.OutputBackend(Environment.GetEnvironmentVariable("ROOTS_SPEECH_OUTPUT"));
        reader.Begin(epoch);
        if(!reader.Accept(new(SurfaceWire.Reset,epoch,0,0,0,0,0,[]),Environment.TickCount64))
            throw new InvalidOperationException();
    }
    private SpeechRuntimeException DeviceError(string stage,Exception? ex){
        string detail=ex==null?"unexpected stop":
            ex.GetType().Name+" (HRESULT 0x"+ex.HResult.ToString("X8",System.Globalization.CultureInfo.InvariantCulture)+")"+
            (ex.HResult==unchecked((int)0x80004001)?" [E_NOTIMPL; backend operation not implemented]":"");
        return new SpeechRuntimeException(backend+" output "+stage+": "+detail,ex);
    }
    private void OnStopped(object? sender,StoppedEventArgs e){
        // Do not call Stop/Dispose from the driver's callback thread.
        if(Volatile.Read(ref disabled)!=0||!ReferenceEquals(sender,Volatile.Read(ref device)))return;
        var error=DeviceError("stopped",e.Exception);
        if(Interlocked.CompareExchange(ref failure,error,null)==null){
            Console.Error.WriteLine("Speech playback device: "+error.Message);
            try{consumed.Set();}catch(ObjectDisposedException){}
            try{stop.Cancel();}catch(ObjectDisposedException){}
        }
    }
    private void EnsureStarted(){
        if(!startDevice)return; // internal self-test drives the actual output callback
        lock(deviceGate){
            if(Failure is { } error)throw error;
            if(Volatile.Read(ref disabled)!=0)throw new SpeechRuntimeException("Speech output disabled.");
            if(device!=null)return;
            try{
                // Same backend choices as the Six Stars desktop PCM player.
                // Shared WASAPI is the default after DirectSound returned E_NOTIMPL
                // on the target machine before its first PCM callback.
                IWavePlayer output=backend=="directsound"?new DirectSoundOut(260):
                    new WasapiOut(AudioClientShareMode.Shared,true,100);
                Volatile.Write(ref device,output);
                output.PlaybackStopped+=OnStopped;
                output.Init(this);
                output.Play();
                Console.WriteLine("Roots speech: "+backend+" output start requested; adaptive PCM reservoir ready.");
            }catch(Exception ex){
                var initializationFailure=DeviceError("initialization failed",ex);
                Interlocked.CompareExchange(ref failure,initializationFailure,null);
                throw initializationFailure;
            }
        }
    }
    public int Read(byte[] buffer,int offset,int count)=>Read(buffer.AsSpan(offset,count));
    public int Read(Span<byte> buffer){
        int aligned=buffer.Length-buffer.Length%4;
        int delivered=reader.ReadInterpretation(MemoryMarshal.Cast<byte,short>(buffer[..aligned]));
        Interlocked.Add(ref deliveredFrames,delivered);
        buffer[aligned..].Clear();
        if(aligned>0)Interlocked.CompareExchange(ref firstRead,1,0);
        try{consumed.Set();}catch(ObjectDisposedException){} 
        return buffer.Length;
    }
    public void Submit(SurfaceAudioPacket p,CancellationToken ct){
        if(Failure is { } error)throw error;
        if(p.Epoch!=epoch||Volatile.Read(ref disabled)!=0)throw new InvalidDataException("Wrong output epoch or output disabled.");
        while(reader.BufferedSpeechFrames>SurfaceWire.AudioRate*3){
            int which=WaitHandle.WaitAny([consumed,ct.WaitHandle],1000);
            if(Failure is { } failed)throw failed;
            ct.ThrowIfCancellationRequested();
            if(which==WaitHandle.WaitTimeout)throw new SpeechRuntimeException(backend+" output is no longer draining PCM.");
        }
        ct.ThrowIfCancellationRequested();
        if(!reader.Accept(p,Environment.TickCount64))throw new SpeechRuntimeException("Speech output order or capacity exceeded.");
        if(p.Kind!=SurfaceWire.End)Interlocked.Add(ref submittedFrames,(long)p.Frames+p.Head+p.Tail);
        // Wait for the adaptive reservoir, or a short completed phrase. This
        // also prevents idle device failures before any audio has been queued.
        if(SpeechSetup.ShouldStartPlayback(reader.BufferedSpeechFrames,reader.StartupFrames,p.Kind==SurfaceWire.End))
            EnsureStarted();
    }
    public void Disable(){
        if(Interlocked.Exchange(ref disabled,1)!=0)return;
        reader.Disconnect();
        lock(deviceGate){
            var output=Interlocked.Exchange(ref device,null);
            if(output!=null){
                output.PlaybackStopped-=OnStopped;
                try{output.Stop();}catch{}
                try{output.Dispose();}catch{}
            }
        }
    }
    public void Dispose(){
        Disable();consumed.Dispose();
    }
}
