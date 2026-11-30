// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Text.Json;
using NAudio.Wave;
using Wds.Roots.Api.Surface;
using Wds.SixStars.Api.Forge.Contracts;
using Wds.SixStars.Api.Voice;

namespace Wds.Roots.Speech;

internal sealed record VoicePreset(string Actor,string VoiceId,string Reference,string ReferenceText)
{
    public static VoicePreset Load(string root,string selection,string? id,string? reference,string? referenceText)
    {
        if(selection=="elusiaa"){
            // Referenced project content is copied beside the built application.
            // Never require a developer checkout at runtime.
            string profilePath=SpeechSetup.RequireFile(Path.Combine(root,"Content","Stars","elusiaa.json"),
                "Elusiaa voice profile","Rebuild with build-speech.cmd or select an existing registered voice with --voice default --voice-id ID.");
            using var profile=JsonDocument.Parse(File.ReadAllText(profilePath));
            var p=profile.RootElement;
            string actor=p.GetProperty("actorId").GetString()!;
            string clone=p.GetProperty("voiceCloneAudioFile").GetString()!;
            return Validate(new(actor,id??p.GetProperty("voiceId").GetString()!,
                reference??(id==null?Path.Combine(root,"Content","VoiceClones",clone):""),
                referenceText??(id==null?p.GetProperty("voiceCloneRefText").GetString()!:"")));
        }
        // No Astral Stream asset/registration was found in the checked Six Stars
        // profiles. A user-supplied registered voice ID is required, not guessed.
        if(selection=="astral"&&!string.IsNullOrWhiteSpace(id))
            return Validate(new("AstralStream",id,reference??"",referenceText??""));
        if(selection=="default"&&!string.IsNullOrWhiteSpace(id))
            return Validate(new("Default",id,reference??"",referenceText??""));
        throw new ArgumentException("Choose elusiaa, or astral/default with an existing --voice-id.");
    }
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

// One output for the entire session. A fast producer waits for the device
// callback to consume audio rather than opening a player for every PCM packet.
internal sealed class InterpretationOutput : IWaveProvider,IDisposable
{
    private readonly SmartSurfaceAudioReader reader=new();
    private readonly AutoResetEvent consumed=new(false);
    private readonly DirectSoundOut device=new(100);
    private readonly CancellationTokenSource stop;
    private readonly ulong epoch;
    public WaveFormat WaveFormat {get;}=new(SurfaceWire.AudioRate,16,2);
    public long Underflows=>reader.Underflows;
    public int QueuedFrames=>reader.BufferedSpeechFrames;
    public int StartupFrames=>reader.StartupFrames;
    private int disabled;
    public InterpretationOutput(ulong epoch,CancellationTokenSource stop){
        this.epoch=epoch;this.stop=stop;
        reader.Begin(epoch);
        if(!reader.Accept(new(SurfaceWire.Reset,epoch,0,0,0,0,0,[]),Environment.TickCount64))
            throw new InvalidOperationException();
        device.PlaybackStopped+=OnStopped;
        try{device.Init(this);device.Play();}catch{device.Dispose();consumed.Dispose();throw;}
    }
    private void OnStopped(object? sender,StoppedEventArgs e){
        if(!stop.IsCancellationRequested)stop.Cancel();
    }
    public int Read(byte[] buffer,int offset,int count)=>Read(buffer.AsSpan(offset,count));
    public int Read(Span<byte> buffer){
        int aligned=buffer.Length-buffer.Length%4;
        reader.ReadInterpretation(MemoryMarshal.Cast<byte,short>(buffer[..aligned]));
        buffer[aligned..].Clear();
        consumed.Set();
        return buffer.Length;
    }
    public void Submit(SurfaceAudioPacket p,CancellationToken ct){
        if(p.Epoch!=epoch||Volatile.Read(ref disabled)!=0)throw new InvalidDataException("Wrong output epoch or output disabled.");
        while(reader.BufferedSpeechFrames>SurfaceWire.AudioRate*3){
            int which=WaitHandle.WaitAny([consumed,ct.WaitHandle],1000);
            ct.ThrowIfCancellationRequested();
            if(which==WaitHandle.WaitTimeout)throw new IOException("Audio output is no longer draining.");
        }
        ct.ThrowIfCancellationRequested();
        if(!reader.Accept(p,Environment.TickCount64))throw new IOException("Speech output order or capacity exceeded.");
    }
    public void Disable(){
        if(Interlocked.Exchange(ref disabled,1)!=0)return;
        reader.Disconnect();
        device.PlaybackStopped-=OnStopped;
        try{device.Stop();}catch{}
    }
    public void Dispose(){
        Disable();device.Dispose();consumed.Dispose();
    }
}
