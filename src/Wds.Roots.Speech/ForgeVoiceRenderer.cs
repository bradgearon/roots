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
            using var profile=JsonDocument.Parse(File.ReadAllText(Path.Combine(root,"src","Wds.SixStars.Api","Content","Stars","elusiaa.json")));
            var p=profile.RootElement;
            string actor=p.GetProperty("actorId").GetString()!;
            string clone=p.GetProperty("voiceCloneAudioFile").GetString()!;
            return Validate(new(actor,id??p.GetProperty("voiceId").GetString()!,
                reference??(id==null?Path.Combine(root,"src","Wds.SixStars.Api","Content","VoiceClones",clone):""),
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
        if(string.IsNullOrWhiteSpace(p.VoiceId)||p.VoiceId.Length>128||
            (p.Reference.Length!=0&&(!Path.IsPathFullyQualified(p.Reference)||!File.Exists(p.Reference))))
            throw new ArgumentException("A registered voice or existing local reference WAV is required.");
        return p;
    }
}

// A narrow Forge operation, not actor.respond or conversational generation.
// Bind the existing in-process Forge request/actor envelope to Six Stars'
// actual local IStreamingVoiceGenerator. No character state/review mutation.
internal sealed class ForgeVoiceRenderer(IStreamingVoiceGenerator generator,VoicePreset preset)
{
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

internal sealed class Pcm24ToStereo48
{
    private short previous;
    private bool started;
    public byte[] Convert(ReadOnlySpan<byte> mono){
        if(mono.Length%2!=0)throw new InvalidDataException("Incomplete PCM sample.");
        byte[] result=new byte[checked(mono.Length*4)];
        for(int i=0;i<mono.Length/2;i++){
            short s=BinaryPrimitives.ReadInt16LittleEndian(mono[(i*2)..]);
            if(!started){previous=s;started=true;}
            short middle=(short)(((int)previous+s)/2);
            BinaryPrimitives.WriteInt16LittleEndian(result.AsSpan(i*8),middle);
            BinaryPrimitives.WriteInt16LittleEndian(result.AsSpan(i*8+2),middle);
            BinaryPrimitives.WriteInt16LittleEndian(result.AsSpan(i*8+4),s);
            BinaryPrimitives.WriteInt16LittleEndian(result.AsSpan(i*8+6),s);
            previous=s;
        }
        return result;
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
    public int Read(byte[] buffer,int offset,int count){
        int aligned=count-count%4;
        reader.ReadInterpretation(MemoryMarshal.Cast<byte,short>(buffer.AsSpan(offset,aligned)));
        buffer.AsSpan(offset+aligned,count-aligned).Clear();
        consumed.Set();
        return count;
    }
    public void Submit(SurfaceAudioPacket p,CancellationToken ct){
        if(p.Epoch!=epoch)throw new InvalidDataException("Wrong output epoch.");
        while(reader.BufferedSpeechFrames>SurfaceWire.AudioRate*3){
            int which=WaitHandle.WaitAny([consumed,ct.WaitHandle],1000);
            ct.ThrowIfCancellationRequested();
            if(which==WaitHandle.WaitTimeout)throw new IOException("Audio output is no longer draining.");
        }
        ct.ThrowIfCancellationRequested();
        if(!reader.Accept(p,Environment.TickCount64))throw new IOException("Speech output order or capacity exceeded.");
    }
    public void Dispose(){
        reader.Disconnect();
        device.PlaybackStopped-=OnStopped;
        device.Stop();device.Dispose();consumed.Dispose();
    }
}
