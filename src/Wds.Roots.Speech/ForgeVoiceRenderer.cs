// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using NAudio.Wave;
using Wds.Roots.Api.Surface;
using Wds.SixStars.Api.Forge.Contracts;
using Wds.SixStars.Api.Voice;

namespace Wds.Roots.Speech;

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
