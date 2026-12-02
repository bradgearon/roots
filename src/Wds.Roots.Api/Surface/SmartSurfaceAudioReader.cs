// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Buffers.Binary;

namespace Wds.Roots.Api.Surface;

// Continuous device-clock reader for an explicitly routed application mix.
// Source and estimated background share a frame index (separation alignment),
// but translated speech is an independent ordered FIFO. No lip sync, video
// delay, stretching, per-utterance player, or device restart is required.
public sealed class SmartSurfaceAudioReader
{
    private const int Rate=SurfaceWire.AudioRate;
    private const int SourceCapacity=Rate*2, SpeechCapacity=Rate*6;
    private readonly object gate=new();
    private readonly short[] original=new short[SourceCapacity*2], background=new short[SourceCapacity*2],
        speech=new short[SpeechCapacity*2];
    private readonly long[] backgroundTags=new long[SourceCapacity];
    private readonly int sourceLead;
    private ulong epoch,element,lastElement;
    private uint nextOrdinal;
    private long inputEnd,outputAt,backgroundEnd,speechEnd,speechAt,finishedThrough;
    private bool ready,sourceStarted,speechStarted;
    private double rate=1.0,jitter;
    private long lastPacketMs;
    private int lastPacketFrames;
    private int startup=Rate*500/1000;
    private int rampFrames;
    public SmartSurfaceAudioReader(int sourceLeadMs=160)
    {
        if(sourceLeadMs is <0 or >1000)throw new ArgumentOutOfRangeException(nameof(sourceLeadMs));
        sourceLead=sourceLeadMs*Rate/1000;
        Array.Fill(backgroundTags,-1L);
    }
    public bool ReplacementReady {get{lock(gate)return ready;}}
    public int BufferedSpeechFrames {get{lock(gate)return (int)(speechEnd-speechAt);}}
    public int StartupFrames {get{lock(gate)return startup;}}
    public ulong LastCompletedElement {get{lock(gate)return lastElement;}}
    public long Underflows {get;private set;}
    public void Begin(ulong value)
    {
        if(value==0)throw new ArgumentOutOfRangeException(nameof(value));
        lock(gate){
            epoch=value;inputEnd=outputAt=0;sourceStarted=false;
            LoseProvider();
            rate=1;jitter=0;startup=Rate/2;Underflows=0;
        }
    }
    private void LoseProvider()
    {
        ready=false;Array.Fill(backgroundTags,-1L);backgroundEnd=0;
        speechEnd=speechAt=finishedThrough=0;element=lastElement=0;nextOrdinal=0;
        speechStarted=false;rampFrames=0;lastPacketMs=0;lastPacketFrames=0;
    }
    public void Disconnect(){lock(gate)LoseProvider();} // preserve the original route
    public bool PushOriginal(SurfaceAudioPacket p)
    {
        lock(gate){
            if(p.Kind!=SurfaceWire.OriginalPcm||p.Epoch!=epoch||p.Ordinal!=inputEnd||
               !ValidRaw(p)||inputEnd+p.Frames-outputAt>SourceCapacity){
                LoseProvider();return false;
            }
            for(int i=0;i<(int)p.Frames;i++){
                int at=(int)((inputEnd+i)%SourceCapacity)*2;
                original[at]=BinaryPrimitives.ReadInt16LittleEndian(p.Pcm.AsSpan(i*4));
                original[at+1]=BinaryPrimitives.ReadInt16LittleEndian(p.Pcm.AsSpan(i*4+2));
            }
            inputEnd+=p.Frames;return true;
        }
    }
    private static bool ValidRaw(SurfaceAudioPacket p)=>p.Frames is >0 and <=SurfaceWire.MaxAudioFrames&&
        p.Pcm.Length==(int)p.Frames*4&&p.Head==0&&p.Tail==0&&p.Element==0;
    public bool Accept(SurfaceAudioPacket p,long monotonicMs)
    {
        lock(gate){
            if(p.Epoch!=epoch||epoch==0)return false;
            if(p.Kind==SurfaceWire.Reset){
                LoseProvider();ready=true;return true; // provider acknowledges routing + speech readiness
            }
            if(!ready)return false;
            if(p.Kind==SurfaceWire.BackgroundPcm){
                if(!ValidRaw(p)||p.Ordinal!=backgroundEnd||backgroundEnd+p.Frames>inputEnd){
                    LoseProvider();return false;
                }
                for(int i=0;i<(int)p.Frames;i++){
                    long index=backgroundEnd+i;
                    if(index<outputAt)continue; // cannot revise committed audio
                    int slot=(int)(index%SourceCapacity),at=slot*2;
                    background[at]=BinaryPrimitives.ReadInt16LittleEndian(p.Pcm.AsSpan(i*4));
                    background[at+1]=BinaryPrimitives.ReadInt16LittleEndian(p.Pcm.AsSpan(i*4+2));
                    backgroundTags[slot]=index;
                }
                backgroundEnd+=p.Frames;return true;
            }
            if(p.Kind is not (SurfaceWire.Pcm or SurfaceWire.Silence or SurfaceWire.End)||p.Element==0||
               p.Frames>SurfaceWire.MaxAudioFrames||p.Head>SurfaceWire.MaxAudioFrames||p.Tail>SurfaceWire.MaxAudioFrames||
               (p.Kind==SurfaceWire.Pcm?(p.Frames==0||p.Pcm.Length!=(int)p.Frames*4):
                 (p.Pcm.Length!=0||p.Head!=0||p.Tail!=0||(p.Kind==SurfaceWire.End?p.Frames!=0:p.Frames==0)))){
                LoseProvider();return false;
            }
            if(element==0){
                if(p.Element<=lastElement||p.Ordinal!=0){LoseProvider();return false;}
                element=p.Element;nextOrdinal=0;
            }
            if(p.Element!=element||p.Ordinal!=nextOrdinal){LoseProvider();return false;}
            if(p.Kind==SurfaceWire.End){
                lastElement=element;element=0;nextOrdinal=0;finishedThrough=speechEnd;
                lastPacketMs=0;lastPacketFrames=0;return true;
            }
            long frames=(long)p.Head+p.Frames+p.Tail;
            if(frames+speechEnd-speechAt>SpeechCapacity){
                // Bounded lag; do not continue suppressing after an unserviceable queue.
                LoseProvider();return false;
            }
            if(p.Kind==SurfaceWire.Pcm){
                AppendSilence(p.Head);
                for(int i=0;i<(int)p.Frames;i++){
                    int at=(int)(speechEnd%SpeechCapacity)*2;
                    speech[at]=BinaryPrimitives.ReadInt16LittleEndian(p.Pcm.AsSpan(i*4));
                    speech[at+1]=BinaryPrimitives.ReadInt16LittleEndian(p.Pcm.AsSpan(i*4+2));
                    ++speechEnd;
                }
                AppendSilence(p.Tail);
                // Smooth actual generation speed and inter-packet jitter. Long
                // source pauses between elements do not pollute this estimate.
                if(lastPacketMs>0&&monotonicMs>lastPacketMs){
                    double gap=monotonicMs-lastPacketMs,expected=lastPacketFrames*1000.0/Rate;
                    rate=.75*rate+.25*Math.Clamp(expected/gap,.05,10);
                    jitter=.75*jitter+.25*Math.Abs(gap-expected);
                    double target=500+Math.Max(0,1-rate)*1000+2*jitter;
                    startup=(int)(Math.Clamp(target,500,2200)*Rate/1000);
                }
                lastPacketMs=monotonicMs;lastPacketFrames=(int)p.Frames;
            }else AppendSilence((int)p.Frames);
            ++nextOrdinal;return true;
        }
    }
    private void AppendSilence(int frames){
        for(int i=0;i<frames;i++){
            int at=(int)(speechEnd%SpeechCapacity)*2;speech[at]=speech[at+1]=0;++speechEnd;
        }
    }
    private static short Saturate(int x)=>(short)Math.Clamp(x,short.MinValue,short.MaxValue);
    // No allocations or waits on network/inference in the device callback.
    // Normal gaps expand to zero-valued speech samples, not muted music.
    public void Read(Span<short> interleavedStereo)
    {
        if(interleavedStereo.Length%2!=0)throw new ArgumentException("Incomplete stereo frame.");
        lock(gate){
            for(int i=0;i<interleavedStereo.Length;i+=2){
                if(!sourceStarted&&inputEnd-outputAt>=Math.Max(1,sourceLead))sourceStarted=true;
                if(!sourceStarted||outputAt>=inputEnd){
                    interleavedStereo[i]=interleavedStereo[i+1]=0;continue;
                }
                int slot=(int)(outputAt%SourceCapacity),at=slot*2;
                bool replace=ready&&backgroundTags[slot]==outputAt;
                int l=replace?background[at]:original[at],r=replace?background[at+1]:original[at+1];
                ++outputAt;
                if(replace)MixSpeech(ref l,ref r);
                interleavedStereo[i]=Saturate(l);interleavedStereo[i+1]=Saturate(r);
            }
        }
    }
    // Interpretation is a distinct mode. It never claims the source is
    // routed or mutes/mixes another application's original endpoint.
    // A persistent output callback can drain this FIFO even without source PCM.
    public int ReadInterpretation(Span<short> interleavedStereo)
    {
        if(interleavedStereo.Length%2!=0)throw new ArgumentException("Incomplete stereo frame.");
        lock(gate){
            long before=speechAt;
            for(int i=0;i<interleavedStereo.Length;i+=2){
                int l=0,r=0;
                if(ready)MixSpeech(ref l,ref r);
                interleavedStereo[i]=Saturate(l);interleavedStereo[i+1]=Saturate(r);
            }
            // Speech FIFO frames, excluding idle padding. This is delivery to
            // the output callback, not a claim about audible playback.
            return (int)(speechAt-before);
        }
    }
    private void MixSpeech(ref int l,ref int r)
    {
        long buffered=speechEnd-speechAt;
        if(!speechStarted&&buffered>0&&(buffered>=startup||finishedThrough>speechAt)){
            speechStarted=true;rampFrames=Rate/200; // 5 ms recovery ramp
        }
        if(speechStarted&&buffered>0){
            int pos=(int)(speechAt%SpeechCapacity)*2;
            double gain=rampFrames>0?1.0-rampFrames/(Rate/200.0):1.0;
            l+=(int)(speech[pos]*gain);r+=(int)(speech[pos+1]*gain);
            if(rampFrames>0)--rampFrames;
            ++speechAt;
            // When a completed phrase drains, re-arm the adaptive reservoir
            // for the next still-producing phrase, even if it has queued PCM.
            if(speechAt==finishedThrough){speechStarted=false;rampFrames=0;}
        }else if(speechStarted){
            // An unexpected gap pauses only speech, not the output
            // clock or soundtrack. Refill before the next speech.
            if(element!=0)++Underflows;
            speechStarted=false;
        }

    }
}
