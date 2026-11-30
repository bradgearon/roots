using System.Buffers.Binary;
using Wds.Roots.Api.Surface;

namespace Wds.Roots.Speech;

internal static class SpeechPcm
{
    public static byte[] Mono(byte[] stereo){
        if(stereo.Length==0||stereo.Length%4!=0)throw new InvalidDataException("Incomplete stereo frame.");
        byte[] mono=new byte[stereo.Length/2];
        for(int i=0;i<mono.Length/2;i++){
            int l=BinaryPrimitives.ReadInt16LittleEndian(stereo.AsSpan(i*4));
            int r=BinaryPrimitives.ReadInt16LittleEndian(stereo.AsSpan(i*4+2));
            BinaryPrimitives.WriteInt16LittleEndian(mono.AsSpan(i*2),(short)((l+r)/2));
        }
        return mono;
    }
    public static (uint Frames,ulong Qpc) Header(ReadOnlySpan<byte> h){
        if(h.Length!=16)throw new InvalidDataException("Incomplete capture header.");
        uint count=BinaryPrimitives.ReadUInt32LittleEndian(h);
        ulong qpc=BinaryPrimitives.ReadUInt64LittleEndian(h[8..]);
        if(count is 0 or >SurfaceWire.MaxAudioFrames||BinaryPrimitives.ReadUInt32LittleEndian(h[4..])!=0||qpc==0)
            throw new InvalidDataException("Invalid capture frame.");
        return(count,qpc);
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

internal static class SpeechEndpoint
{
    internal static string Loopback(string value){
        if(!Uri.TryCreate(value,UriKind.Absolute,out var uri)||uri.Scheme!="http"||
            uri.Host!="127.0.0.1"||uri.UserInfo.Length!=0||uri.Query.Length!=0||uri.Fragment.Length!=0)
            throw new ArgumentException("Only explicit numeric loopback HTTP services are accepted.");
        return uri.AbsoluteUri.TrimEnd('/');
    }
}


// Conservative session-local predictor, not a claimed performance profile.
// Seed values only until measured Qwen timings are available. All values are
// independent of transcript content other than its character count.
internal sealed class SpeechLeadPredictor
{
    private double firstMs=500,msPerCharacter=70,productionRate=1.0;
    public double EstimateStartMs(int characters,int queuedFrames,int startupFrames){
        double phrase=Math.Clamp(Math.Max(1,characters)*msPerCharacter,100,12000);
        double reservoir=Math.Min(phrase,Math.Max(1,startupFrames)*1000.0/SurfaceWire.AudioRate);
        double generation=firstMs+reservoir/Math.Clamp(productionRate,0.1,10);
        double queued=Math.Max(0,queuedFrames)*1000.0/SurfaceWire.AudioRate;
        return Math.Max(queued,generation)+150; // conservative device lead
    }
    public void Observe(int characters,double first,double audioMs,double generationMs){
        if(characters<=0||!double.IsFinite(first)||!double.IsFinite(audioMs)||!double.IsFinite(generationMs)||
            first<0||audioMs<=0||generationMs<=0)return;
        firstMs=.7*firstMs+.3*Math.Clamp(first,25,10000);
        msPerCharacter=.7*msPerCharacter+.3*Math.Clamp(audioMs/characters,10,1000);
        double rate=audioMs/Math.Max(1,generationMs-first);
        productionRate=.7*productionRate+.3*Math.Clamp(rate,0.1,10);
    }
}
