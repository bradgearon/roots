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
    public static (uint Frames,ulong Qpc,uint Flags) Header(ReadOnlySpan<byte> h){
        if(h.Length!=16)throw new InvalidDataException("Incomplete capture header.");
        uint count=BinaryPrimitives.ReadUInt32LittleEndian(h);
        ulong qpc=BinaryPrimitives.ReadUInt64LittleEndian(h[8..]);
        uint flags=BinaryPrimitives.ReadUInt32LittleEndian(h[4..]);
        if(count is 0 or >SurfaceWire.MaxAudioFrames||flags>1||qpc==0)
            throw new InvalidDataException("Invalid capture frame.");
        return(count,qpc,flags);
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
