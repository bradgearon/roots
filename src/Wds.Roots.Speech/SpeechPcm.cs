using System.Buffers.Binary;
using System.Runtime.CompilerServices;
using System.Threading.Channels;
using Wds.Roots.Api.Surface;

namespace Wds.Roots.Speech;

internal sealed class SpeechSetupException(string message):Exception(message){}
internal static class SpeechSetup
{
    internal const int SpeechSilenceEndMs=800,SpeechMaxSegmentMs=12000,SpeechProviderStallMs=30000;
    internal const double SpeechRmsThreshold=0.012;
    internal static string OutputBackend(string? value){
        string backend=string.IsNullOrWhiteSpace(value)?"wasapi":value.Trim().ToLowerInvariant();
        if(backend is not ("wasapi" or "directsound"))throw new SpeechSetupException("ROOTS_SPEECH_OUTPUT must be wasapi or directsound.");
        return backend;
    }
    internal static bool ShouldStartPlayback(int buffered,int startup,bool ended)=>buffered>0&&(buffered>=startup||ended);
    internal static (int? Pid,bool Record) CaptureScope(string? requestedPid,bool all,bool record,bool noRecord){
        if(record&&noRecord)throw new ArgumentException("Conflicting recording switches.");
        if(requestedPid==null)return (null,record);
        if(all||!int.TryParse(requestedPid,out int pid)||pid<=0||pid==Environment.ProcessId)
            throw new ArgumentException("Invalid or conflicting source scope.");
        return (pid,!noRecord); // preserve legacy opt-in process recording behavior
    }
    internal static string RequireFile(string path,string label,string remedy){
        if(!Path.IsPathFullyQualified(path)||!File.Exists(path))
            throw new SpeechSetupException(label+" is missing: "+(string.IsNullOrWhiteSpace(path)?"(not configured)":path)+". "+remedy);
        return path;
    }
    internal static string EnvironmentFile(string name)=>RequireFile(Environment.GetEnvironmentVariable(name)??"",name,
        "Set "+name+" to the existing local file; no model is downloaded automatically.");
}
internal sealed record CaptureFrame(uint Offset,uint Frames,DateTimeOffset Start,byte[] Pcm);
internal sealed class SpeechRuntimeException(string message,Exception? inner=null):IOException(message,inner){}

// Limit actual queued PCM duration, not the size of individual WASAPI packets.
internal sealed class AudioFrameQueue(int seconds,string label){
    private readonly Channel<CaptureFrame> queue=Channel.CreateBounded<CaptureFrame>(new BoundedChannelOptions(seconds*200){
        SingleReader=true,SingleWriter=true,FullMode=BoundedChannelFullMode.Wait});
    private long frames;
    public long BufferedFrames=>Interlocked.Read(ref frames);
    public void Add(CaptureFrame frame){
        long pending=Interlocked.Add(ref frames,frame.Frames);
        if(pending>seconds*(long)SurfaceWire.AudioRate||!queue.Writer.TryWrite(frame)){
            Interlocked.Add(ref frames,-(long)frame.Frames);
            throw new SpeechRuntimeException(label+" backlog exceeded ("+seconds+" seconds of PCM); inference is not keeping up.");
        }
    }
    public async IAsyncEnumerable<CaptureFrame> ReadAllAsync([EnumeratorCancellation] CancellationToken ct){
        await foreach(var frame in queue.Reader.ReadAllAsync(ct)){
            Interlocked.Add(ref frames,-(long)frame.Frames);yield return frame;
        }
    }
    public void Complete()=>queue.Writer.TryComplete();
}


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
