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
    // The normal install/launch requires no environment configuration.
    // Overrides are retained only for explicitly selected alternate hardware.
    internal static (string Backend,int Gpu) SpeakerBackend(string? configured=null,string? index=null){
        configured=string.IsNullOrWhiteSpace(configured)?null:configured.Trim().ToLowerInvariant();
        index=string.IsNullOrWhiteSpace(index)?null:index.Trim();
        string backend=configured??(index=="-1"?"cpu":"cuda");
        if(backend is not ("cpu" or "cuda")||
           !int.TryParse(index??(backend=="cpu"?"-1":"0"),out int gpu)||gpu< -1||
           (backend=="cpu"&&gpu!=-1)||(backend=="cuda"&&gpu<0))
            throw new SpeechSetupException("Invalid optional speaker backend override. The default is CUDA device 0.");
        return (backend,gpu);
    }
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

// Bounded recent PCM. Never block WASAPI or terminate on an inference backlog.
// Absolute sample offsets expose discarded intervals to downstream consumers.
internal sealed class AudioFrameQueue(int seconds,string label){
    private readonly Channel<CaptureFrame> queue=Channel.CreateBounded<CaptureFrame>(new BoundedChannelOptions(seconds*200){
        SingleReader=false,SingleWriter=true,FullMode=BoundedChannelFullMode.Wait});
    private readonly object gate=new();
    private long frames,dropped;
    private bool closed;
    public long BufferedFrames{get{lock(gate)return frames;}}
    public long DroppedFrames{get{lock(gate)return dropped;}}
    public long Add(CaptureFrame frame){
        lock(gate){
            if(closed)return 0;
            long limit=seconds*(long)SurfaceWire.AudioRate;
            if(frame.Frames>limit)throw new InvalidDataException(label+" packet exceeds PCM capacity.");
            long lost=0;
            if(frames+frame.Frames>limit){
                // Trim back to half the budget to avoid repeated tiny gaps.
                long target=Math.Min(limit/2,limit-frame.Frames);
                while(frames>target&&queue.Reader.TryRead(out var stale)){
                    frames-=stale.Frames;lost+=stale.Frames;
                }
            }
            while(!queue.Writer.TryWrite(frame)){
                if(!queue.Reader.TryRead(out var stale))throw new InvalidOperationException(label+" queue invariant.");
                frames-=stale.Frames;lost+=stale.Frames;
            }
            frames+=frame.Frames;dropped+=lost;return lost;
        }
    }
    public async IAsyncEnumerable<CaptureFrame> ReadAllAsync([EnumeratorCancellation] CancellationToken ct){
        while(await queue.Reader.WaitToReadAsync(ct)){
            CaptureFrame? next=null;
            lock(gate){if(queue.Reader.TryRead(out var frame)){frames-=frame.Frames;next=frame;}}
            if(next!=null){ct.ThrowIfCancellationRequested();yield return next;}
        }
    }
    public void Complete(){lock(gate){closed=true;queue.Writer.TryComplete();}}
    public void DiscardPending(){lock(gate){while(queue.Reader.TryRead(out var frame))frames-=frame.Frames;}}
}

// Metadata only: match a phrase to the interval actually analyzed by
// the optional speaker worker. Unknown or conflicting voices use the preset.
internal sealed class SpeakerTimeline
{
    private sealed record Span(long First,long End,string? Track);
    private readonly object gate=new();
    private readonly Queue<Span> spans=new();
    private const long Horizon=60L*SurfaceWire.AudioRate;
    public void Add(long first,long end,string? track){
        if(first<0||end<=first)return;
        lock(gate){
            while(spans.Count>0&&(spans.Peek().End<end-Horizon||spans.Count>=1024))spans.Dequeue();
            spans.Enqueue(new(first,end,track));
        }
    }
    public string? Match(long first,long end){
        if(first<0||end<=first)return null;
        lock(gate){
            string? candidate=null;
            long known=0,unknown=0;
            foreach(var span in spans){
                long overlap=Math.Min(end,span.End)-Math.Max(first,span.First);
                if(overlap<=0)continue;
                if(span.Track==null){unknown+=overlap;continue;}
                if(candidate!=null&&candidate!=span.Track)return null;
                candidate=span.Track;known+=overlap;
            }
            return candidate!=null&&known>=(end-first)*.65&&unknown<=SurfaceWire.AudioRate/10?candidate:null;
        }
    }
}

// Cheap short-window activity check on the already isolated dialogue stem.
// This is a silence gate, not a speaker classifier. Keep quiet tails and
// a pre-roll around wakeup; do not run a neural model on indefinite silence.
internal static class SpeakerActivity
{
    internal const int QuietHoldFrames=SurfaceWire.AudioRate;
    internal static bool HasSignal(ReadOnlySpan<byte> pcm){
        const int block=SurfaceWire.AudioRate/50; // 20 ms
        if(pcm.Length%2!=0)throw new InvalidDataException("Incomplete mono PCM.");
        for(int at=0;at<pcm.Length/2;at+=block){
            int n=Math.Min(block,pcm.Length/2-at);
            double energy=0;
            for(int j=0;j<n;j++){
                double x=BinaryPrimitives.ReadInt16LittleEndian(pcm.Slice((at+j)*2,2))/32768.0;
                energy+=x*x;
            }
            if(energy>=n*.003*.003)return true;
        }
        return false;
    }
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
