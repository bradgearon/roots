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
// Profile metadata is local and scoped to an authorized application or this
// session. The randomly assigned ID never changes with the acoustic samples.
// Retain the original anchor and at most three independently confirmed examples.
internal sealed record SpeakerProfile(string Id,float[] Vector)
{
    public List<float[]> Examples {get;init;}=[];
    public DateTimeOffset? FirstSeenUtc {get;set;}
    public DateTimeOffset? LastSeenUtc {get;set;}
    // Metadata only. A stored ID does not authorize a local file or bypass
    // the authenticated Forge registry lookup.
    public string? ForgeVoiceId {get;set;}
}
internal sealed record SpeakerDecision(string? Id,bool Create,bool Learn,bool Collect,int NovelChecks,string Reason);
internal static class SpeakerProfileIndex
{
    internal const int MaxExamples=3;
    internal static bool Valid(float[]? v)=>v!=null&&v.Length is >0 and <=4096&&
        v.All(float.IsFinite)&&Math.Abs(v.Sum(x=>(double)x*x)-1)<.03;
    internal static double Similarity(float[] a,float[] b){
        if(a.Length!=b.Length)return -1;
        double n=0;for(int i=0;i<a.Length;i++)n+=(double)a[i]*b[i];return n;
    }
    internal static double Score(SpeakerProfile profile,float[] v){
        double best=Similarity(profile.Vector,v);
        foreach(var example in profile.Examples)best=Math.Max(best,Similarity(example,v));
        return best;
    }
    // Greedy playback continuity, conservative enrollment and profile updates.
    // A weak refresh is not evidence that an established speaker disappeared.
    internal static SpeakerDecision Decide(float[] v,IEnumerable<SpeakerProfile> profiles,string? current,int novelChecks){
        var ranked=profiles.Select(x=>(x.Id,Score:Score(x,v))).OrderByDescending(x=>x.Score).ToArray();
        if(ranked.Length==0)return new(null,true,false,true,0,"first speaker");
        var best=ranked[0];
        double margin=ranked.Length==1?2:best.Score-ranked[1].Score;
        bool strong=best.Score>=.72&&margin>=.08;
        bool returning=best.Score>=.50&&margin>=.035;
        // A moderately separated returning match may contribute exclusive
        // PCM to synthetic enrollment. Only strong matches update embeddings.
        bool usableReturn=best.Score>=.60&&margin>=.05;
        if(current!=null){
            double prior=ranked.FirstOrDefault(x=>x.Id==current).Score;
            if(best.Id!=current&&best.Score>=.60&&best.Score-prior>=.10&&margin>=.035)
                return new(best.Id,false,strong,usableReturn,0,"confirmed competing profile");
            if(best.Score<.40){
                if(novelChecks>=1)return new(null,true,false,true,0,"repeated novel profile");
                return new(current,false,false,false,novelChecks+1,"retained known speaker; checking novel result");
            }
            bool confirmed=best.Id==current&&strong;
            bool collect=best.Id==current&&usableReturn;
            return new(current,false,confirmed,collect,0,
                confirmed?"confirmed cached profile":collect?"usable cached profile; collecting exclusive speech":"retained known speaker through weak check");
        }
        if(returning)return new(best.Id,false,strong,usableReturn,0,strong?"confirmed returning profile":usableReturn?"usable returning profile; collecting exclusive speech":"best returning profile");
        if(best.Score<.40)return new(null,true,false,true,0,"new distinct profile");
        return new(null,false,false,false,0,"unresolved profile");
    }
    internal static void Learn(SpeakerProfile profile,float[] vector){
        if(Score(profile,vector)>=.98)return;
        if(profile.Examples.Count>=MaxExamples){
            Array.Clear(profile.Examples[0]);profile.Examples.RemoveAt(0);
        }
        profile.Examples.Add((float[])vector.Clone());
    }
    internal static void Observe(SpeakerProfile profile,DateTimeOffset when){
        when=when.ToUniversalTime();
        if(profile.FirstSeenUtc==null||when<profile.FirstSeenUtc.Value)profile.FirstSeenUtc=when;
        if(profile.LastSeenUtc==null||when>profile.LastSeenUtc.Value)profile.LastSeenUtc=when;
    }
}

internal sealed record SpeakerSlice(long First,long End,string? Track);
internal sealed record SpeakerMatch(string? Track,string Reason,long KnownFrames,long UncertainFrames);

internal sealed class SpeakerTimeline
{
    private sealed record Span(long First,long End,string? Track,long Channel);
    private sealed record Turn(long First,long End,string? Track,long Channel);
    private readonly object gate=new();
    private readonly List<Span> spans=[];
    private const long Rate=SurfaceWire.AudioRate,Horizon=60L*Rate;
    private long evidenceThrough;
    public long EvidenceThrough{get{lock(gate)return evidenceThrough;}}
    public void Add(long first,long end,string? track,long channel=0){
        if(first<0||end<=first)return;
        lock(gate){
            // Native channels are scoped to a streaming epoch. Once a slot is
            // confidently matched, resolve only its recent, previously unbound
            // evidence, stopping at an earlier confirmed identity.
            if(track!=null&&channel!=0){
                for(int i=spans.Count-1;i>=0&&spans[i].End>=first-2*Rate;i--){
                    var prior=spans[i];
                    if(prior.Channel!=channel)continue;
                    if(prior.Track!=null)break;
                    spans[i]=prior with{Track=track};
                }
            }
            spans.RemoveAll(x=>x.End<end-Horizon);
            if(spans.Count>=1024)spans.RemoveAt(0);
            spans.Add(new(first,end,track,channel));
            evidenceThrough=Math.Max(evidenceThrough,end);
        }
    }
    private Span[] Snapshot(long first,long end){
        lock(gate)return spans.Where(x=>x.First<end&&x.End>first).ToArray();
    }
    private static SpeakerMatch Assess(long first,long end,Span[] evidence){
        if(first<0||end<=first)return new(null,"invalid interval",0,0);
        var known=new Dictionary<string,long>(StringComparer.Ordinal);
        var channels=new HashSet<long>();
        long uncertain=0;
        foreach(var span in evidence){
            long overlap=Math.Min(end,span.End)-Math.Max(first,span.First);
            if(overlap<=0)continue;
            if(span.Track==null){uncertain+=overlap;continue;}
            known[span.Track]=known.GetValueOrDefault(span.Track)+overlap;
            if(span.Channel!=0)channels.Add(span.Channel);
        }
        if(known.Count==0)return new(null,"no matched speaker evidence",0,uncertain);
        if(known.Count>1)return new(null,"multiple matched speakers",known.Values.Sum(),uncertain);
        var candidate=known.Single();
        // A different exclusive but unresolved channel is still evidence of
        // a possible speaker change. Do not dub it as the known speaker.
        if(evidence.Any(x=>x.Track==null&&x.Channel!=0&&!channels.Contains(x.Channel)&&
            Math.Min(end,x.End)-Math.Max(first,x.First)>=Rate/10))
            return new(null,"unresolved different speaker",candidate.Value,uncertain);
        long duration=end-first;
        // ASR includes pre-roll and trailing silence; absence of a speech
        // label is not a conflicting speaker. Require meaningful coverage
        // and usable evidence, rather than requiring most of the padded VAD window.
        if(candidate.Value<Math.Min(Rate*12/100,duration/4)||candidate.Value<duration*.20||
            uncertain>candidate.Value*1.25)
            return new(null,"insufficient or ambiguous speaker coverage",candidate.Value,uncertain);
        return new(candidate.Key,"matched",candidate.Value,uncertain);
    }
    public SpeakerMatch Explain(long first,long end)=>Assess(first,end,Snapshot(first,end));
    public string? Match(long first,long end)=>Explain(first,end).Track;

    // Partition at exclusive diarizer turn changes, BEFORE transcription.
    // Preserve every source frame once, including unidentified/overlap audio.
    // Short gaps are divided at their midpoint; long uncertain intervals get
    // their own fallback slice. No speaker selection depends on recent voice
    // activity outside this exact source interval.
    public IReadOnlyList<SpeakerSlice> Partition(long first,long end){
        if(first<0||end<=first)throw new ArgumentException("Invalid speech interval.");
        var evidence=Snapshot(first,end);
        var turns=new List<Turn>();
        foreach(var span in evidence){
            if(span.Track==null&&span.Channel==0)continue;
            long start=Math.Max(first,span.First),stop=Math.Min(end,span.End);
            if(stop<=start)continue;
            if(turns.Count>0){
                var previous=turns[^1];
                bool sameTrack=span.Track!=null&&span.Track==previous.Track;
                bool sameChannel=span.Channel!=0&&span.Channel==previous.Channel&&
                    (span.Track==null||previous.Track==null||span.Track==previous.Track);
                if(sameTrack||sameChannel){
                    turns[^1]=previous with{End=Math.Max(previous.End,stop),Track=previous.Track??span.Track};
                    continue;
                }
            }
            turns.Add(new(start,stop,span.Track,span.Channel));
        }
        // Do not create a separate ASR request for a tiny disputed blip.
        // Its evidence is still included in the per-slice confidence check.
        turns.RemoveAll(t=>t.End-t.First<Rate/5);
        if(turns.Count<=1)return [new(first,end,Assess(first,end,evidence).Track)];
        var slices=new List<SpeakerSlice>();
        long cursor=first;
        void Append(long boundary){
            if(boundary<=cursor)return;
            slices.Add(new(cursor,boundary,Assess(cursor,boundary,evidence).Track));
            cursor=boundary;
        }
        const long edge=Rate*6/10;
        if(turns[0].First-first>2*edge)Append(turns[0].First-edge);
        for(int i=1;i<turns.Count;i++){
            var previous=turns[i-1];var next=turns[i];
            // Removing a short uncertain turn may expose two pieces of the
            // same confirmed speaker. Do not split at that artificial join.
            if(previous.Track!=null&&previous.Track==next.Track)continue;
            long gap=next.First-previous.End;
            if(gap>2*edge){Append(previous.End+edge);Append(next.First-edge);}
            else Append(previous.End+gap/2);
        }
        if(end-turns[^1].End>2*edge)Append(turns[^1].End+edge);
        Append(end);
        return slices;
    }
}

// Cheap short-window activity check on the already isolated dialogue stem.
// This is a silence gate, not a speaker classifier. Keep quiet tails and
// a pre-roll around wakeup; do not run a neural model on indefinite silence.
internal static class SpeakerActivity
{
    // Keep the diarizer and its per-slot two-second embedding buffers
    // through ordinary conversational pauses. Long quiet still parks it.
    internal const int QuietHoldFrames=3*SurfaceWire.AudioRate;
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
