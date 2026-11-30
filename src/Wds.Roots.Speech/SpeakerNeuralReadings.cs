// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Diagnostics;
using Wds.Roots.Api.Surface;

namespace Wds.Roots.Speech;

// Ephemeral presentation evidence, not gender identity. Use the same
// generation/channel and two-second backfill horizon as SpeakerTimeline,
// but only promote on a confirmed (not disputed) CAM++ association.
internal sealed class SpeakerNeuralReadings : IAsyncDisposable
{
    private sealed class Turn(long channel,long first,long end,string? track,bool associable){
        public readonly long Channel=channel,First=first;
        public readonly bool Associable=associable;
        public long End=end;
        public string? Track=track;
        public byte[]? Sample;
        public int Used;
        public Task? Work;
        public long RetryAfter;
        public VoiceReading? Reading;
        public bool Pending=>Work is { IsCompleted:false };
    }
    private readonly Func<byte[],CancellationToken,Task<VoiceReading>> request;
    private readonly CancellationTokenSource stop;
    private readonly object gate=new();
    private readonly List<Turn> turns=[];
    private readonly Dictionary<string,VoiceReading> profiles=new(StringComparer.Ordinal);
    private readonly List<Task> jobs=[];
    private Turn? current;
    private long unavailableUntil;
    private const long Rate=SurfaceWire.AudioRate;
    internal const int RenderGraceMs=500;
    public SpeakerNeuralReadings(Func<byte[],CancellationToken,Task<VoiceReading>> request,CancellationToken ct){
        this.request=request;stop=CancellationTokenSource.CreateLinkedTokenSource(ct);
    }
    private static void ClearSample(Turn? t){
        if(t?.Sample!=null){Array.Clear(t.Sample);t.Sample=null;t.Used=0;}
    }
    private static string Label(string? track)=>track==null?"unbound":track[..Math.Min(8,track.Length)];
    private void Promote(Turn turn){
        if(!turn.Associable||turn.Track==null||turn.Reading is not { } reading||profiles.Count>=64)return;
        // A first usable reading is sticky for the confirmed track; no
        // repeated inference or preset flip on the next short utterance.
        if(profiles.TryAdd(turn.Track,reading))
            Console.WriteLine($"Voice neural reading: track {Label(turn.Track)} cached {reading.Presentation}-class ({reading.Score:0.00}).");
    }
    public void Observe(long first,long end,long channel,string? confirmedTrack,byte[] pcm,bool voiceReady,
        bool associable=true){
        lock(gate){
            if(stop.IsCancellationRequested||end<=first)return;
            if(channel==0){ClearSample(current);current=null;return;}
            if(current==null||current.Channel!=channel||first<current.End||
                first-current.End>Rate/10||current.Associable!=associable||
                (current.Track!=null&&current.Track!=confirmedTrack)){
                ClearSample(current);
                current=new Turn(channel,first,end,confirmedTrack,associable);turns.Add(current);
            }else{current.End=end;current.Track??=confirmedTrack;}
            var turn=current;
            turns.RemoveAll(x=>x.End<end-60*Rate);
            while(turns.Count>128)turns.RemoveAt(0);
            jobs.RemoveAll(t=>t.IsCompleted);
            if(confirmedTrack!=null&&associable){
                // Confirmation may arrive after the reading, or while the
                // promise is outstanding. Link only recent exclusive turns
                // on this channel in this generation. Never traverse a
                // conflicting channel, disputed match or known identity.
                for(int i=turns.Count-1;i>=0;i--){
                    var prior=turns[i];
                    if(prior.End<first-2*Rate||prior.Channel!=channel||!prior.Associable||
                        (prior.Track!=null&&prior.Track!=confirmedTrack))break;
                    prior.Track=confirmedTrack;
                    Promote(prior);
                }
            }
            bool trackPending=confirmedTrack!=null&&turns.Any(t=>t!=turn&&t.Track==confirmedTrack&&t.Pending);
            if(voiceReady||(confirmedTrack!=null&&profiles.ContainsKey(confirmedTrack))||trackPending||
                turn.Reading!=null||turn.Pending||Environment.TickCount64<Math.Max(turn.RetryAfter,unavailableUntil)){
                ClearSample(turn);return;
            }
            if(turn.Sample==null){turn.Sample=new byte[SurfaceVoiceReadingWire.MaxBytes];turn.Used=0;}
            int count=Math.Min(pcm.Length,turn.Sample.Length-turn.Used)&~1;
            if(count>0){Buffer.BlockCopy(pcm,0,turn.Sample,turn.Used,count);turn.Used+=count;}
            if(turn.Used<SurfaceVoiceReadingWire.MinBytes)return;
            // Do not keep a stale full sample around when the lane is busy.
            if(jobs.Count>=4){ClearSample(turn);return;}
            var sample=turn.Sample.AsSpan(0,turn.Used).ToArray();
            ClearSample(turn);
            turn.Work=Task.Run(()=>ResolveAsync(turn,sample));
            jobs.Add(turn.Work);
        }
    }
    private async Task ResolveAsync(Turn turn,byte[] pcm){
        var clock=Stopwatch.StartNew();
        try{
            using var timeout=CancellationTokenSource.CreateLinkedTokenSource(stop.Token);
            // Allow a cold CUDA session to finish without dropping its first
            // useful reading. Rendering has its own much shorter grace.
            timeout.CancelAfter(TimeSpan.FromSeconds(45));
            var reading=await request(pcm,timeout.Token);
            lock(gate){
                if(stop.IsCancellationRequested||!turns.Contains(turn))return;
                if(reading.Presentation==VoicePresentation.Unavailable){
                    unavailableUntil=Environment.TickCount64+3000;return;
                }
                if(reading.Presentation is not (VoicePresentation.Male or VoicePresentation.Female)){
                    turn.RetryAfter=Environment.TickCount64+750;return;
                }
                turn.Reading=reading;
                Console.WriteLine($"Voice neural reading: {reading.Presentation}-class, score {reading.Score:0.00}; channel {turn.Channel}, track {Label(turn.Track)}, {clock.ElapsedMilliseconds} ms.");
                Promote(turn);
            }
        }catch(OperationCanceledException) when(stop.IsCancellationRequested){}
        catch(Exception ex){
            lock(gate)unavailableUntil=Environment.TickCount64+3000;
            Console.Error.WriteLine("Voice neural reading: "+ex.GetType().Name+"; continuing without classification.");
        }finally{Array.Clear(pcm);}
    }

    // Caller holds gate. Reject contradictory or mixed-channel evidence
    // before using a cached reading; otherwise use the same confirmed
    // track across multiple turns or a single provisional channel.
    private (VoiceReading? Reading,Task[] Pending) Lookup(string? track,long first,long end){
        if(end<=first)return (null,[]);
        long minimum=Math.Min(Rate*12/100,Math.Max(1,(end-first)/4));
        var matching=turns.Where(x=>Math.Min(end,x.End)-Math.Max(first,x.First)>=minimum).ToArray();
        if(track==null){
            if(matching.Select(x=>x.Channel).Distinct().Count()>1||
                matching.Where(x=>x.Track!=null).Select(x=>x.Track).Distinct().Count()>1)return(null,[]);
        }else{
            if(matching.Any(x=>x.Track!=null&&x.Track!=track))return(null,[]);
            var knownChannels=matching.Where(x=>x.Track==track).Select(x=>x.Channel).ToHashSet();
            var unresolved=matching.Where(x=>x.Track==null).Select(x=>x.Channel).Distinct().ToArray();
            if((knownChannels.Count>0&&unresolved.Any(c=>!knownChannels.Contains(c)))||
                (knownChannels.Count==0&&unresolved.Length>1))return(null,[]);
            if(profiles.TryGetValue(track,out var known))return(known,[]);
        }
        var readings=matching.Where(x=>x.Reading.HasValue).Select(x=>x.Reading!.Value).ToArray();
        if(readings.Select(x=>x.Presentation).Distinct().Count()>1)return(null,[]);
        if(readings.Length>0)return(readings.OrderByDescending(x=>x.Score).First(),[]);
        var pending=matching.Where(x=>x.Pending).Select(x=>x.Work!);
        if(track!=null)pending=pending.Concat(turns.Where(x=>x.Track==track&&x.Pending).Select(x=>x.Work!));
        return(null,pending.Distinct().ToArray());
    }
    public VoiceReading? Get(string? track,long first,long end){
        lock(gate)return Lookup(track,first,end).Reading;
    }
    public async Task<VoiceReading?> GetForRenderAsync(string? track,long first,long end,CancellationToken ct){
        var clock=Stopwatch.StartNew();
        while(true){
            (VoiceReading? Reading,Task[] Pending) selection;
            lock(gate)selection=Lookup(track,first,end);
            int remaining=RenderGraceMs-(int)clock.ElapsedMilliseconds;
            if(selection.Reading.HasValue||selection.Pending.Length==0||remaining<=0)return selection.Reading;
            try{await Task.WhenAny(selection.Pending).WaitAsync(TimeSpan.FromMilliseconds(remaining),ct);}
            catch(TimeoutException){return Get(track,first,end);}
        }
    }
    public async ValueTask DisposeAsync(){
        stop.Cancel();Task[] pending;
        lock(gate){pending=jobs.ToArray();foreach(var t in turns)ClearSample(t);}
        try{await Task.WhenAll(pending);}catch{}
        lock(gate){turns.Clear();profiles.Clear();current=null;}
        stop.Dispose();
    }
}
