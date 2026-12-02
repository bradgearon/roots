// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Diagnostics;
using Wds.Roots.Api.Surface;

namespace Wds.Roots.Speech;

// Keep an ephemeral, independent acoustic-presentation lane per exclusive
// diarizer channel within a generation. Alternating short replies must not
// discard another channel's PCM or reading. This is not identity recognition.
internal sealed class SpeakerNeuralReadings : IAsyncDisposable
{
    private sealed class Lane(long channel,long end,string? track){
        public readonly long Channel=channel;
        public long Last=end;
        public string? Track=track;
        public bool Confirmed;
        public byte[]? Sample;
        public int Used;
        public Task? Work;
        public long RetryAfter;
        public VoiceReading? Reading;
        public bool Pending=>Work is { IsCompleted:false };
    }
    private sealed record Turn(long First,long End,Lane Lane);
    private readonly Func<byte[],CancellationToken,Task<VoiceReading>> request;
    private readonly CancellationTokenSource stop;
    private readonly object gate=new();
    private readonly List<Turn> turns=[];
    private readonly Dictionary<long,Lane> lanes=[];
    private readonly Dictionary<string,VoiceReading> profiles=new(StringComparer.Ordinal);
    private readonly List<Task> jobs=[];
    private long unavailableUntil;
    private const long Rate=SurfaceWire.AudioRate;
    private const long LaneHorizon=8*Rate;
    internal const int RenderGraceMs=500;
    public SpeakerNeuralReadings(Func<byte[],CancellationToken,Task<VoiceReading>> request,CancellationToken ct){
        this.request=request;stop=CancellationTokenSource.CreateLinkedTokenSource(ct);
    }
    private static void ClearSample(Lane lane){
        if(lane.Sample!=null){Array.Clear(lane.Sample);lane.Sample=null;lane.Used=0;}
    }
    private static string Label(string? track)=>track==null?"unbound":track[..Math.Min(8,track.Length)];
    private void Promote(Lane lane){
        if(!lane.Confirmed||lane.Track==null||lane.Reading is not { } reading||profiles.Count>=64)return;
        if(profiles.TryAdd(lane.Track,reading))
            Console.WriteLine($"Voice neural reading: track {Label(lane.Track)} cached {reading.Presentation}-class ({reading.Score:0.00}).");
    }
    private VoiceReading? Known(Lane lane)=>
        lane.Track!=null&&profiles.TryGetValue(lane.Track,out var cached)?cached:lane.Reading;

    public void Observe(long first,long end,long channel,string? confirmedTrack,byte[] pcm,bool voiceReady,
        bool associable=true,string? assumedTrack=null){
        lock(gate){
            if(stop.IsCancellationRequested||end<=first)return;
            turns.RemoveAll(t=>t.End<end-60*Rate);
            jobs.RemoveAll(t=>t.IsCompleted);
            if(channel==0)return; // overlap supplies no exclusive sample
            foreach(var pair in lanes.Where(p=>p.Key/16!=channel/16||first-p.Value.Last>LaneHorizon).ToArray()){
                ClearSample(pair.Value);lanes.Remove(pair.Key);
            }
            string? track=confirmedTrack??assumedTrack;
            if(!lanes.TryGetValue(channel,out var lane)||first<lane.Last||
                (track!=null&&lane.Track!=null&&lane.Track!=track)){
                if(lane!=null)ClearSample(lane);
                lane=new Lane(channel,end,track);lanes[channel]=lane;
            }
            lane.Last=end;
            lane.Track??=track;
            // Weak associations permit playback, not promotion to the
            // confirmed track cache. A new distinct track retires this lane.
            if(confirmedTrack!=null&&associable)lane.Confirmed=true;
            else if(!associable)lane.Confirmed=false;
            Promote(lane);
            if(turns.Count>0&&ReferenceEquals(turns[^1].Lane,lane)&&turns[^1].End==first)
                turns[^1]=turns[^1] with{End=end};
            else turns.Add(new(first,end,lane));
            while(turns.Count>512)turns.RemoveAt(0);
            bool trackPending=lane.Track!=null&&turns.Any(t=>!ReferenceEquals(t.Lane,lane)&&
                t.Lane.Track==lane.Track&&t.Lane.Confirmed&&t.Lane.Pending);
            if(voiceReady||Known(lane)!=null||trackPending||lane.Pending||
                Environment.TickCount64<Math.Max(lane.RetryAfter,unavailableUntil)){
                ClearSample(lane);return;
            }
            // Accumulate exclusively labeled speech over short replies on
            // this lane; never combine PCM from two different channels.
            lane.Sample??=new byte[SurfaceVoiceReadingWire.MaxBytes];
            int count=Math.Min(pcm.Length,lane.Sample.Length-lane.Used)&~1;
            if(count>0){Buffer.BlockCopy(pcm,0,lane.Sample,lane.Used,count);lane.Used+=count;}
            if(lane.Used<SurfaceVoiceReadingWire.MinBytes)return;
            if(jobs.Count>=4){ClearSample(lane);return;}
            var sample=lane.Sample.AsSpan(0,lane.Used).ToArray();
            ClearSample(lane);
            lane.Work=Task.Run(()=>ResolveAsync(lane,sample));
            jobs.Add(lane.Work);
        }
    }
    private async Task ResolveAsync(Lane lane,byte[] pcm){
        var clock=Stopwatch.StartNew();
        try{
            using var timeout=CancellationTokenSource.CreateLinkedTokenSource(stop.Token);
            timeout.CancelAfter(TimeSpan.FromSeconds(45));
            var reading=await request(pcm,timeout.Token);
            lock(gate){
                if(stop.IsCancellationRequested||!turns.Any(t=>ReferenceEquals(t.Lane,lane)))return;
                if(reading.Presentation==VoicePresentation.Unavailable){
                    unavailableUntil=Environment.TickCount64+3000;return;
                }
                if(reading.Presentation is not (VoicePresentation.Male or VoicePresentation.Female)){
                    lane.RetryAfter=Environment.TickCount64+750;return;
                }
                lane.Reading=reading;
                Console.WriteLine($"Voice neural reading: {reading.Presentation}-class, score {reading.Score:0.00}; channel {lane.Channel}, track {Label(lane.Track)}, {clock.ElapsedMilliseconds} ms.");
                Promote(lane);
            }
        }catch(OperationCanceledException) when(stop.IsCancellationRequested){}
        catch(Exception ex){
            lock(gate)unavailableUntil=Environment.TickCount64+3000;
            Console.Error.WriteLine("Voice neural reading: "+ex.GetType().Name+"; continuing without classification.");
        }finally{Array.Clear(pcm);}
    }

    // Select only evidence that overlaps the requested phrase, or a cached
    // confirmed track. Mixed identities may use a common presentation
    // class when all material channels agree, never a guessed forged voice.
    private (VoiceReading? Reading,Task[] Pending) Lookup(string? track,long first,long end){
        if(end<=first)return(null,[]);
        long minimum=Math.Min(Rate/10,Math.Max(1,(end-first)/5));
        var matching=turns.Select(t=>(t.Lane,Frames:Math.Min(end,t.End)-Math.Max(first,t.First)))
            .Where(t=>t.Frames>0).GroupBy(t=>t.Lane)
            .Select(g=>(Lane:g.Key,Frames:g.Sum(t=>t.Frames)))
            .Where(t=>t.Frames>=minimum).OrderByDescending(t=>t.Frames).ToArray();
        bool conflicting=track!=null&&matching.Any(t=>t.Lane.Track!=null&&t.Lane.Track!=track);
        if(track!=null&&!conflicting&&profiles.TryGetValue(track,out var known)&&
            (matching.Length<=1||matching.Any(t=>t.Lane.Track==track)))return(known,[]);
        if(matching.Length==0){
            if(track==null)return(null,[]);
            return(null,turns.Where(t=>t.Lane.Track==track&&t.Lane.Confirmed&&t.Lane.Pending)
                .Select(t=>t.Lane.Work!).Distinct().ToArray());
        }
        if(conflicting&&matching.All(t=>t.Lane.Track!=null&&t.Lane.Track!=track))return(null,[]);
        var candidates=matching.Select(t=>(t.Lane,t.Frames,Reading:Known(t.Lane))).ToArray();
        var classified=candidates.Where(t=>t.Reading.HasValue).ToArray();
        var pending=candidates.Where(t=>t.Lane.Pending).Select(t=>t.Lane.Work!).ToList();
        if(track!=null)pending.AddRange(turns.Where(t=>t.Lane.Track==track&&t.Lane.Confirmed&&t.Lane.Pending).Select(t=>t.Lane.Work!));
        if(classified.Length==0)return(null,pending.Distinct().ToArray());
        if(classified.Select(t=>t.Reading!.Value.Presentation).Distinct().Count()>1)return(null,[]);
        bool unanimous=classified.Length==candidates.Length;
        bool dominant=!conflicting&&candidates[0].Reading.HasValue&&
            candidates[0].Frames>=3*candidates.Skip(1).Sum(t=>t.Frames);
        if(unanimous||dominant)
            return(classified.Select(t=>t.Reading!.Value).OrderByDescending(x=>x.Score).First(),[]);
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
        lock(gate){pending=jobs.ToArray();foreach(var lane in lanes.Values)ClearSample(lane);}
        try{await Task.WhenAll(pending);}catch{}
        lock(gate){turns.Clear();lanes.Clear();profiles.Clear();}
        stop.Dispose();
    }
}
