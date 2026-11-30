// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using Wds.Roots.Api.Surface;

namespace Wds.Roots.Speech;

// Anonymous readings scoped to a diarizer generation, channel and source interval.
// Only evidence already matched to a confirmed track may fill its reusable cache.
internal sealed class SpeakerNeuralReadings : IAsyncDisposable
{
    private sealed class Turn(long channel,long first,long end,string? track){
        public readonly long Channel=channel,First=first;
        public long End=end;
        public string? Track=track;
        public byte[]? Sample;
        public int Used;
        public bool Pending;
        public long RetryAfter;
        public VoiceReading? Reading;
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
    public SpeakerNeuralReadings(Func<byte[],CancellationToken,Task<VoiceReading>> request,CancellationToken ct){
        this.request=request;stop=CancellationTokenSource.CreateLinkedTokenSource(ct);
    }
    private static void ClearSample(Turn? t){
        if(t?.Sample!=null){Array.Clear(t.Sample);t.Sample=null;t.Used=0;}
    }
    public void Observe(long first,long end,long channel,string? confirmedTrack,byte[] pcm,bool voiceReady){
        lock(gate){
            if(stop.IsCancellationRequested||end<=first)return;
            if(channel==0){ClearSample(current);current=null;return;}
            if(current==null||current.Channel!=channel||first<current.End||
                first-current.End>Rate/10||(current.Track!=null&&current.Track!=confirmedTrack)){
                ClearSample(current);
                current=new Turn(channel,first,end,confirmedTrack);turns.Add(current);
            }else{current.End=end;current.Track??=confirmedTrack;}
            var turn=current;
            turns.RemoveAll(x=>x.End<end-60*Rate);
            while(turns.Count>128)turns.RemoveAt(0);
            jobs.RemoveAll(t=>t.IsCompleted);
            if(voiceReady||(confirmedTrack!=null&&profiles.ContainsKey(confirmedTrack))||
                turn.Reading!=null||turn.Pending||Environment.TickCount64<Math.Max(turn.RetryAfter,unavailableUntil)){
                ClearSample(turn);return;
            }
            if(turn.Sample==null){turn.Sample=new byte[SurfaceVoiceReadingWire.MaxBytes];turn.Used=0;}
            int count=Math.Min(pcm.Length,turn.Sample.Length-turn.Used)&~1;
            if(count>0){Buffer.BlockCopy(pcm,0,turn.Sample,turn.Used,count);turn.Used+=count;}
            if(turn.Used<SurfaceVoiceReadingWire.MinBytes||jobs.Count>=4)return;
            var sample=turn.Sample.AsSpan(0,turn.Used).ToArray();
            // A sample begun before a confirmed match is provisional only.
            string? cacheTrack=turn.Used==count?confirmedTrack:null;
            ClearSample(turn);turn.Pending=true;
            jobs.Add(Task.Run(()=>ResolveAsync(turn,cacheTrack,sample)));
        }
    }
    private async Task ResolveAsync(Turn turn,string? cacheTrack,byte[] pcm){
        try{
            using var timeout=CancellationTokenSource.CreateLinkedTokenSource(stop.Token);
            timeout.CancelAfter(TimeSpan.FromSeconds(12));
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
                if(cacheTrack!=null&&turn.Track==cacheTrack){
                    if(profiles.Count<64||profiles.ContainsKey(cacheTrack))profiles[cacheTrack]=reading;
                }
                Console.WriteLine($"Voice neural reading: {reading.Presentation}-class, score {reading.Score:0.00}; provisional preset updated.");
            }
        }catch(OperationCanceledException) when(stop.IsCancellationRequested){}
        catch(Exception ex){
            lock(gate)unavailableUntil=Environment.TickCount64+3000;
            Console.Error.WriteLine("Voice neural reading: "+ex.GetType().Name+"; continuing without classification.");
        }finally{Array.Clear(pcm);lock(gate)turn.Pending=false;}
    }
    public VoiceReading? Get(string? track,long first,long end){
        if(end<=first)return null;
        lock(gate){
            long minimum=Math.Min(Rate*12/100,Math.Max(1,(end-first)/4));
            var matching=turns.Where(x=>Math.Min(end,x.End)-Math.Max(first,x.First)>=minimum).ToArray();
            if(matching.Length==0)return track!=null&&profiles.TryGetValue(track,out var old)?old:null;
            if(matching.Length>1&&(track==null||matching.Any(x=>x.Track!=track)))return null;
            if(track!=null&&matching.All(x=>x.Track==track)&&profiles.TryGetValue(track,out var known))return known;
            if(matching.Length==1&&(matching[0].Track==null||track==null||matching[0].Track==track))return matching[0].Reading;
            return null;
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
