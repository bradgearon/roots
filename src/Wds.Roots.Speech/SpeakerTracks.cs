// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Collections.Concurrent;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using Wds.Roots.Api.Surface;

namespace Wds.Roots.Speech;

// Local anonymous application-scoped tracks, never real-world identification.
// Durable matching is explicitly enabled only for authorized fictional voices.
// The model fingerprint partitions the embedding space across model revisions.
internal sealed class SpeakerTracks : IAsyncDisposable
{
    internal sealed record Entry(string Id,float[] Vector);
    private sealed class Track
    {
        public readonly List<byte> Sample=new(160000);
        public long LastAttempt;
        public int ReportedSeconds=-1;
    }
    private readonly List<Entry> entries=[];
    private readonly Dictionary<int,string> slots=[];
    private readonly Dictionary<string,Track> tracks=new(StringComparer.Ordinal);
    private readonly ConcurrentDictionary<string,VoicePreset> ready=new(StringComparer.Ordinal);
    private readonly ConcurrentDictionary<string,Task> pending=new(StringComparer.Ordinal);
    private readonly SurfaceVoiceForgeClient client;
    private readonly CancellationTokenSource stop;
    private readonly string application;
    private readonly string? catalog;
    private readonly FileStream? catalogLock;
    private const int SampleBytes=5*SpeakerRegion.Rate*2;
    private const int MaxEntries=64;

    public SpeakerTracks(string applicationPath,string modelHash,bool remember,string local,
        string token,CancellationToken ct){
        string appHash=Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(
            Path.GetFullPath(applicationPath).ToUpperInvariant()))).ToLowerInvariant();
        application=remember?"fictional-"+appHash:"session-"+Guid.NewGuid().ToString("N");
        client=new SurfaceVoiceForgeClient(token);
        stop=CancellationTokenSource.CreateLinkedTokenSource(ct);
        try{
            if(remember){
                string dir=Path.Combine(local,"PrivateVoiceBindings",appHash,modelHash);
                Directory.CreateDirectory(dir);
                catalog=Path.Combine(dir,"tracks.json");
                catalogLock=new FileStream(Path.Combine(dir,"session.lock"),FileMode.OpenOrCreate,FileAccess.ReadWrite,FileShare.None);
                if(File.Exists(catalog)){
                    if(new FileInfo(catalog).Length>2*1024*1024)throw new InvalidDataException("Speaker catalog too large.");
                    var saved=JsonSerializer.Deserialize<List<Entry>>(File.ReadAllText(catalog))??throw new InvalidDataException();
                    if(saved.Count>MaxEntries||saved.Select(x=>x.Id).Distinct(StringComparer.Ordinal).Count()!=saved.Count||
                        saved.Any(x=>!Guid.TryParseExact(x.Id,"N",out _)||!Valid(x.Vector)))
                        throw new InvalidDataException("Invalid local speaker catalog.");
                    entries.AddRange(saved);
                }
            }
        }catch{catalogLock?.Dispose();client.Dispose();stop.Dispose();throw;}
    }
    internal static bool Valid(float[]? v)=>v!=null&&v.Length is >0 and <=4096&&
        v.All(float.IsFinite)&&Math.Abs(v.Sum(x=>(double)x*x)-1)<.03;
    internal static double Similarity(float[] a,float[] b){
        if(a.Length!=b.Length)return -1;
        double n=0;for(int i=0;i<a.Length;i++)n+=(double)a[i]*b[i];return n;
    }
    // Two thresholds and a runner-up margin. Ambiguity never creates a Star
    // or overwrites an enrolled identity. Defaults require real corpus tuning.
    internal static string? Match(float[] vector,IEnumerable<Entry> candidates,out bool novel){
        var ranked=candidates.Select(x=>(x.Id,Score:Similarity(x.Vector,vector))).OrderByDescending(x=>x.Score).ToArray();
        novel=ranked.Length==0||ranked[0].Score<.45;
        if(novel)return null;
        if(ranked[0].Score>=.72&&(ranked.Length==1||ranked[0].Score-ranked[1].Score>=.08))return ranked[0].Id;
        return null;
    }
    private void Save(){
        if(catalog==null)return;
        string tmp=catalog+".tmp-"+Guid.NewGuid().ToString("N");
        try{
            File.WriteAllText(tmp,JsonSerializer.Serialize(entries));
            File.Move(tmp,catalog,true);
        }finally{if(File.Exists(tmp))File.Delete(tmp);}
    }

    // After a gap, channel assignments and partially accumulated
    // samples are no longer trustworthy. Keep established embeddings
    // and ready synthetic voices, but re-evaluate the anonymous channels.
    public void ResetStream(bool discardSamples=true){
        slots.Clear();
        // A normal quiet boundary preserves samples for a subsequently
        // re-matched track; an overload gap discards partial enrollment.
        if(!discardSamples)return;
        foreach(var track in tracks.Values){
            for(int i=0;i<track.Sample.Count;i++)track.Sample[i]=0;
            track.Sample.Clear();track.ReportedSeconds=-1;
        }
    }
    // Called only on the independent speaker lane. Copy at most five
    // seconds for asynchronous local Forge generation.
    public string? Observe(SpeakerRegion region){
        if(region.Slot<1)return null;
        slots.TryGetValue(region.Slot,out string? id);
        if(Valid(region.Embedding)){
            // Compare against all cached profiles on confirmation, not just the
            // current assumption. A clear returning match can correct a reused
            // diarizer channel even when the old profile still scores moderately.
            string? match=Match(region.Embedding,entries,out bool novel);
            if(id!=null){
                var known=entries.First(x=>x.Id==id);
                if((match!=null&&match!=id)||Similarity(known.Vector,region.Embedding)<.60){
                    slots.Remove(region.Slot);id=null;
                }
            }
            if(id==null){
                // Only exclusive diarized speech reaches embedding matching.
                // If a returning speaker is confirmed on a recycled channel,
                // move the cached binding instead of rejecting the known voice.
                if(match!=null){
                    id=match;
                    foreach(int stale in slots.Where(x=>x.Key!=region.Slot&&x.Value==id).Select(x=>x.Key).ToArray())
                        slots.Remove(stale);
                    Console.WriteLine($"Voice discovery: confirmed returning track {Short(id)} on channel {region.Slot}.");
                }else if(novel&&entries.Count<MaxEntries){
                    id=Guid.NewGuid().ToString("N");
                    entries.Add(new(id,(float[])region.Embedding.Clone()));Save();
                    Console.WriteLine($"Voice discovery: new anonymous track {Short(id)}; collecting a clean voice sample.");
                }
                if(id!=null)slots[region.Slot]=id;
            }
        }
        if(id==null)return null;
        if(!tracks.TryGetValue(id,out var track))tracks.Add(id,track=new Track());
        if(ready.ContainsKey(id)){
            for(int i=0;i<track.Sample.Count;i++)track.Sample[i]=0;
            track.Sample.Clear();
            return id;
        }
        int remaining=SampleBytes-track.Sample.Count;
        if(remaining>0)track.Sample.AddRange(region.Pcm.AsSpan(0,Math.Min(remaining,region.Pcm.Length)).ToArray());
        int seconds=track.Sample.Count/(SpeakerRegion.Rate*2);
        if(seconds!=track.ReportedSeconds){
            track.ReportedSeconds=seconds;
            Console.WriteLine($"Voice discovery {Short(id)}: collected {track.Sample.Count/(SpeakerRegion.Rate*2.0):0.00}/5.00s clean speech.");
        }
        // Durable bindings may already exist; resolve them without a new
        // preview. For a newly enrolled track wait for a usable source sample.
        bool enough=track.Sample.Count>=SampleBytes;
        bool lookup=catalog!=null&&track.LastAttempt==0;
        long now=Environment.TickCount64;
        if(!pending.ContainsKey(id)&&(enough||lookup)&&(track.LastAttempt==0||now-track.LastAttempt>=15000)){
            byte[]? pcm=enough?track.Sample.ToArray():null;
            track.LastAttempt=now;
            var work=ResolveAsync(id,pcm,stop.Token);
            pending[id]=work;
            // Do not create unbounded continuations on the capture callback.
            _=work.ContinueWith(_=>pending.TryRemove(id,out var ignored),CancellationToken.None,
                TaskContinuationOptions.ExecuteSynchronously,TaskScheduler.Default);
        }
        return id;
    }
    private static string Short(string id)=>id[..Math.Min(id.Length,8)];
    private async Task ResolveAsync(string id,byte[]? pcm,CancellationToken ct){
        try{
            using var limit=CancellationTokenSource.CreateLinkedTokenSource(ct);
            limit.CancelAfter(TimeSpan.FromMinutes(11));var token=limit.Token;
            Console.WriteLine($"Voice Forge {Short(id)}: sending {(pcm==null?"binding lookup":$"new voice observation ({pcm.Length/(SpeakerRegion.Rate*2.0):0.00}s PCM)")}.");
            var status=await client.ObserveAsync(application,id,pcm,token);
            string? reported=null;
            while(status?.State is "queued" or "working"){
                if(reported!=status.State){
                    reported=status.State;
                    Console.WriteLine($"Voice Forge {Short(id)}: {reported}.");
                }
                await Task.Delay(1000,token);
                status=await client.GetAsync(status.BindingKey,token);
            }
            if(status?.Ready==true&&status.Voice is { } v&&v.VoiceOnly&&
                v.StarId.StartsWith("forged-",StringComparison.Ordinal)&&v.VoiceId==v.StarId&&
                Path.IsPathFullyQualified(v.VoiceCloneAudioFile)&&File.Exists(v.VoiceCloneAudioFile)&&
                !string.IsNullOrWhiteSpace(v.VoiceCloneRefText))
            {
                ready[id]=new(v.StarId,v.VoiceId,v.VoiceCloneAudioFile,v.VoiceCloneRefText);
                Console.WriteLine($"Voice Forge {Short(id)}: synthetic Star ready; eligible for future phrases.");
            }else{
                string state=status?.State switch{
                    "failed"=>"generation failed","unbound"=>"no existing binding","ready"=>"invalid or missing reference audio",
                    "busy"=>"queue busy","unavailable"=>"service unavailable (restart Roots and Six Stars with launch.cmd --voice-forge)",
                    _=>"no usable result"
                };
                Console.Error.WriteLine($"Voice Forge {Short(id)}: {state}; retaining fallback preset.");
            }
        }catch(OperationCanceledException) when(ct.IsCancellationRequested){}
        catch(Exception ex){
            Console.Error.WriteLine($"Voice Forge {Short(id)}: {ex.GetType().Name}; retaining fallback preset.");
        }
        finally{if(pcm!=null)Array.Clear(pcm);}
    }
    public VoicePreset? GetReady(string? id)=>id!=null&&ready.TryGetValue(id,out var v)?v:null;
    public async ValueTask DisposeAsync(){
        stop.Cancel();
        try{await Task.WhenAll(pending.Values);}catch{}
        foreach(var t in tracks.Values){for(int i=0;i<t.Sample.Count;i++)t.Sample[i]=0;t.Sample.Clear();}
        foreach(var e in entries)Array.Clear(e.Vector);
        client.Dispose();catalogLock?.Dispose();stop.Dispose();
    }
}
