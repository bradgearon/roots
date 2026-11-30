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
    private sealed class Track
    {
        public readonly List<byte> Sample=new(160000);
        public long LastAttempt;
        public int ReportedSeconds=-1;
    }
    private readonly List<SpeakerProfile> entries=[];
    private readonly Dictionary<int,string> slots=[];
    private readonly Dictionary<int,int> novelChecks=[];
    private readonly HashSet<int> uncertainSlots=[];
    private long lastCatalogSave;
    private bool catalogDirty;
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
                    if(new FileInfo(catalog).Length>32*1024*1024)throw new InvalidDataException("Speaker catalog too large.");
                    var saved=JsonSerializer.Deserialize<List<SpeakerProfile>>(File.ReadAllText(catalog))??throw new InvalidDataException();
                    if(saved.Count>MaxEntries||saved.Select(x=>x.Id).Distinct(StringComparer.Ordinal).Count()!=saved.Count||
                        saved.Any(x=>!Guid.TryParseExact(x.Id,"N",out _)||!SpeakerProfileIndex.Valid(x.Vector)||
                            x.Examples==null||x.Examples.Count>SpeakerProfileIndex.MaxExamples||
                            x.Examples.Any(v=>!SpeakerProfileIndex.Valid(v)||v.Length!=x.Vector.Length)))
                        throw new InvalidDataException("Invalid local speaker catalog.");
                    entries.AddRange(saved);
                }
            }
        }catch{catalogLock?.Dispose();client.Dispose();stop.Dispose();throw;}
    }
    private void Save(){
        if(catalog==null)return;
        string tmp=catalog+".tmp-"+Guid.NewGuid().ToString("N");
        try{
            File.WriteAllText(tmp,JsonSerializer.Serialize(entries));
            File.Move(tmp,catalog,true);catalogDirty=false;lastCatalogSave=Environment.TickCount64;
        }finally{if(File.Exists(tmp))File.Delete(tmp);}
    }

    // After a gap, channel assignments and partially accumulated
    // samples are no longer trustworthy. Keep established embeddings
    // and ready synthetic voices, but re-evaluate the anonymous channels.
    public void ResetStream(bool discardSamples=true){
        slots.Clear();novelChecks.Clear();uncertainSlots.Clear();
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
    public string? Observe(SpeakerRegion region,DateTimeOffset seenAt){
        if(region.Slot<1)return null;
        slots.TryGetValue(region.Slot,out string? id);
        if(SpeakerProfileIndex.Valid(region.Embedding)){
            string? previous=id;
            var decision=SpeakerProfileIndex.Decide(region.Embedding,entries,id,novelChecks.GetValueOrDefault(region.Slot));
            novelChecks[region.Slot]=decision.NovelChecks;
            id=decision.Id;
            if(decision.Create&&entries.Count<MaxEntries){
                id=Guid.NewGuid().ToString("N");
                var profile=new SpeakerProfile(id,(float[])region.Embedding.Clone());
                SpeakerProfileIndex.Observe(profile,seenAt);
                entries.Add(profile);catalogDirty=true;Save();
                Console.WriteLine($"Voice discovery: new anonymous track {Short(id)}; collecting a clean voice sample.");
            }else if(decision.Create){
                id=previous;
                decision=decision with{Create=false,Collect=false,Reason="profile capacity reached; retaining cached voice"};
            }
            if(id!=null){
                // Exclusive speech only. Move the cached binding when the
                // diarizer reuses a channel; do not create a second Star.
                foreach(int stale in slots.Where(x=>x.Key!=region.Slot&&x.Value==id).Select(x=>x.Key).ToArray()){
                    slots.Remove(stale);novelChecks.Remove(stale);uncertainSlots.Remove(stale);
                }
                slots[region.Slot]=id;
                if(decision.Collect)uncertainSlots.Remove(region.Slot);
                else uncertainSlots.Add(region.Slot);
                if(decision.Learn){
                    SpeakerProfileIndex.Learn(entries.First(x=>x.Id==id),region.Embedding);catalogDirty=true;
                }
                if(id!=previous&&!decision.Create)
                    Console.WriteLine($"Voice discovery: {decision.Reason}; track {Short(id)} on channel {region.Slot}.");
                else if(previous!=null&&!decision.Collect)
                    Console.WriteLine($"Voice discovery: {decision.Reason}; track {Short(id)} on channel {region.Slot}.");
            }else slots.Remove(region.Slot);
        }
        if(id==null)return null;
        var observed=entries.First(x=>x.Id==id);
        SpeakerProfileIndex.Observe(observed,seenAt);
        if(ready.TryGetValue(id,out var registered))observed.ForgeVoiceId=registered.VoiceId;
        catalogDirty=true;
        if(catalog!=null&&Environment.TickCount64-lastCatalogSave>=10000)Save();
        if(!tracks.TryGetValue(id,out var track))tracks.Add(id,track=new Track());
        if(ready.ContainsKey(id)){
            for(int i=0;i<track.Sample.Count;i++)track.Sample[i]=0;
            track.Sample.Clear();
            return id;
        }
        int remaining=SampleBytes-track.Sample.Count;
        // A playback assumption can keep an existing voice but must not
        // contaminate enrollment samples when the last check was uncertain.
        if(remaining>0&&!uncertainSlots.Contains(region.Slot))track.Sample.AddRange(region.Pcm.AsSpan(0,Math.Min(remaining,region.Pcm.Length)).ToArray());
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
                Console.WriteLine($"Voice Forge {Short(id)}: synthetic Star ready; voice ID {v.VoiceId}; registered/located UTC {DateTimeOffset.UtcNow:O}; eligible for future phrases.");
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
    // Discovery lane only: a retained but disputed identity is not classification evidence.
    public bool IsConfirmed(int slot,string? id)=>id!=null&&slots.GetValueOrDefault(slot)==id&&!uncertainSlots.Contains(slot);
    public VoicePreset? GetReady(string? id)=>id!=null&&ready.TryGetValue(id,out var v)?v:null;
    public async ValueTask DisposeAsync(){
        stop.Cancel();
        try{await Task.WhenAll(pending.Values);}catch{}
        foreach(var t in tracks.Values){for(int i=0;i<t.Sample.Count;i++)t.Sample[i]=0;t.Sample.Clear();}
        foreach(var entry in entries){
            if(ready.TryGetValue(entry.Id,out var registered)&&entry.ForgeVoiceId!=registered.VoiceId){
                entry.ForgeVoiceId=registered.VoiceId;catalogDirty=true;
            }
        }
        try{if(catalogDirty)Save();}catch(Exception ex){Console.Error.WriteLine("Voice discovery: profile catalog save failed ("+ex.GetType().Name+").");}
        foreach(var e in entries){Array.Clear(e.Vector);foreach(var example in e.Examples)Array.Clear(example);}
        client.Dispose();catalogLock?.Dispose();stop.Dispose();
    }
}
