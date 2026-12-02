// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Security.Cryptography;
using Wds.Roots.Api.Binary;
using Wds.Roots.Tree;

namespace Wds.Roots.Host;
internal sealed record PublicFootprintView(string Owner,long IssuedUnixMs,long ExpiresUnixMs,string[] Links,bool Relayed=false,bool RelayAllowed=false);
internal sealed partial class DesktopPublicAxonService
{
    readonly Dictionary<string,PublicMeshFootprint> binaryFootprints=new(StringComparer.Ordinal);
    readonly Dictionary<string,PublicMeshFootprint> relayedFootprints=new(StringComparer.Ordinal);
    string RelayMarker=>Path.Combine(_directory,"public-directory-relay.enabled");
    public bool DirectoryRelayEnabled=>File.Exists(RelayMarker);
    public void SetDirectoryRelay(bool enabled)
    {
        lock(_gate){if(enabled)Atomic(RelayMarker,"1");else File.Delete(RelayMarker);}
        Wake();
    }
    void PruneFootprints(long now)
    {
        foreach(string id in binaryFootprints.Where(x=>x.Value.ExpiresUnixMs<=now).Select(x=>x.Key).ToArray())binaryFootprints.Remove(id);
        foreach(string id in relayedFootprints.Where(x=>x.Value.ExpiresUnixMs<=now).Select(x=>x.Key).ToArray())relayedFootprints.Remove(id);
    }
    string BinaryFootprintDirectory=>Path.Combine(_directory,"public-footprints-rbin");
    const int MaxBinaryFootprints=1024;
    string FootprintFile(string peer)=>Path.Combine(BinaryFootprintDirectory,peer+".rbin");
    void LoadBinaryFootprints()
    {
        if(!Directory.Exists(BinaryFootprintDirectory))return;
        long now=DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
        // Only the separate existing public binding registry is eligible.
        foreach(var peer in _peers.Values.Where(p=>!p.Blocked).Take(MaxBinaryFootprints))
        {
            try{
                string path=FootprintFile(peer.Id);
                if(!File.Exists(path)||new FileInfo(path).Length>PublicMeshFootprint.MaxBytes)continue;
                binaryFootprints[peer.Id]=PublicMeshFootprint.Verify(File.ReadAllBytes(path),peer.Id,now);
            }catch(Exception e) when(e is IOException or InvalidDataException or ArgumentException or CryptographicException or UnauthorizedAccessException){}
        }
    }
    async Task ExchangeBinaryFootprintsAsync(DesktopRepChannel channel,ECDsa key,CancellationToken ct,bool directory)
    {
        string peer=channel.PeerId;
        string[] links;
        lock(_gate)links=_peers.Values.Where(p=>!p.Blocked)
            .OrderByDescending(p=>p.LastSeen).ThenBy(p=>p.Id,StringComparer.Ordinal)
            .Select(p=>p.Id).Take(PublicMeshFootprint.MaxLinks).ToArray();
        var card=await DesktopPublicFootprintExchange.ExchangeAsync(channel,key,links,true,()=>Require(peer,ct),ct,DirectoryRelayEnabled);
        lock(_gate)
        {
            Require(peer,ct);
            PruneFootprints(DateTimeOffset.UtcNow.ToUnixTimeMilliseconds());
            if((!binaryFootprints.TryGetValue(peer,out var prior)||prior.IssuedUnixMs<card.IssuedUnixMs)&&
                (binaryFootprints.Count<MaxBinaryFootprints||binaryFootprints.ContainsKey(peer))){
                // Persist the direct owner sample; relayed cards are TTL caches.
                try{
                    Directory.CreateDirectory(BinaryFootprintDirectory);
                    if(!OperatingSystem.IsWindows())File.SetUnixFileMode(BinaryFootprintDirectory,UnixFileMode.UserRead|UnixFileMode.UserWrite|UnixFileMode.UserExecute);
                    Atomic(FootprintFile(peer),card.Bytes.ToArray());
                    binaryFootprints[peer]=card;
                }catch(Exception e) when(e is IOException or UnauthorizedAccessException)
                {Console.Error.WriteLine("Public footprint cache unavailable: "+e.GetType().Name);}
            }
        }
        if(!directory)return;
        PublicMeshFootprint[] offered;
        lock(_gate)offered=DirectoryRelayEnabled?
            binaryFootprints.Values.Concat(relayedFootprints.Values).OrderByDescending(c=>c.IssuedUnixMs).DistinctBy(c=>c.Owner)
            .Where(c=>c.Owner!=peer&&c.Owner!=_id&&c.RelayAllowed&&!Blocked(c.Owner)).Take(PublicDirectoryBatch.Limit).ToArray():[];
        var received=await DesktopPublicFootprintExchange.ExchangeDirectoryAsync(channel,offered,true,()=>Require(peer,ct),ct);
        lock(_gate)
        {
            Require(peer,ct);PruneFootprints(DateTimeOffset.UtcNow.ToUnixTimeMilliseconds());
            foreach(var relayed in received){
                if(relayed.Owner==_id||relayed.Owner==peer||Blocked(relayed.Owner))continue;
                if(binaryFootprints.TryGetValue(relayed.Owner,out var direct)&&direct.IssuedUnixMs>=relayed.IssuedUnixMs)continue;
                if(relayedFootprints.TryGetValue(relayed.Owner,out var old)&&old.IssuedUnixMs>=relayed.IssuedUnixMs)continue;
                if(relayedFootprints.Count>=MaxBinaryFootprints&&!relayedFootprints.ContainsKey(relayed.Owner))continue;
                relayedFootprints[relayed.Owner]=relayed;
            }
        }
    }
    public PublicFootprintView[] BinaryFootprints()
    {
        long now=DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
        lock(_gate)
        {
            PruneFootprints(now);
            var views=new List<PublicFootprintView>();
            foreach(var card in binaryFootprints.Values.Concat(relayedFootprints.Values).OrderByDescending(c=>c.IssuedUnixMs).DistinctBy(c=>c.Owner))
            {
                if(Blocked(card.Owner))continue;
                var links=new List<string>();
                for(int i=0;i<card.Count;i++){
                    string id=Convert.ToHexString(card.Link(i)).ToLowerInvariant();
                    if(id!=_id&&!Blocked(id))links.Add(id);
                }
                views.Add(new(card.Owner,card.IssuedUnixMs,card.ExpiresUnixMs,links.ToArray(),
                    !binaryFootprints.TryGetValue(card.Owner,out var direct)||!ReferenceEquals(card,direct),card.RelayAllowed));
            }
            return views.ToArray();
        }
    }
}
