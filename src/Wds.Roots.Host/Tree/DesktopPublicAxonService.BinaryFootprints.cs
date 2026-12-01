// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Security.Cryptography;
using Wds.Roots.Api.Binary;
using Wds.Roots.Tree;

namespace Wds.Roots.Host;
internal sealed record PublicFootprintView(string Owner,long IssuedUnixMs,long ExpiresUnixMs,string[] Links);
internal sealed partial class DesktopPublicAxonService
{
    readonly Dictionary<string,PublicMeshFootprint> binaryFootprints=new(StringComparer.Ordinal);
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
    async Task ExchangeBinaryFootprintsAsync(DesktopRepChannel channel,ECDsa key,CancellationToken ct)
    {
        string peer=channel.PeerId;
        string[] links;
        lock(_gate)links=_peers.Values.Where(p=>!p.Blocked)
            .OrderByDescending(p=>p.LastSeen).ThenBy(p=>p.Id,StringComparer.Ordinal)
            .Select(p=>p.Id).Take(PublicMeshFootprint.MaxLinks).ToArray();
        var card=await DesktopPublicFootprintExchange.ExchangeAsync(channel,key,links,true,()=>Require(peer,ct),ct);
        lock(_gate)
        {
            Require(peer,ct);
            if(binaryFootprints.TryGetValue(peer,out var prior)&&prior.IssuedUnixMs>=card.IssuedUnixMs)return;
            if(binaryFootprints.Count>=MaxBinaryFootprints&&!binaryFootprints.ContainsKey(peer))return;
            // Store exact verified bytes, never reconstruct signed material.
            try{
                Directory.CreateDirectory(BinaryFootprintDirectory);
                if(!OperatingSystem.IsWindows())File.SetUnixFileMode(BinaryFootprintDirectory,UnixFileMode.UserRead|UnixFileMode.UserWrite|UnixFileMode.UserExecute);
                Atomic(FootprintFile(peer),card.Bytes.ToArray());
                binaryFootprints[peer]=card;
            }catch(Exception e) when(e is IOException or UnauthorizedAccessException)
            {Console.Error.WriteLine("Public footprint cache unavailable: "+e.GetType().Name);}
        }
    }
    public PublicFootprintView[] BinaryFootprints()
    {
        long now=DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
        lock(_gate)
        {
            foreach(string id in binaryFootprints.Where(x=>x.Value.ExpiresUnixMs<=now).Select(x=>x.Key).ToArray())
                binaryFootprints.Remove(id);
            var views=new List<PublicFootprintView>();
            foreach(var card in binaryFootprints.Values.OrderByDescending(c=>c.IssuedUnixMs))
            {
                if(Blocked(card.Owner))continue;
                var links=new List<string>();
                for(int i=0;i<card.Count;i++){
                    string id=Convert.ToHexString(card.Link(i)).ToLowerInvariant();
                    if(id!=_id&&!Blocked(id))links.Add(id);
                }
                views.Add(new(card.Owner,card.IssuedUnixMs,card.ExpiresUnixMs,links.ToArray()));
            }
            return views.ToArray();
        }
    }
}
