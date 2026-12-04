// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Wds.Roots.Api.Lotus;

namespace Wds.Roots.Host;

// Existing owner-controlled pairing credentials authorize their own bound
// identity, not every public Encounter. A proof is bound to the authenticated
// TLS transcript; neither a bearer token nor a reusable proof crosses REP.
// Persist only a local credential-bound receipt, never the key itself.
internal sealed class CognitivePairingAuthority(string directory,Func<string[]> credentials)
{
    static bool Digest(string? x)=>PoeticCache.IsDigest(x)&&x!=PoeticCache.EmptyDigest;
    static bool Key(string? x)=>x is {Length:129}&&x[64]==':'&&Digest(x[..64])&&Digest(x[65..]);
    static string Mac(string credential,string message)=>Convert.ToHexString(
        HMACSHA256.HashData(Convert.FromHexString(credential[..64]),Encoding.UTF8.GetBytes(credential[65..]+"\n"+message))).ToLowerInvariant();
    internal static string Proof(string credential,string leader,string actor,string binding,string op)=>
        Mac(credential,"roots.axon.paired-cognitive.v1\n"+leader+"\n"+actor+"\n"+binding+"\n"+op);
    static string Receipt(string credential,string leader,string actor)=>
        Mac(credential,"roots.axon.paired-cognitive.receipt.v1\n"+leader+"\n"+actor);
    static bool Equal(string? a,string? b)=>Digest(a)&&Digest(b)&&
        CryptographicOperations.FixedTimeEquals(Convert.FromHexString(a!),Convert.FromHexString(b!));
    string FileFor(string actor)=>Path.Combine(directory,actor+".json");
    sealed record Grant(string Leader,string Tag,bool Revoked=false);
    Grant? Read(string actor)
    {
        if(!Digest(actor))return null;
        try{
            string path=FileFor(actor);
            if(!File.Exists(path)||new FileInfo(path).Length>1024)return null;
            return JsonSerializer.Deserialize<Grant>(File.ReadAllText(path),new JsonSerializerOptions(JsonSerializerDefaults.Web));
        }catch(Exception e) when(e is IOException or UnauthorizedAccessException or JsonException){return null;}
    }
    string[] Keys()=>credentials().Where(Key).Distinct(StringComparer.Ordinal).Take(2).ToArray();
    internal bool Enroll(string leader,string actor,string binding,string op,JsonNode? proof)
    {
        if(!Digest(leader)||!Digest(actor)||!Digest(binding)||proof is not JsonArray proofs||proofs.Count is <1 or >2)
            return false;
        var prior=Read(actor);
        if(prior?.Revoked==true)return false;
        foreach(string credential in Keys()){
            string expected=Proof(credential,leader,actor,binding,op);
            if(!proofs.Any(p=>p is JsonValue v&&v.TryGetValue<string>(out var text)&&Equal(text,expected)))continue;
            string tag=Receipt(credential,leader,actor);
            if(prior?.Leader==leader&&Equal(prior.Tag,tag))return true;
            PoeticProvider.EnsurePrivate(directory);
            if(!File.Exists(FileFor(actor))&&Directory.EnumerateFiles(directory,"*.json").Take(257).Count()>=256)return false;
            PoeticProvider.Atomic(FileFor(actor),new Grant(leader,tag));
            return true;
        }
        return false;
    }
    internal bool Allows(string leader,string actor)
    {
        var grant=Read(actor);
        return grant is {Revoked:false}&&grant.Leader==leader&&Keys().Any(k=>Equal(grant.Tag,Receipt(k,leader,actor)));
    }
    internal void Revoke(string actor)
    {
        if(!Digest(actor))return;
        var prior=Read(actor);
        PoeticProvider.EnsurePrivate(directory);
        PoeticProvider.Atomic(FileFor(actor),(prior??new Grant("","")) with{Revoked=true});
    }
    internal void AllowReenrollment(string actor)
    {
        var prior=Read(actor);
        if(prior?.Revoked==true)File.Delete(FileFor(actor));
    }
}
