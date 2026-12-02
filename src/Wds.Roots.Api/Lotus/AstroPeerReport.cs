// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Security.Cryptography;
using System.Text.Json;

namespace Wds.Roots.Api.Lotus;

// Private mutually bound Mesh status, NOT a compute grant or live reservation.
// Signed bytes are transmitted exactly (no reserialization for verification).
public sealed record AstroPeerStatus(int Version,string Sender,string Recipient,string Nonce,
    long IssuedUnixMs,long ExpiresUnixMs,string Capability,string Model,string? ModelSha256,
    int? BackendSlots,AstroPerformance Performance,bool ComputeEnabled);
public sealed record SignedAstroPeerStatus(string Payload,string Signature);
public static class AstroPeerReports
{
    static readonly byte[] Domain="roots.astro.private-status.experimental.1\n"u8.ToArray();
    static bool Hash(string? value)=>value is {Length:64} && value.All(Uri.IsHexDigit);
    static byte[] DomainPayload(byte[] payload)
    {
        var bytes=new byte[Domain.Length+payload.Length];
        Domain.CopyTo(bytes,0);payload.CopyTo(bytes,Domain.Length);return bytes;
    }
    public static SignedAstroPeerStatus Sign(AstroPeerStatus status,ECDsa key)
    {
        if (!Valid(status,status.Sender,status.Recipient,status.Nonce,status.IssuedUnixMs)) throw new ArgumentException("Invalid Astro status.");
        byte[] payload=JsonSerializer.SerializeToUtf8Bytes(status);
        if(payload.Length>4096)throw new ArgumentException("Astro status too large.");
        return new(Convert.ToBase64String(payload),Convert.ToBase64String(LotusRecords.Sign(DomainPayload(payload),key)));
    }
    public static AstroPeerStatus? Verify(SignedAstroPeerStatus signed,string sender,string recipient,string nonce,ECDsa key,long now)
    {
        if(signed.Payload is not {Length:>0 and <=5464} || signed.Signature is not {Length:88})return null;
        try
        {
            byte[] payload=Convert.FromBase64String(signed.Payload);
            if(payload.Length>4096||!LotusRecords.Verify(DomainPayload(payload),Convert.FromBase64String(signed.Signature),key))return null;
            var status=JsonSerializer.Deserialize<AstroPeerStatus>(payload);
            return status!=null&&Valid(status,sender,recipient,nonce,now)?status:null;
        }
        catch(Exception e) when(e is JsonException or FormatException or ArgumentException or CryptographicException){return null;}
    }
    internal static bool Valid(AstroPeerStatus s,string sender,string recipient,string nonce,long now)=>
        s.Version==1 && Hash(sender)&&Hash(recipient)&&Hash(nonce) && s.Sender==sender &&
        s.Recipient==recipient&&s.Nonce==nonce && s.IssuedUnixMs>=0 &&
        s.IssuedUnixMs<=now+5000 && s.IssuedUnixMs>=now-30_000 && s.ExpiresUnixMs>now &&
        s.ExpiresUnixMs>s.IssuedUnixMs && s.ExpiresUnixMs-s.IssuedUnixMs<=30_000 &&
        s.Capability==LocalTranslationLotus.Capability && s.Model is {Length:>0 and <=128} &&
        s.Model.All(c=>c>=0x21&&c<=0x7e) && (s.ModelSha256==null||Hash(s.ModelSha256)) &&
        (s.BackendSlots==null||s.BackendSlots is >=1 and <=256) && s.Performance is {Valid:true,Samples:<=256} &&
        s.Performance.ObservedUnixMs<=s.IssuedUnixMs+5000 && !s.ComputeEnabled;
}
