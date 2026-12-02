// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Security.Cryptography;
using System.Text;

namespace Wds.Roots.Api.Lotus;

// Experimental canonical signed records. Not negotiated on any transport.
// The caller supplies the *already authorized* identity and key; the record is not
// an identity enrollment, proof of reachability, or grant. No embedded keys.
public sealed record LotusManifest(string Issuer, string Id, long Revision,
    string Capability, string Scope, int MaxInFlight, long ExpiresUnixMs);
public sealed record PeerMovement(string Peer, string Scope, string Instance,
    long Sequence, string Locator, long ExpiresUnixMs);

public static class LotusRecords
{
    static bool Field(string? value, int max) => value is { Length: > 0 } &&
        value.Length <= max && value.All(c => c >= 0x21 && c <= 0x7e);

    // Fixed field order, ASCII, little-endian Int32 length prefix for strings,
    // Int64/Int32 numeric fields, explicit independent signature domains.
    static void Write(BinaryWriter w, string value)
    {
        byte[] bytes = Encoding.ASCII.GetBytes(value);
        w.Write(bytes.Length);
        w.Write(bytes);
    }
    public static byte[] Encode(LotusManifest m)
    {
        if (!Field(m.Issuer, 256) || !Field(m.Id, 128) || !Field(m.Capability, 128) ||
            !Field(m.Scope, 128) || m.Revision < 1 || m.MaxInFlight is < 1 or > 64 ||
            m.ExpiresUnixMs <= 0) throw new ArgumentException("Invalid Lotus manifest.");
        using var buffer = new MemoryStream();
        using var w = new BinaryWriter(buffer);
        Write(w, "roots.lotus.manifest.experimental.1");
        Write(w, m.Issuer); Write(w, m.Id); w.Write(m.Revision);
        Write(w, m.Capability); Write(w, m.Scope);
        w.Write(m.MaxInFlight); w.Write(m.ExpiresUnixMs);
        return buffer.ToArray();
    }
    public static byte[] Encode(PeerMovement m)
    {
        if (!Field(m.Peer, 256) || !Field(m.Scope, 128) || !Field(m.Instance, 128) ||
            !Field(m.Locator, 512) || m.Sequence < 1 || m.ExpiresUnixMs <= 0)
            throw new ArgumentException("Invalid movement record.");
        using var buffer = new MemoryStream();
        using var w = new BinaryWriter(buffer);
        Write(w, "roots.lotus.movement.experimental.1");
        Write(w, m.Peer); Write(w, m.Scope); Write(w, m.Instance);
        w.Write(m.Sequence); Write(w, m.Locator); w.Write(m.ExpiresUnixMs);
        return buffer.ToArray();
    }
    public static string Digest(LotusManifest m) => Convert.ToHexString(SHA256.HashData(Encode(m))).ToLowerInvariant();
    public static byte[] Sign(byte[] encoded, ECDsa key)
    {
        if (key.KeySize != 256) throw new ArgumentException("P-256 required.");
        return key.SignData(encoded, HashAlgorithmName.SHA256, DSASignatureFormat.IeeeP1363FixedFieldConcatenation);
    }
    public static bool Verify(byte[] encoded, byte[] signature, ECDsa authorizedKey)
    {
        if (authorizedKey.KeySize != 256 || signature.Length != 64) return false;
        try { return authorizedKey.VerifyData(encoded, signature, HashAlgorithmName.SHA256,
            DSASignatureFormat.IeeeP1363FixedFieldConcatenation); }
        catch (CryptographicException) { return false; }
    }
    public static bool VerifyManifest(LotusManifest manifest, byte[] signature, string authorizedIssuer,
        string authorizedScope, ECDsa authorizedKey, long nowUnixMs)
    {
        if (manifest.Issuer != authorizedIssuer || manifest.Scope != authorizedScope ||
            manifest.ExpiresUnixMs <= nowUnixMs) return false;
        try { return Verify(Encode(manifest), signature, authorizedKey); }
        catch (ArgumentException) { return false; }
    }
}

// One authorized peer/scope/instance stream. Monotonic sequence persists for
// this object's lifetime even after expiry; real reconnect requires durable
// sequence/epoch and owner-grant reconciliation before enabling networking.
// A locator remains an unverified hint and is never dialed by this class.
public sealed class PeerMovementCursor(string peer, string scope, string instance)
{
    readonly object gate = new();
    PeerMovement? latest;
    public bool Accept(PeerMovement record, byte[] signature, ECDsa authorizedKey, long nowUnixMs)
    {
        if (record.Peer != peer || record.Scope != scope || record.Instance != instance ||
            record.ExpiresUnixMs <= nowUnixMs || record.ExpiresUnixMs - nowUnixMs > 300_000)
            return false;
        try { if (!LotusRecords.Verify(LotusRecords.Encode(record), signature, authorizedKey)) return false; }
        catch (ArgumentException) { return false; }
        lock (gate)
        {
            if (latest != null && latest.Sequence >= record.Sequence) return false;
            latest = record;
            return true;
        }
    }
    public PeerMovement? Hint(long nowUnixMs)
    {
        lock (gate) return latest is { } m && m.ExpiresUnixMs > nowUnixMs ? m : null;
    }
}
