// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Security.Cryptography;

namespace Wds.Roots.Api.Lotus;

public sealed record ChunkClaim(int Chunk, string Participant, long Epoch, long ExpiresUnixMs);
public sealed record AcceptedChunk(int Chunk, string Participant, long Epoch, string Digest, long AcceptedUnixMs);

// Request-owner, in-memory, independent-chunk qualification primitive.
// No remote execution, side effects, token-state migration or credit issuance.
// The caller must authorize participant/scope and verify operation output.
public sealed class LotusChunkLedger
{
    sealed class Slot
    {
        public long Epoch;
        public ChunkClaim? Claim;
        public AcceptedChunk? Accepted;
    }
    readonly Slot[] slots;
    readonly object gate = new();
    readonly long deadlineUnixMs;
    bool cancelled;
    public LotusChunkLedger(int chunks, long deadlineUnixMs)
    {
        if (chunks is < 1 or > 256 || deadlineUnixMs <= 0) throw new ArgumentException("Invalid request limits.");
        slots = Enumerable.Range(0, chunks).Select(_ => new Slot()).ToArray();
        this.deadlineUnixMs = deadlineUnixMs;
    }
    public ChunkClaim? Claim(int chunk, string participant, long nowUnixMs, long expiresUnixMs)
    {
        if (chunk < 0 || chunk >= slots.Length || string.IsNullOrWhiteSpace(participant) ||
            participant.Length > 256 || expiresUnixMs <= nowUnixMs || expiresUnixMs > deadlineUnixMs)
            return null;
        lock (gate)
        {
            var s = slots[chunk];
            if (cancelled || nowUnixMs >= deadlineUnixMs || s.Accepted != null ||
                (s.Claim is { } previous && previous.ExpiresUnixMs > nowUnixMs)) return null;
            return s.Claim = new(chunk, participant, checked(++s.Epoch), expiresUnixMs);
        }
    }
    public AcceptedChunk? Accept(ChunkClaim claim, ReadOnlySpan<byte> payload, long nowUnixMs)
    {
        if (claim.Chunk < 0 || claim.Chunk >= slots.Length || payload.Length > 65_536) return null;
        string digest = Convert.ToHexString(SHA256.HashData(payload)).ToLowerInvariant();
        lock (gate)
        {
            var s = slots[claim.Chunk];
            if (cancelled || nowUnixMs >= deadlineUnixMs || claim.ExpiresUnixMs <= nowUnixMs ||
                s.Accepted != null || s.Claim != claim) return null;
            s.Claim = null;
            return s.Accepted = new(claim.Chunk, claim.Participant, claim.Epoch, digest, nowUnixMs);
        }
    }
    public bool Abandon(ChunkClaim claim)
    {
        lock(gate)
        {
            if(claim.Chunk<0||claim.Chunk>=slots.Length||slots[claim.Chunk].Claim!=claim||slots[claim.Chunk].Accepted!=null)return false;
            slots[claim.Chunk].Claim=null;return true;
        }
    }
    public void Cancel() { lock (gate) cancelled = true; }
    public AcceptedChunk[] Snapshot()
    {
        lock (gate) return slots.Select(s => s.Accepted).OfType<AcceptedChunk>().ToArray();
    }
}
