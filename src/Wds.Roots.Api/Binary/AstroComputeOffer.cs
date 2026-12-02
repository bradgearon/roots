// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Buffers.Binary;
using System.Security.Cryptography;

namespace Wds.Roots.Api.Binary;

// Separate from status-sharing. This is a conditional offer from an already
// authorized provider, not a reservation or an authorization at the caller.
public sealed record AstroComputeOffer(string Owner,string Recipient,ReadOnlyMemory<byte> Profile,
    long IssuedUnixMs,long ExpiresUnixMs,double PrefillTokensPerSecond,double DecodeTokensPerSecond,int Available)
{
    public const ushort Type=0x0202;
    public const int CoreSize=168,MaxBytes=20+CoreSize+64+1024;
    static bool Valid(AstroComputeOffer o)=>o.Profile.Length==32&&o.Profile.Span.IndexOfAnyExcept((byte)0)>=0&&
        o.IssuedUnixMs>=0&&o.ExpiresUnixMs>o.IssuedUnixMs&&o.ExpiresUnixMs-o.IssuedUnixMs<=30_000&&
        double.IsFinite(o.PrefillTokensPerSecond)&&o.PrefillTokensPerSecond is >=0 and <=1_000_000&&
        double.IsFinite(o.DecodeTokensPerSecond)&&o.DecodeTokensPerSecond is >=0 and <=1_000_000&&o.Available is >=0 and <=2;
    public static byte[] Sign(AstroComputeOffer o,string challenge,ECDsa key)
    {
        if(!Valid(o)||o.Owner.Length!=64||o.Recipient.Length!=64||challenge.Length!=64)throw new ArgumentException("Invalid compute offer.");
        var frame=RootsBinaryFrame.Allocate(Type,CoreSize,RootsBinaryFrame.SignedP256);var b=frame.AsSpan(20,CoreSize);
        Convert.FromHexString(o.Owner).CopyTo(b);Convert.FromHexString(o.Recipient).CopyTo(b[32..]);
        Convert.FromHexString(challenge).CopyTo(b[64..]);o.Profile.Span.CopyTo(b[96..]);
        BinaryPrimitives.WriteInt64LittleEndian(b[128..],o.IssuedUnixMs);BinaryPrimitives.WriteInt64LittleEndian(b[136..],o.ExpiresUnixMs);
        BinaryPrimitives.WriteDoubleLittleEndian(b[144..],o.PrefillTokensPerSecond);
        BinaryPrimitives.WriteDoubleLittleEndian(b[152..],o.DecodeTokensPerSecond);
        BinaryPrimitives.WriteUInt32LittleEndian(b[160..],(uint)o.Available);
        RootsBinaryFrame.Sign(frame,Type,key);return frame;
    }
    public static AstroComputeOffer Verify(ReadOnlyMemory<byte> frame,string owner,string recipient,string challenge,ECDsa key,long now)
    {
        if(frame.Length>MaxBytes||owner.Length!=64||recipient.Length!=64||challenge.Length!=64||
            !RootsBinaryFrame.Verify(frame.Span,Type,key))throw new InvalidDataException("Compute offer signature.");
        var b=RootsBinaryFrame.Read(frame.Span,Type,RootsBinaryFrame.SignedP256).Core;
        if(b.Length!=CoreSize||!b[..32].SequenceEqual(Convert.FromHexString(owner))||
            !b.Slice(32,32).SequenceEqual(Convert.FromHexString(recipient))||!b.Slice(64,32).SequenceEqual(Convert.FromHexString(challenge))||
            BinaryPrimitives.ReadUInt32LittleEndian(b[164..])!=0||BinaryPrimitives.ReadUInt32LittleEndian(b[160..])>2)throw new InvalidDataException("Compute offer scope.");
        var offer=new AstroComputeOffer(owner,recipient,frame.Slice(20+96,32),BinaryPrimitives.ReadInt64LittleEndian(b[128..]),
            BinaryPrimitives.ReadInt64LittleEndian(b[136..]),BinaryPrimitives.ReadDoubleLittleEndian(b[144..]),
            BinaryPrimitives.ReadDoubleLittleEndian(b[152..]),(int)BinaryPrimitives.ReadUInt32LittleEndian(b[160..]));
        if(!Valid(offer)||offer.ExpiresUnixMs<=now||offer.IssuedUnixMs>now+5000)throw new InvalidDataException("Expired or invalid compute offer.");
        return offer;
    }
    // Estimate only. UTF-8 byte count + prompt allowance is not measured
    // input token count; output budget is the maximum requested tokens.
    public double EstimateMilliseconds(int inputBytes,int maxTokens,double exchangeMs)
    {
        if(inputBytes<1||maxTokens<1||!double.IsFinite(exchangeMs)||exchangeMs<0||Available==0||
            PrefillTokensPerSecond<=0||DecodeTokensPerSecond<=0)return double.PositiveInfinity;
        return 2*exchangeMs+1000*((inputBytes+128d)/PrefillTokensPerSecond+maxTokens/DecodeTokensPerSecond);
    }
}
