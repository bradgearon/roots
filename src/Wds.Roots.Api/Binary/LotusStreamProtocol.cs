// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Buffers.Binary;
using System.Security.Cryptography;

namespace Wds.Roots.Api.Binary;

// Scoped private demand announcement: stable logical Lotus ID, live instance,
// manifest/profile, exact recipient and fresh TLS member challenge. No input.
public sealed record LotusAnnouncement(Guid Lotus,Guid Instance,ulong Sequence,long Issued,long Expires,
    ReadOnlyMemory<byte> Profile,int Demand,long Accepted,long Failed,double ObservedMs,long ObservedAt)
{
    public const ushort Type=0x0409;
    public const int Size=240;
    public const int MaxBytes=20+Size+64;
    public static Guid LogicalId(string owner)=>new(LotusTranslationProtocol.Scope(owner).AsSpan(0,16),true);
    static bool Valid(LotusAnnouncement a)=>a.Lotus!=Guid.Empty&&a.Instance!=Guid.Empty&&a.Sequence>0&&
        a.Issued>=0&&a.Expires>a.Issued&&a.Expires-a.Issued<=30_000&&a.Profile.Length==32&&
        a.Demand is >=0 and <=64&&a.Accepted is >=0 and <=1_000_000_000&&a.Failed is >=0 and <=1_000_000_000&&
        double.IsFinite(a.ObservedMs)&&a.ObservedMs is >=0 and <=60_000&&a.ObservedAt>=0&&a.ObservedAt<=a.Issued;
    public static byte[] Sign(LotusAnnouncement a,string owner,string recipient,string challenge,ECDsa key)
    {
        if(!Valid(a)||a.Lotus!=LogicalId(owner))throw new ArgumentException("Invalid Lotus announcement.");
        var f=RootsBinaryFrame.Allocate(Type,Size,RootsBinaryFrame.SignedP256);var b=f.AsSpan(20,Size);
        Convert.FromHexString(owner).CopyTo(b);Convert.FromHexString(recipient).CopyTo(b[32..]);Convert.FromHexString(challenge).CopyTo(b[64..]);
        a.Lotus.TryWriteBytes(b[96..],true,out _);a.Instance.TryWriteBytes(b[112..],true,out _);
        BinaryPrimitives.WriteUInt64LittleEndian(b[128..],a.Sequence);
        BinaryPrimitives.WriteInt64LittleEndian(b[136..],a.Issued);BinaryPrimitives.WriteInt64LittleEndian(b[144..],a.Expires);
        a.Profile.Span.CopyTo(b[152..]);LotusTranslationProtocol.Manifest(a.Profile.Span).CopyTo(b[184..]);
        BinaryPrimitives.WriteUInt32LittleEndian(b[216..],(uint)a.Demand);
        // Compact feedback is a recent, bounded observation, not a payment
        // balance. Full counters remain in the local operational index.
        BinaryPrimitives.WriteUInt32LittleEndian(b[220..],(uint)a.Accepted);
        BinaryPrimitives.WriteUInt32LittleEndian(b[224..],(uint)a.Failed);
        BinaryPrimitives.WriteSingleLittleEndian(b[228..],(float)a.ObservedMs);
        BinaryPrimitives.WriteInt64LittleEndian(b[232..],a.ObservedAt);
        RootsBinaryFrame.Sign(f,Type,key);return f;
    }
    public static LotusAnnouncement Verify(ReadOnlyMemory<byte> f,string owner,string recipient,string challenge,ECDsa key,long now)
    {
        if(f.Length!=MaxBytes||!RootsBinaryFrame.Verify(f.Span,Type,key))throw new InvalidDataException("Announcement signature.");
        var b=RootsBinaryFrame.Read(f.Span,Type,RootsBinaryFrame.SignedP256).Core;
        if(b.Length!=Size||!b[..32].SequenceEqual(Convert.FromHexString(owner))||
            !b.Slice(32,32).SequenceEqual(Convert.FromHexString(recipient))||!b.Slice(64,32).SequenceEqual(Convert.FromHexString(challenge))||
            BinaryPrimitives.ReadUInt32LittleEndian(b[216..])>64||!b.Slice(184,32).SequenceEqual(LotusTranslationProtocol.Manifest(b.Slice(152,32))))throw new InvalidDataException("Announcement scope.");
        var a=new LotusAnnouncement(new Guid(b.Slice(96,16),true),new Guid(b.Slice(112,16),true),
            BinaryPrimitives.ReadUInt64LittleEndian(b[128..]),BinaryPrimitives.ReadInt64LittleEndian(b[136..]),
            BinaryPrimitives.ReadInt64LittleEndian(b[144..]),f.Slice(20+152,32),
            checked((int)BinaryPrimitives.ReadUInt32LittleEndian(b[216..])),BinaryPrimitives.ReadUInt32LittleEndian(b[220..]),
            BinaryPrimitives.ReadUInt32LittleEndian(b[224..]),BinaryPrimitives.ReadSingleLittleEndian(b[228..]),
            BinaryPrimitives.ReadInt64LittleEndian(b[232..]));
        if(!Valid(a)||a.Lotus!=LogicalId(owner)||a.Expires<=now||a.Issued>now+5000)throw new InvalidDataException("Announcement time/identity.");
        return a;
    }
}
public enum LotusStreamKind:byte { Open=1, Data=2, Cancel=3, End=4, Control=5 }
public sealed record LotusStreamMessage(Guid Request,LotusStreamKind Kind,byte[] Payload);
public static class LotusStreamFrame
{
    public const ushort Type=0x040a;
    public const int MaxPayload=32788,MaxBytes=20+24+MaxPayload;
    static bool Valid(Guid id,LotusStreamKind kind,int size)=>Enum.IsDefined(kind)&&
        (kind==LotusStreamKind.Control)==(id==Guid.Empty)&&
        (kind is LotusStreamKind.Cancel or LotusStreamKind.End?size==0:size is >=20 and <=MaxPayload);
    public static byte[] Encode(Guid id,LotusStreamKind kind,ReadOnlySpan<byte> payload)
    {
        if(!Valid(id,kind,payload.Length))throw new InvalidDataException("Lotus stream frame.");
        var f=RootsBinaryFrame.Allocate(Type,24+payload.Length);var b=f.AsSpan(20);
        id.TryWriteBytes(b,true,out _);b[16]=(byte)kind;BinaryPrimitives.WriteUInt32LittleEndian(b[20..],(uint)payload.Length);
        payload.CopyTo(b[24..]);return f;
    }
    public static LotusStreamMessage Read(ReadOnlySpan<byte> f)
    {
        if(f.Length>MaxBytes)throw new InvalidDataException("Stream frame limit.");
        var v=RootsBinaryFrame.Read(f,Type);var b=v.Core;
        if(b.Length<24||!v.Extensions.IsEmpty||b[17]!=0||b[18]!=0||b[19]!=0||
            BinaryPrimitives.ReadUInt32LittleEndian(b[20..])!=(uint)(b.Length-24))throw new InvalidDataException("Stream frame bounds.");
        Guid id=new(b[..16],true);var kind=(LotusStreamKind)b[16];
        if(!Valid(id,kind,b.Length-24))throw new InvalidDataException("Stream frame kind.");
        return new(id,kind,b[24..].ToArray());
    }
}
