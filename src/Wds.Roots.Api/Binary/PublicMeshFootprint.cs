// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Buffers.Binary;
using System.Security.Cryptography;

namespace Wds.Roots.Api.Binary;

// Portable, owner-signed PUBLIC REP identity sample. Never a private Mesh
// membership, route, grant or claim that the named nodes are online.
public sealed class PublicMeshFootprint
{
    public const ushort Type=0x0106;
    public const int Prefix=56, MaxLinks=8, MaxBytes=1024;
    public const long LifetimeMs=15*60*1000, ClockSkewMs=5000;
    public string Owner {get;}
    public long IssuedUnixMs {get;}
    public long ExpiresUnixMs {get;}
    readonly ReadOnlyMemory<byte> frame;
    public ReadOnlyMemory<byte> Bytes=>frame;
    public int Count {get;}
    PublicMeshFootprint(ReadOnlyMemory<byte> frame,string owner,long issued,long expires,int count)
    {this.frame=frame;Owner=owner;IssuedUnixMs=issued;ExpiresUnixMs=expires;Count=count;}
    public ReadOnlySpan<byte> Link(int i)=>i>=0&&i<Count?frame.Span.Slice(20+Prefix+32*i,32):
        throw new ArgumentOutOfRangeException(nameof(i));
    static string Hex(ReadOnlySpan<byte> bytes)=>Convert.ToHexString(bytes).ToLowerInvariant();
    static bool Hash(string? value)=>value is {Length:64}&&value.All(c=>c is >= '0' and <= '9' or >= 'a' and <= 'f');
    public static byte[] Sign(ECDsa key,IEnumerable<string> publicLinks,long now)
    {
        if(now<0||now>long.MaxValue-LifetimeMs)throw new ArgumentOutOfRangeException(nameof(now));
        byte[] spki=key.ExportSubjectPublicKeyInfo();
        if(spki.Length is <1 or >256)throw new ArgumentException("Invalid public identity key.");
        byte[] owner=SHA256.HashData(spki);string id=Hex(owner);
        var links=publicLinks.Where(x=>Hash(x)&&x!=id).Distinct(StringComparer.Ordinal).Take(MaxLinks)
            .Order(StringComparer.Ordinal).ToArray();
        var bytes=RootsBinaryFrame.Allocate(Type,Prefix+32*links.Length+spki.Length,RootsBinaryFrame.SignedP256);
        var c=bytes.AsSpan(20,Prefix+32*links.Length+spki.Length);
        BinaryPrimitives.WriteUInt16LittleEndian(c,MeshIdentitySchemes.RepSpkiSha256);
        BinaryPrimitives.WriteUInt16LittleEndian(c[2..],(ushort)links.Length);
        BinaryPrimitives.WriteInt64LittleEndian(c[4..],now);
        BinaryPrimitives.WriteInt64LittleEndian(c[12..],now+LifetimeMs);
        owner.CopyTo(c[20..]);BinaryPrimitives.WriteUInt16LittleEndian(c[52..],(ushort)spki.Length);
        for(int i=0;i<links.Length;i++)Convert.FromHexString(links[i]).CopyTo(c[(Prefix+32*i)..]);
        spki.CopyTo(c[(Prefix+32*links.Length)..]);
        RootsBinaryFrame.Sign(bytes,Type,key);return bytes;
    }
    // The expected owner comes from the authenticated REP channel or the
    // already bound public cache filename, never from a claimed route.
    public static PublicMeshFootprint Verify(ReadOnlyMemory<byte> bytes,string expectedOwner,long now)
    {
        if(bytes.Length>MaxBytes||!Hash(expectedOwner)||now<0)throw new InvalidDataException("Public footprint bounds.");
        var c=RootsBinaryFrame.Read(bytes.Span,Type,RootsBinaryFrame.SignedP256).Core;
        if(c.Length<Prefix||BinaryPrimitives.ReadUInt16LittleEndian(c)!=MeshIdentitySchemes.RepSpkiSha256)
            throw new InvalidDataException("Public footprint identity scheme.");
        int n=BinaryPrimitives.ReadUInt16LittleEndian(c[2..]),k=BinaryPrimitives.ReadUInt16LittleEndian(c[52..]);
        long issued=BinaryPrimitives.ReadInt64LittleEndian(c[4..]),expires=BinaryPrimitives.ReadInt64LittleEndian(c[12..]);
        if(n>MaxLinks||k is <1 or >256||c.Length!=Prefix+32*n+k||BinaryPrimitives.ReadUInt16LittleEndian(c[54..])!=0||
            issued<0||(issued>now&&issued-now>ClockSkewMs)||expires<=now||expires<=issued||expires-issued>LifetimeMs||
            Hex(c.Slice(20,32))!=expectedOwner)throw new InvalidDataException("Public footprint owner/time/length.");
        var spki=c.Slice(Prefix+32*n,k);
        using var key=ECDsa.Create();
        key.ImportSubjectPublicKeyInfo(spki,out int read);
        if(read!=k||!spki.SequenceEqual(key.ExportSubjectPublicKeyInfo())||
            !CryptographicOperations.FixedTimeEquals(SHA256.HashData(spki),c.Slice(20,32))||
            !RootsBinaryFrame.Verify(bytes.Span,Type,key))throw new CryptographicException("Invalid public footprint signature.");
        ReadOnlySpan<byte> previous=default;
        for(int i=0;i<n;i++)
        {
            var id=c.Slice(Prefix+32*i,32);
            if(id.SequenceEqual(c.Slice(20,32))||i>0&&previous.SequenceCompareTo(id)>=0)
                throw new InvalidDataException("Public footprint links must be ordered, unique, and not self.");
            previous=id;
        }
        return new(bytes,expectedOwner,issued,expires,n);
    }
}
