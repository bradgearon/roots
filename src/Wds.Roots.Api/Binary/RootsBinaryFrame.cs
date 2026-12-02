// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Buffers.Binary;
using System.Security.Cryptography;

namespace Wds.Roots.Api.Binary;

// Wire format, never a dump of a platform struct. See design/binary-records.md.
public static class RootsBinaryFrame
{
    public const int HeaderSize=20, SignatureSize=64, MaxFrameSize=16*1024*1024;
    public const ushort SignedP256=1;
    public const ushort MeshDictionary=0x0101, MeshPeerSet=0x0102, AstroStatus=0x0201, KnowledgeInventory=0x0301;
    public static byte[] Allocate(ushort type,int coreLength,ushort flags=0)
    {
        int trailer=flags==SignedP256?SignatureSize:0;
        if(type==0||coreLength<0||coreLength>MaxFrameSize-HeaderSize-trailer||(flags&~SignedP256)!=0)
            throw new ArgumentException("Invalid binary frame limits.");
        var bytes=new byte[HeaderSize+coreLength+trailer];
        "RBIN"u8.CopyTo(bytes);
        BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(4),1);
        BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(6),type);
        BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(8),1);
        BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(10),flags);
        BinaryPrimitives.WriteUInt32LittleEndian(bytes.AsSpan(12),(uint)(coreLength+trailer));
        BinaryPrimitives.WriteUInt32LittleEndian(bytes.AsSpan(16),(uint)coreLength);
        return bytes;
    }
    // The view borrows its bytes. Keep the backing buffer alive and immutable
    // until every consumer has finished. Never retain an unowned pooled span.
    public static RootsBinaryView Read(ReadOnlySpan<byte> bytes,ushort type,ushort flags=0)
    {
        if(bytes.Length<HeaderSize||bytes.Length>MaxFrameSize||!bytes[..4].SequenceEqual("RBIN"u8)||
            BinaryPrimitives.ReadUInt16LittleEndian(bytes[4..])!=1||
            BinaryPrimitives.ReadUInt16LittleEndian(bytes[6..])!=type||type==0||
            BinaryPrimitives.ReadUInt16LittleEndian(bytes[8..])!=1||
            BinaryPrimitives.ReadUInt16LittleEndian(bytes[10..])!=flags||(flags&~SignedP256)!=0)
            throw new InvalidDataException("Unsupported binary record.");
        uint body=BinaryPrimitives.ReadUInt32LittleEndian(bytes[12..]);
        uint core=BinaryPrimitives.ReadUInt32LittleEndian(bytes[16..]);
        int trailer=flags==SignedP256?SignatureSize:0;
        if(body!=(uint)(bytes.Length-HeaderSize)||body<(uint)trailer||core>body-(uint)trailer)
            throw new InvalidDataException("Invalid binary record bounds.");
        var extensions=bytes.Slice(HeaderSize+(int)core,(int)(body-core)-(int)trailer);
        ValidateExtensions(extensions);
        return new RootsBinaryView(bytes.Slice(HeaderSize,(int)core),extensions,bytes[..(bytes.Length-trailer)],
            bytes[(bytes.Length-trailer)..]);
    }
    // Strictly increasing tags, no duplicates. Current profile knows no
    // extensions, so unknown critical fields fail closed; optional ones survive.
    static void ValidateExtensions(ReadOnlySpan<byte> data)
    {
        ushort previous=0;
        while(!data.IsEmpty)
        {
            if(data.Length<8)throw new InvalidDataException("Truncated extension.");
            ushort tag=BinaryPrimitives.ReadUInt16LittleEndian(data);
            ushort flags=BinaryPrimitives.ReadUInt16LittleEndian(data[2..]);
            uint length=BinaryPrimitives.ReadUInt32LittleEndian(data[4..]);
            if(tag<=previous||flags!=0||length>(uint)(data.Length-8))
                throw new InvalidDataException("Unsupported or invalid binary extension.");
            previous=tag;data=data[(8+(int)length)..];
        }
    }
    static bool IsP256(ECDsa key) => key.KeySize==256&&key.ExportParameters(false).Curve.Oid.Value=="1.2.840.10045.3.1.7";
    public static void Sign(byte[] frame,ushort type,ECDsa key)
    {
        var view=Read(frame,type,SignedP256);
        if(!IsP256(key))throw new ArgumentException("P-256 required.");
        byte[] signature=key.SignData(view.SignedBytes,HashAlgorithmName.SHA256,DSASignatureFormat.IeeeP1363FixedFieldConcatenation);
        if(signature.Length!=SignatureSize)throw new CryptographicException("Unexpected signature size.");
        signature.CopyTo(frame,frame.Length-SignatureSize);
    }
    public static bool Verify(ReadOnlySpan<byte> frame,ushort type,ECDsa key)
    {
        try
        {
            var view=Read(frame,type,SignedP256);
            return IsP256(key)&&key.VerifyData(view.SignedBytes,view.Signature,HashAlgorithmName.SHA256,DSASignatureFormat.IeeeP1363FixedFieldConcatenation);
        }
        catch(Exception e) when(e is InvalidDataException or CryptographicException or ArgumentException){return false;}
    }
}

public readonly ref struct RootsBinaryView(ReadOnlySpan<byte> core,ReadOnlySpan<byte> extensions,
    ReadOnlySpan<byte> signedBytes,ReadOnlySpan<byte> signature)
{
    public ReadOnlySpan<byte> Core {get;}=core;
    public ReadOnlySpan<byte> Extensions {get;}=extensions;
    public ReadOnlySpan<byte> SignedBytes {get;}=signedBytes;
    public ReadOnlySpan<byte> Signature {get;}=signature;
}
