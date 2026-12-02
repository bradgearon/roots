// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text;
using Wds.Roots.Api.Lotus;

namespace Wds.Roots.Api.Binary;

// Self-contained typed references for signed/forwardable records. Do not sign
// session-local table indexes: their interpretation could change at a relay.
public static class AstroBinaryStatus
{
    public const int FixedSize=208, MaxSize=RootsBinaryFrame.HeaderSize+FixedSize+128+RootsBinaryFrame.SignatureSize+1024;
    const ushort TranslateCapability=1;
    static void WriteIdentity(Span<byte> target,string pin)
    {
        BinaryPrimitives.WriteUInt16LittleEndian(target,MeshIdentitySchemes.TlsCertificateSha256);
        BinaryPrimitives.WriteUInt16LittleEndian(target[2..],32);
        Convert.FromHexString(pin).CopyTo(target[4..]);
    }
    static bool Identity(ReadOnlySpan<byte> data,ReadOnlySpan<byte> expected)=>
        BinaryPrimitives.ReadUInt16LittleEndian(data)==MeshIdentitySchemes.TlsCertificateSha256&&
        BinaryPrimitives.ReadUInt16LittleEndian(data[2..])==32&&data.Slice(4,32).SequenceEqual(expected);
    public static byte[] Encode(AstroPeerStatus status,ECDsa key)
    {
        if(!AstroPeerReports.Valid(status,status.Sender,status.Recipient,status.Nonce,status.IssuedUnixMs))
            throw new ArgumentException("Invalid Astro status.");
        var frame=RootsBinaryFrame.Allocate(RootsBinaryFrame.AstroStatus,FixedSize+status.Model.Length,RootsBinaryFrame.SignedP256);
        var c=frame.AsSpan(RootsBinaryFrame.HeaderSize,FixedSize+status.Model.Length);
        WriteIdentity(c,status.Sender);WriteIdentity(c[36..],status.Recipient);
        Convert.FromHexString(status.Nonce).CopyTo(c[72..]);
        BinaryPrimitives.WriteInt64LittleEndian(c[104..],status.IssuedUnixMs);
        BinaryPrimitives.WriteInt64LittleEndian(c[112..],status.ExpiresUnixMs);
        BinaryPrimitives.WriteUInt16LittleEndian(c[120..],TranslateCapability);
        BinaryPrimitives.WriteUInt16LittleEndian(c[122..],(ushort)(status.BackendSlots??0));
        BinaryPrimitives.WriteUInt16LittleEndian(c[124..],(ushort)(status.ModelSha256==null?0:1));
        BinaryPrimitives.WriteUInt16LittleEndian(c[126..],(ushort)status.Model.Length);
        if(status.ModelSha256!=null)Convert.FromHexString(status.ModelSha256).CopyTo(c[128..]);
        var p=status.Performance;
        BinaryPrimitives.WriteInt64LittleEndian(c[160..],p.Samples);
        BinaryPrimitives.WriteInt64LittleEndian(c[168..],p.PromptTokens);
        BinaryPrimitives.WriteDoubleLittleEndian(c[176..],p.PromptMs);
        BinaryPrimitives.WriteInt64LittleEndian(c[184..],p.OutputTokens);
        BinaryPrimitives.WriteDoubleLittleEndian(c[192..],p.OutputMs);
        BinaryPrimitives.WriteInt64LittleEndian(c[200..],p.ObservedUnixMs);
        Encoding.ASCII.GetBytes(status.Model.AsSpan(),c[FixedSize..]);
        RootsBinaryFrame.Sign(frame,RootsBinaryFrame.AstroStatus,key);
        return frame;
    }
    public static AstroPeerStatus? Verify(ReadOnlySpan<byte> frame,string sender,string recipient,string nonce,ECDsa authorizedKey,long now)
    {
        if(frame.Length>MaxSize||sender.Length!=64||recipient.Length!=64||nonce.Length!=64||
            !RootsBinaryFrame.Verify(frame,RootsBinaryFrame.AstroStatus,authorizedKey))return null;
        try
        {
            var c=RootsBinaryFrame.Read(frame,RootsBinaryFrame.AstroStatus,RootsBinaryFrame.SignedP256).Core;
            if(c.Length<FixedSize||!Identity(c,Convert.FromHexString(sender))||!Identity(c[36..],Convert.FromHexString(recipient))||
                !c.Slice(72,32).SequenceEqual(Convert.FromHexString(nonce)))return null;
            ushort capability=BinaryPrimitives.ReadUInt16LittleEndian(c[120..]);
            int slots=BinaryPrimitives.ReadUInt16LittleEndian(c[122..]);
            ushort flags=BinaryPrimitives.ReadUInt16LittleEndian(c[124..]);
            int nameLength=BinaryPrimitives.ReadUInt16LittleEndian(c[126..]);
            if(capability!=TranslateCapability||slots>256||flags>1||nameLength is <1 or >128||c.Length!=FixedSize+nameLength)return null;
            if(flags==0)foreach(byte b in c.Slice(128,32))if(b!=0)return null;
            foreach(byte b in c[FixedSize..])if(b<0x21||b>0x7e)return null;
            var p=new AstroPerformance(BinaryPrimitives.ReadInt64LittleEndian(c[160..]),
                BinaryPrimitives.ReadInt64LittleEndian(c[168..]),BinaryPrimitives.ReadDoubleLittleEndian(c[176..]),
                BinaryPrimitives.ReadInt64LittleEndian(c[184..]),BinaryPrimitives.ReadDoubleLittleEndian(c[192..]),
                BinaryPrimitives.ReadInt64LittleEndian(c[200..]));
            var status=new AstroPeerStatus(1,sender,recipient,nonce,BinaryPrimitives.ReadInt64LittleEndian(c[104..]),
                BinaryPrimitives.ReadInt64LittleEndian(c[112..]),LocalTranslationLotus.Capability,Encoding.ASCII.GetString(c[FixedSize..]),
                flags==0?null:Convert.ToHexString(c.Slice(128,32)).ToLowerInvariant(),slots==0?null:slots,p,false);
            return AstroPeerReports.Valid(status,sender,recipient,nonce,now)?status:null;
        }
        catch(Exception e) when(e is InvalidDataException or ArgumentException or FormatException){return null;}
    }
}
