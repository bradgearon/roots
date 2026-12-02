// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text;
using Wds.Roots.Api.Translation;

namespace Wds.Roots.Api.Binary;

// Independent, bounded translation chunks. The provider's actual tokenizer
// and prompt adapter remain at the existing model boundary.
public static class LotusTranslationProtocol
{
    public const ushort InputType=0x0405,OutputType=0x0406,ReceiptAckType=0x0407;
    public const int MaxInputBytes=8192,MaxOutputBytes=32768,MaxTokens=512;
    static readonly UTF8Encoding Utf8=new(false,true);
    static bool Language(string? s)=>s is {Length:>=2 and <=8}&&s.All(c=>c is >= 'a' and <= 'z' or '-');
    public static byte[] EncodeInput(TranslationRequest request)
    {
        string source=request.SourceLang??"";
        if(source=="auto")source="";
        if(source!=""&&!Language(source)||!Language(request.TargetLang)||request.Text.Contains('\0')||
            string.IsNullOrWhiteSpace(request.Text)||request.Text.Contains("<|plamo:",StringComparison.Ordinal))
            throw new ArgumentException("Invalid Lotus translation input.");
        int n=Utf8.GetByteCount(request.Text);
        if(n>MaxInputBytes||request.MaxTokens is <1 or >MaxTokens)throw new ArgumentException("Lotus translation input limit.");
        var frame=RootsBinaryFrame.Allocate(InputType,8+source.Length+request.TargetLang.Length+n);
        var c=frame.AsSpan(20);
        c[0]=(byte)source.Length;c[1]=(byte)request.TargetLang.Length;
        BinaryPrimitives.WriteUInt32LittleEndian(c[4..],(uint)n);
        Encoding.ASCII.GetBytes(source.AsSpan(),c[8..]);
        Encoding.ASCII.GetBytes(request.TargetLang.AsSpan(),c[(8+source.Length)..]);
        Utf8.GetBytes(request.Text.AsSpan(),c[(8+source.Length+request.TargetLang.Length)..]);return frame;
    }
    public static TranslationRequest ReadInput(ReadOnlySpan<byte> bytes,int tokens)
    {
        if(bytes.Length>20+8+16+MaxInputBytes||tokens is <1 or >MaxTokens)throw new InvalidDataException("Translation bounds.");
        var c=RootsBinaryFrame.Read(bytes,InputType).Core;
        if(c.Length<8||c[0]>8||c[1] is <2 or >8||c[2]!=0||c[3]!=0)throw new InvalidDataException("Translation header.");
        int start=8+c[0]+c[1];uint n=BinaryPrimitives.ReadUInt32LittleEndian(c[4..]);
        if(n is <1 or >MaxInputBytes||c.Length!=start+n)throw new InvalidDataException("Translation input size.");
        string source=Encoding.ASCII.GetString(c.Slice(8,c[0])),target=Encoding.ASCII.GetString(c.Slice(8+c[0],c[1]));
        string text=Utf8.GetString(c[start..]);
        if(source!=""&&!Language(source)||!Language(target)||string.IsNullOrWhiteSpace(text)||text.Contains('\0')||
            text.Contains("<|plamo:",StringComparison.Ordinal))throw new InvalidDataException("Translation input invalid.");
        return new(){Text=text,SourceLang=source==""?null:source,TargetLang=target,MaxTokens=tokens};
    }
    public static byte[] EncodeOutput(string text)
    {
        if(string.IsNullOrWhiteSpace(text)||text.Contains('\0'))throw new InvalidDataException("Invalid translation output.");
        int n=Utf8.GetByteCount(text);
        if(n>MaxOutputBytes)throw new InvalidDataException("Translation output too large.");
        var frame=RootsBinaryFrame.Allocate(OutputType,n);Utf8.GetBytes(text.AsSpan(),frame.AsSpan(20));return frame;
    }
    public static string ReadOutput(ReadOnlySpan<byte> frame)
    {
        if(frame.Length>20+MaxOutputBytes)throw new InvalidDataException("Translation output bounds.");
        string text=Utf8.GetString(RootsBinaryFrame.Read(frame,OutputType).Core);
        if(string.IsNullOrWhiteSpace(text)||text.Contains('\0'))throw new InvalidDataException("Invalid translation output.");
        return text;
    }
    public static byte[] EncodeReceiptAck(ReadOnlySpan<byte> receipt)
    {
        var frame=RootsBinaryFrame.Allocate(ReceiptAckType,32);
        SHA256.HashData(receipt,frame.AsSpan(20));return frame;
    }
    public static bool VerifyReceiptAck(ReadOnlySpan<byte> frame,ReadOnlySpan<byte> receipt)
    {
        var core=RootsBinaryFrame.Read(frame,ReceiptAckType).Core;
        return core.Length==32&&CryptographicOperations.FixedTimeEquals(core,SHA256.HashData(receipt));
    }
    // Required by the negotiated translation dispatch profile. The base
    // request offsets are unchanged; extension tag 1 carries chunk + attempt.
    public static byte[] EncodeDispatch(LotusRequestRecord request,uint chunk,ulong fence)
    {
        if(chunk>=32||fence==0)throw new ArgumentException("Invalid chunk attempt.");
        var core=LotusWorkRecords.Encode(request);var frame=new byte[core.Length+20];core.CopyTo(frame,0);
        BinaryPrimitives.WriteUInt32LittleEndian(frame.AsSpan(12),(uint)(frame.Length-20));
        var ext=frame.AsSpan(core.Length);
        BinaryPrimitives.WriteUInt16LittleEndian(ext,1);
        BinaryPrimitives.WriteUInt32LittleEndian(ext[4..],12);
        BinaryPrimitives.WriteUInt32LittleEndian(ext[8..],chunk);
        BinaryPrimitives.WriteUInt64LittleEndian(ext[12..],fence);return frame;
    }
    public static (LotusRequestRecord Request,uint Chunk,ulong Fence) ReadDispatch(ReadOnlyMemory<byte> frame)
    {
        var view=RootsBinaryFrame.Read(frame.Span,LotusWorkRecords.RequestType);
        var e=view.Extensions;
        if(e.Length!=20||BinaryPrimitives.ReadUInt16LittleEndian(e)!=1||
            BinaryPrimitives.ReadUInt32LittleEndian(e[4..])!=12)throw new InvalidDataException("Missing dispatch extension.");
        uint chunk=BinaryPrimitives.ReadUInt32LittleEndian(e[8..]);ulong fence=BinaryPrimitives.ReadUInt64LittleEndian(e[12..]);
        if(chunk>=32||fence==0)throw new InvalidDataException("Invalid dispatch attempt.");
        return (LotusWorkRecords.ReadRequest(frame),chunk,fence);
    }
    static byte[] Domain(string domain,ReadOnlySpan<byte> value)
    {
        using var hash=IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        hash.AppendData(Encoding.ASCII.GetBytes(domain+"\n"));hash.AppendData(value);return hash.GetHashAndReset();
    }
    public static byte[] Profile(string modelSha256)=>Domain("roots.lotus.translate.plamo.adapter.v1",Convert.FromHexString(modelSha256));
    public static byte[] Scope(string requester)=>Domain("roots.lotus.private.translate.scope.v1",Convert.FromHexString(requester));
    public static byte[] Manifest(ReadOnlySpan<byte> profile)=>Domain("roots.lotus.translate.manifest.v1",profile);
    public static byte[] Resource(string provider)=>Domain("roots.astro.translation.resource.v1",Convert.FromHexString(provider));
    public static Guid Session(string challenge)=>new(Convert.FromHexString(challenge).AsSpan(0,16),true);
    public static MeshReferenceTable Dictionary(string a,string b)
    {
        if(a==b)throw new ArgumentException("Self work dictionary.");
        string[] pins=[a,b];Array.Sort(pins,StringComparer.Ordinal);
        byte[] first=Convert.FromHexString(pins[0]),second=Convert.FromHexString(pins[1]);
        var digest=Domain("roots.mesh.work.dictionary.v1",[..first,..second]);
        return MeshReferenceTable.Open(MeshReferenceTable.Encode(new Guid(digest.AsSpan(0,16),true),1,
            [new(MeshIdentitySchemes.TlsCertificateSha256,first),new(MeshIdentitySchemes.TlsCertificateSha256,second)]));
    }
    public static bool SameKey(LotusWorkKey a,LotusWorkKey b)=>a.Instance==b.Instance&&a.Request==b.Request&&
        a.Scope.Span.SequenceEqual(b.Scope.Span)&&a.Manifest.Span.SequenceEqual(b.Manifest.Span);
}
