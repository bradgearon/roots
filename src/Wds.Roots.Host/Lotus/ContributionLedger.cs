// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Security.Cryptography.X509Certificates;
using Wds.Roots.Api.Binary;

namespace Wds.Roots.Host;

internal sealed record BilateralContribution(long Provided,long Received)
{
    public long Balance=>Received-Provided;
}

// Local, nontransferable accepted-operation accounting. Both original signed
// records and certificate identities are retained. No prompts, results,
// monetary value, public credit claims or permission grants are recorded.
internal sealed class ContributionLedger:IDisposable
{
    internal const ushort Type=0x0408;
    const int Prefix=48,MaxFrame=24*1024,MaxEntries=32768;
    const long MaxBytes=64*1024*1024;
    readonly FileStream stream;
    readonly string local;
    readonly object gate=new();
    readonly Dictionary<string,byte[]> seen=new(StringComparer.Ordinal);
    readonly Dictionary<string,BilateralContribution> balances=new(StringComparer.Ordinal);
    bool failed;
    internal bool Writable {get{lock(gate)return !failed&&seen.Count<MaxEntries&&stream.Length<MaxBytes-MaxFrame;}}
    internal int Count {get{lock(gate)return seen.Count;}}
    internal static string Id(LotusWorkKey key,uint chunk)=>
        Convert.ToHexString(key.Scope.Span)+"/"+key.Instance.ToString("N")+"/"+key.Request.ToString("N")+"/"+chunk;
    internal ContributionLedger(string path,string local)
    {
        this.local=local;
        stream=new FileStream(path,FileMode.OpenOrCreate,FileAccess.ReadWrite,FileShare.Read);
        try{
            if(!OperatingSystem.IsWindows())File.SetUnixFileMode(path,UnixFileMode.UserRead|UnixFileMode.UserWrite);
            if(stream.Length>MaxBytes)throw new InvalidDataException("Contribution ledger quota.");
            while(stream.Position<stream.Length){
                long start=stream.Position;byte[] frame;
                try{frame=ReadFrame(stream);}
                catch(EndOfStreamException){stream.SetLength(start);stream.Flush(true);break;}
                var accepted=Decode(frame);
                if(!seen.TryGetValue(accepted.Id,out var prior)){
                    if(seen.Count>=MaxEntries)throw new InvalidDataException("Contribution index quota.");
                    Add(accepted);
                }else if(!CryptographicOperations.FixedTimeEquals(prior,accepted.ReceiptHash))
                    throw new InvalidDataException("Conflicting accepted contribution.");
            }
            stream.Position=stream.Length;
        }catch{stream.Dispose();throw;}
    }
    sealed record Accepted(string Id,string Peer,bool Provided,byte[] ReceiptHash);
    internal BilateralContribution For(string peer)
    {lock(gate)return balances.GetValueOrDefault(peer)??new(0,0);}
    internal bool Contains(LotusWorkKey key,uint chunk)
    {lock(gate)return seen.ContainsKey(Id(key,chunk));}
    void Add(Accepted a)
    {
        seen.Add(a.Id,a.ReceiptHash);var old=balances.GetValueOrDefault(a.Peer)??new(0,0);
        balances[a.Peer]=a.Provided?old with{Provided=old.Provided+1}:old with{Received=old.Received+1};
    }
    static byte[] ReadFrame(Stream stream)
    {
        byte[] header=new byte[20];stream.ReadExactly(header);
        if(!header.AsSpan(0,4).SequenceEqual("RBIN"u8))throw new InvalidDataException("Contribution ledger header.");
        uint length=BinaryPrimitives.ReadUInt32LittleEndian(header.AsSpan(12));
        if(length<Prefix||length>MaxFrame-20)throw new InvalidDataException("Contribution ledger bounds.");
        byte[] bytes=new byte[20+(int)length];header.CopyTo(bytes,0);stream.ReadExactly(bytes.AsSpan(20));return bytes;
    }
    static bool Sized(int n,int max)=>n>0&&n<=max;
    static byte[] Frame(ReadOnlySpan<byte> lease,ReadOnlySpan<byte> receipt,ReadOnlySpan<byte> ownerCert,ReadOnlySpan<byte> workerCert)
    {
        if(!Sized(lease.Length,2048)||!Sized(receipt.Length,2048)||!Sized(ownerCert.Length,8192)||!Sized(workerCert.Length,8192))
            throw new InvalidDataException("Contribution payload size.");
        int n=lease.Length+receipt.Length+ownerCert.Length+workerCert.Length;
        var frame=RootsBinaryFrame.Allocate(Type,Prefix+n);var b=frame.AsSpan(20);
        BinaryPrimitives.WriteUInt32LittleEndian(b,(uint)lease.Length);BinaryPrimitives.WriteUInt32LittleEndian(b[4..],(uint)receipt.Length);
        BinaryPrimitives.WriteUInt32LittleEndian(b[8..],(uint)ownerCert.Length);BinaryPrimitives.WriteUInt32LittleEndian(b[12..],(uint)workerCert.Length);
        int pos=Prefix;
        lease.CopyTo(b[pos..]);pos+=lease.Length;receipt.CopyTo(b[pos..]);pos+=receipt.Length;
        ownerCert.CopyTo(b[pos..]);pos+=ownerCert.Length;workerCert.CopyTo(b[pos..]);
        SHA256.HashData(b[Prefix..],b.Slice(16,32));return frame;
    }
    Accepted Decode(ReadOnlyMemory<byte> frame)
    {
        if(frame.Length>MaxFrame)throw new InvalidDataException("Contribution frame size.");
        var view=RootsBinaryFrame.Read(frame.Span,Type);var b=view.Core;
        if(b.Length<Prefix||!view.Extensions.IsEmpty)throw new InvalidDataException("Contribution header.");
        int l=(int)BinaryPrimitives.ReadUInt32LittleEndian(b),r=(int)BinaryPrimitives.ReadUInt32LittleEndian(b[4..]),
            a=(int)BinaryPrimitives.ReadUInt32LittleEndian(b[8..]),w=(int)BinaryPrimitives.ReadUInt32LittleEndian(b[12..]);
        if(!Sized(l,2048)||!Sized(r,2048)||!Sized(a,8192)||!Sized(w,8192)||b.Length!=Prefix+l+r+a+w||
            !CryptographicOperations.FixedTimeEquals(b.Slice(16,32),SHA256.HashData(b[Prefix..])))
            throw new InvalidDataException("Contribution bounds or digest.");
        var leaseBytes=frame.Slice(20+Prefix,l);var receiptBytes=frame.Slice(20+Prefix+l,r);
        using var ownerCert=X509CertificateLoader.LoadCertificate(b.Slice(Prefix+l+r,a));
        using var workerCert=X509CertificateLoader.LoadCertificate(b.Slice(Prefix+l+r+a,w));
        string owner=DesktopMeshIdentity.Fingerprint(ownerCert),worker=DesktopMeshIdentity.Fingerprint(workerCert);
        if(owner==worker||(owner!=local&&worker!=local))throw new InvalidDataException("Not a bilateral local receipt.");
        using var ownerKey=ownerCert.GetECDsaPublicKey()??throw new CryptographicException("Missing owner key.");
        using var workerKey=workerCert.GetECDsaPublicKey()??throw new CryptographicException("Missing worker key.");
        var dictionary=LotusTranslationProtocol.Dictionary(owner,worker);
        // Extract only the work identity for verification. It has no authority
        // until both signatures and the independently derived scope pass.
        var key=LotusWorkRecords.ReadReceiptKey(receiptBytes);
        if(!key.Scope.Span.SequenceEqual(LotusTranslationProtocol.Scope(owner)))throw new InvalidDataException("Contribution scope.");
        var receipt=LotusWorkRecords.VerifyReceipt(receiptBytes,dictionary,MeshIdentitySchemes.TlsCertificateSha256,
            Convert.FromHexString(owner),ownerKey,key);
        var lease=LotusWorkRecords.VerifyLease(leaseBytes,dictionary,MeshIdentitySchemes.TlsCertificateSha256,
            Convert.FromHexString(worker),workerKey,key,receipt.AcceptedUnixMs);
        uint ownerIndex=dictionary.Find(MeshIdentitySchemes.TlsCertificateSha256,Convert.FromHexString(owner)),
            workerIndex=dictionary.Find(MeshIdentitySchemes.TlsCertificateSha256,Convert.FromHexString(worker));
        var at=DateTimeOffset.FromUnixTimeMilliseconds(receipt.AcceptedUnixMs);
        if(at.UtcDateTime<ownerCert.NotBefore.ToUniversalTime()||at.UtcDateTime>=ownerCert.NotAfter.ToUniversalTime()||
            at.UtcDateTime<workerCert.NotBefore.ToUniversalTime()||at.UtcDateTime>=workerCert.NotAfter.ToUniversalTime()||
            receipt.Owner!=ownerIndex||receipt.Contributor!=workerIndex||lease.Owner!=workerIndex||lease.Worker!=workerIndex||
            receipt.Lease!=lease.Lease||receipt.Fence!=lease.Fence||receipt.MeterUnit!=1||receipt.Metered!=1||
            lease.Units!=1||lease.Priority!=0||receipt.Chunk>=32||
            !lease.Resource.Span.SequenceEqual(LotusTranslationProtocol.Resource(worker)))
            throw new InvalidDataException("Contribution lease and acceptance mismatch.");
        return new(Id(key,receipt.Chunk),owner==local?worker:owner,worker==local,SHA256.HashData(receiptBytes.Span));
    }
    internal bool Record(ReadOnlySpan<byte> lease,ReadOnlySpan<byte> receipt,ReadOnlySpan<byte> ownerCert,ReadOnlySpan<byte> workerCert)
    {
        // Verify exact portable evidence before indexing; callers must have
        // also checked the live request/claim. No external import endpoint.
        byte[] frame=Frame(lease,receipt,ownerCert,workerCert);var accepted=Decode(frame);
        lock(gate)
        {
            if(seen.TryGetValue(accepted.Id,out var previous)){
                if(!CryptographicOperations.FixedTimeEquals(previous,accepted.ReceiptHash))
                    throw new InvalidDataException("Conflicting accepted receipt.");
                return true; // exact replay adds no credit
            }
            if(failed||seen.Count>=MaxEntries||stream.Length+frame.Length>MaxBytes)return false;
            try{stream.Position=stream.Length;stream.Write(frame);stream.Flush(true);Add(accepted);return true;}
            catch(Exception e) when(e is IOException or UnauthorizedAccessException){failed=true;return false;}
        }
    }
    public void Dispose()=>stream.Dispose();
}
