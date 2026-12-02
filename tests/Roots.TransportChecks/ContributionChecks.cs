// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Security.Cryptography;
using System.Security.Cryptography.X509Certificates;
using Wds.Roots.Api.Binary;
using Wds.Roots.Host;

internal static class ContributionChecks
{
    static void Check(bool ok,string why){if(!ok)throw new Exception(why);}
    static void RunDenied(Action test)
    {
        try{test();}catch(Exception e) when(e is InvalidDataException or CryptographicException or ArgumentException){return;}
        throw new Exception("Invalid contribution accepted.");
    }
    internal static void Run()
    {
        string root=Path.Combine(Path.GetTempPath(),"roots-contributions-"+Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        try{
            using var owner=new DesktopMeshIdentity(Path.Combine(root,"owner"));
            using var worker=new DesktopMeshIdentity(Path.Combine(root,"worker"));
            using var other=new DesktopMeshIdentity(Path.Combine(root,"other"));
            using var ownerKey=owner.Certificate.GetECDsaPrivateKey()!;
            using var workerKey=worker.Certificate.GetECDsaPrivateKey()!;
            var table=LotusTranslationProtocol.Dictionary(owner.Pin,worker.Pin);
            uint oi=table.Find(MeshIdentitySchemes.TlsCertificateSha256,Convert.FromHexString(owner.Pin)),
                wi=table.Find(MeshIdentitySchemes.TlsCertificateSha256,Convert.FromHexString(worker.Pin));
            var key=new LotusWorkKey(LotusTranslationProtocol.Scope(owner.Pin),Guid.NewGuid(),Guid.NewGuid(),RandomNumberGenerator.GetBytes(32));
            long now=DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
            var lease=new LotusLeaseRecord(key,Guid.NewGuid(),table.Digest,wi,wi,LotusTranslationProtocol.Resource(worker.Pin),1,now+30_000,1,0);
            var receipt=new LotusReceiptRecord(key,lease.Lease,table.Digest,oi,wi,0,1,SHA256.HashData("translated"u8),now,1,1);
            byte[] l=LotusWorkRecords.Encode(lease,workerKey),r=LotusWorkRecords.Encode(receipt,ownerKey);
            string path=Path.Combine(root,"ledger.rbin");
            using(var ledger=new ContributionLedger(path,worker.Pin)){
                Check(ledger.Record(l,r,owner.Certificate.RawData,worker.Certificate.RawData),"Durable accepted receipt.");
                Check(ledger.Record(l,r,owner.Certificate.RawData,worker.Certificate.RawData)&&ledger.Count==1,"Exact replay deduplicated.");
                Check(ledger.For(owner.Pin).Provided==1&&ledger.For(owner.Pin).Received==0,"Provider-side bilateral accounting.");
                byte[] conflict=LotusWorkRecords.Encode(receipt with{Result=SHA256.HashData("different"u8)},ownerKey);
                RunDenied(()=>ledger.Record(l,conflict,owner.Certificate.RawData,worker.Certificate.RawData));
                RunDenied(()=>ledger.Record(l,r,other.Certificate.RawData,worker.Certificate.RawData));
                byte[] tampered=(byte[])l.Clone();tampered[^1]^=1;
                RunDenied(()=>ledger.Record(tampered,r,owner.Certificate.RawData,worker.Certificate.RawData));
            }
            long length=new FileInfo(path).Length;
            using(var tail=new FileStream(path,FileMode.Append))tail.Write(new byte[]{1,2,3});
            using(var recovered=new ContributionLedger(path,worker.Pin)){
                Check(recovered.Count==1&&recovered.Contains(key,0)&&recovered.For(owner.Pin).Provided==1,"Rebuild exact acceptance index after restart.");
                Check(recovered.Record(l,r,owner.Certificate.RawData,worker.Certificate.RawData)&&recovered.Count==1,"Replay after restart.");
            }
            Check(new FileInfo(path).Length==length,"Interrupted final record recovered.");
            using(var requester=new ContributionLedger(Path.Combine(root,"requester.rbin"),owner.Pin)){
                Check(requester.Record(l,r,owner.Certificate.RawData,worker.Certificate.RawData)&&requester.For(worker.Pin).Received==1,"Requester-side counters.");
            }
            byte[] corrupted=File.ReadAllBytes(path);corrupted[^1]^=1;File.WriteAllBytes(path,corrupted);
            RunDenied(()=>{using var rejected=new ContributionLedger(path,worker.Pin);});
            Console.WriteLine("Durable signed contribution ledger: exact replay, restart, opposite directions, tamper and conflict checks passed.");
        }finally{Directory.Delete(root,true);}
    }
}
