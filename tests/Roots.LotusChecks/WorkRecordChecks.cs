// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Security.Cryptography;
using Wds.Roots.Api.Binary;
using Wds.Roots.Api.Surface;

internal static class WorkRecordChecks
{
    static void Check(bool ok,string why){if(!ok)throw new Exception(why);}
    static void Reject(Action a){try{a();}catch(Exception e) when(e is InvalidDataException or ArgumentException){return;}throw new Exception("Invalid record accepted.");}
    static byte[] H(byte b)=>Enumerable.Repeat(b,32).ToArray();
    public static void Run()
    {
        using var key=ECDsa.Create(ECCurve.NamedCurves.nistP256);
        var owner=H(1);var peer=H(2);var scope=H(3);Guid epoch=Guid.NewGuid();
        var table=MeshReferenceTable.Open(MeshReferenceTable.Encode(Guid.NewGuid(),1,[new(1,owner),new(2,peer)]));
        const long now=1_000_000;
        var first=MeshDelta.Encode(table,scope,epoch,1,now,now+1000,1,true,[new(2,MeshDeltaKind.Present,new byte[32])],key);
        var d=MeshDelta.Verify(first,table,scope,1,owner,key,epoch,now)!;
        var cursor=new MeshDeltaCursor(epoch,scope,table.Digest,1);
        Check(d!=null&&d.Entry(0).Peer==2&&cursor.Accept(d,now)&&!cursor.Accept(d,now),"Signed initial Mesh snapshot and replay fence.");
        var next=MeshDelta.Encode(table,scope,epoch,2,now,now+1000,1,false,[new(2,MeshDeltaKind.Moved,H(4))],key);
        var moved=MeshDelta.Verify(next,table,scope,1,owner,key,epoch,now)!;
        Check(cursor.Accept(moved,now)&&moved.Entry(0).Reference.Span.SequenceEqual(H(4)),"Opaque route reference, no address.");
        Check(MeshDelta.Verify(next,table,H(5),1,owner,key,epoch,now)==null,"Wrong scope.");
        var changed=MeshReferenceTable.Open(MeshReferenceTable.Encode(table.DictionaryId,2,[new(1,owner),new(2,peer)]));
        Check(MeshDelta.Verify(next,changed,scope,1,owner,key,epoch,now)==null,"Wrong dictionary revision.");
        next[^1]^=1;Check(MeshDelta.Verify(next,table,scope,1,owner,key,epoch,now)==null,"Tampered delta.");

        var work=new LotusWorkKey(scope,Guid.NewGuid(),Guid.NewGuid(),H(6));
        var request=new LotusRequestRecord(work,Guid.NewGuid(),Guid.NewGuid(),H(7),H(8),now+5000,1,512,20);
        byte[] frame=LotusWorkRecords.Encode(request);var r=LotusWorkRecords.ReadRequest(frame);
        Check(r.Key.Request==work.Request&&r.Input.Span.SequenceEqual(request.Input.Span)&&r.MaxUnits==512,"Request view.");
        Reject(()=>LotusWorkRecords.ReadRequest(frame[..^1]));
        var leaseId=Guid.NewGuid();byte[] payload="translated"u8.ToArray();
        var chunk=new LotusChunkRecord(work,leaseId,2,0,3,SHA256.HashData(payload),(uint)payload.Length,H(8),true);
        var c=LotusWorkRecords.ReadChunk(LotusWorkRecords.Encode(chunk));
        Check(c.Fence==3&&c.Terminal&&LotusWorkRecords.VerifyPayload(c,payload)&&!LotusWorkRecords.VerifyPayload(c,"wrong"u8),"Chunk payload/fence.");
        var lease=new LotusLeaseRecord(work,leaseId,table.Digest,1,2,H(9),3,now+2000,10,4);
        byte[] signed=LotusWorkRecords.Encode(lease,key);
        Check(LotusWorkRecords.VerifyLease(signed,table,1,owner,key,work,now).Fence==3,"Lease signature.");
        Reject(()=>LotusWorkRecords.VerifyLease(signed,table,1,owner,key,work,now+2000));
        Reject(()=>LotusWorkRecords.VerifyLease(signed,changed,1,owner,key,work,now));
        var receipt=new LotusReceiptRecord(work,leaseId,table.Digest,1,2,2,3,SHA256.HashData(payload),now,1,10);
        var accepted=LotusWorkRecords.VerifyReceipt(LotusWorkRecords.Encode(receipt,key),table,1,owner,key,work);
        Check(accepted.Result.Span.SequenceEqual(c.Payload.Span)&&accepted.Metered==10,"Receipt retains exact accepted digest, not financial credit.");
        Console.WriteLine("Mesh delta and Lotus work binary record checks passed.");

        var p=new SurfaceTextPacket(SurfaceWire.Observe,1,0,0,120,26,320,0,0,"ja","こんにちは。");
        byte[] original=SurfaceWire.EncodeText(p);
        var observation=CaptureRecord.Encode(Guid.NewGuid(),Guid.NewGuid(),now,123,original);
        var retained=CaptureRecord.Open(observation);
        Check(retained.Payload.Span.SequenceEqual(original)&&SurfaceWire.DecodeText(retained.Payload.Span)==p,"Capture keeps exact production packet.");
        observation[^1]^=1;Reject(()=>CaptureRecord.Open(observation));
        Reject(()=>CaptureRecord.Encode(Guid.NewGuid(),Guid.NewGuid(),now,123,SurfaceWire.EncodeText(p with{Kind=SurfaceWire.Translated})));
        Console.WriteLine("Capture record exact payload and integrity checks passed.");
    }
}
