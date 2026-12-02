// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text;
using Wds.Roots.Api.Binary;
using Wds.Roots.Api.Lotus;

internal static class BinaryChecks
{
    static void Check(bool value,string reason){if(!value)throw new Exception("Binary: "+reason);}
    static void Reject(Action test)
    {
        try{test();}
        catch(Exception e) when(e is InvalidDataException or ArgumentException){return;}
        throw new Exception("Binary invalid input accepted.");
    }
    static byte[] Fixture(string name)=>Convert.FromHexString(File.ReadAllText(Path.Combine(AppContext.BaseDirectory,"fixtures",name+".hex")).Trim());
    public static void Run()
    {
        var id=new Guid("01020304-0506-0708-090a-0b0c0d0e0f10");
        byte[] raw=Enumerable.Repeat((byte)0x11,32).ToArray();
        byte[] did=Encoding.UTF8.GetBytes("did:example:alice");
        var entries=new MeshIdentity[]{new(1,raw),new(4,did)};
        var dictionaryBytes=MeshReferenceTable.Encode(id,7,entries);
        Check(dictionaryBytes.SequenceEqual(Fixture("mesh-dictionary")),"Independent dictionary vector.");
        var dictionary=MeshReferenceTable.Open(dictionaryBytes);
        Check(dictionary.DictionaryId==id&&dictionary.Revision==7&&dictionary.Count==2&&
            dictionary.Get(1).Bytes.SequenceEqual(raw)&&dictionary.Get(2).Scheme==4&&dictionary.Get(2).Bytes.SequenceEqual(did),
            "Typed references.");
        Check(dictionary.Find(1,raw)==1&&dictionary.Find(2,raw)==0&&dictionary.Find(4,did)==2,"Identity namespaces distinct.");
        var peerBytes=dictionary.EncodePeerSet([1,2]);
        Check(peerBytes.SequenceEqual(Fixture("mesh-peer-set")),"Independent peer set vector.");
        var set=dictionary.OpenPeerSet(peerBytes);
        Check(set.Count==2&&set[0]==1&&set[1]==2,"Packed references.");
        var wrong=MeshReferenceTable.Open(MeshReferenceTable.Encode(id,8,entries));
        Reject(()=>{_=wrong.OpenPeerSet(peerBytes).Count;});
        Reject(()=>dictionary.EncodePeerSet([2,1]));
        Reject(()=>dictionary.EncodePeerSet([3]));
        Reject(()=>MeshReferenceTable.Encode(id,7,[entries[0],entries[0]]));
        Reject(()=>MeshReferenceTable.Open(dictionaryBytes[..^1]));
        var unknown=(byte[])dictionaryBytes.Clone();unknown[48]=0xff;
        Reject(()=>MeshReferenceTable.Open(unknown));
        var invalidIndex=(byte[])peerBytes.Clone();invalidIndex[48]=0;
        Reject(()=>{_=dictionary.OpenPeerSet(invalidIndex).Count;});

        var records=new InventoryEntry[]{new(new string('2',64),"en","hello",5),new(new string('3',64),"jpn","日本",1000)};
        var inventory=KnowledgeInventory.Encode(records,3,true);
        Check(inventory.SequenceEqual(Fixture("knowledge-inventory")),"Independent inventory vector.");
        var page=KnowledgeInventory.Open(inventory);
        Check(page.Total==3&&page.Count==2&&page.More&&page.Entry(0)==records[0]&&page.Entry(1)==records[1],"Inventory roundtrip.");
        Check(page.Id(1).SequenceEqual(Enumerable.Repeat((byte)0x33,32).ToArray())&&page.Demand(1)==1000,"Direct numeric access.");
        Reject(()=>KnowledgeInventory.Open(inventory[..^1]));
        var badOffset=(byte[])inventory.Clone();badOffset[RootsBinaryFrame.HeaderSize+8+40]++;
        Reject(()=>KnowledgeInventory.Open(badOffset));
        var badUtf8=(byte[])inventory.Clone();badUtf8[^1]=0xff;
        Reject(()=>KnowledgeInventory.Open(badUtf8));
        Reject(()=>KnowledgeInventory.Encode([records[1],records[0]],2,false));
        Reject(()=>KnowledgeInventory.Encode([],0,true));
        Check(KnowledgeInventory.Open(KnowledgeInventory.Encode([],0,false)).Count==0,"Empty page.");

        // An optional extension can be skipped while preserving original bytes;
        // unknown critical fields and duplicate tags must never be acted upon.
        byte[] extended=new byte[inventory.Length+9];
        inventory.CopyTo(extended,0);
        BinaryPrimitives.WriteUInt32LittleEndian(extended.AsSpan(12),(uint)(extended.Length-20));
        BinaryPrimitives.WriteUInt16LittleEndian(extended.AsSpan(inventory.Length),7);
        BinaryPrimitives.WriteUInt32LittleEndian(extended.AsSpan(inventory.Length+4),1);
        extended[^1]=42;
        Check(KnowledgeInventory.Open(extended).Entry(1)==records[1],"Optional field compatibility.");
        extended[inventory.Length+2]=1;Reject(()=>KnowledgeInventory.Open(extended));

        using var key=ECDsa.Create(ECCurve.NamedCurves.nistP256);
        using var other=ECDsa.Create(ECCurve.NamedCurves.nistP256);
        const long now=2_000_000;
        string sender=new('a',64),recipient=new('b',64),nonce=new('c',64),digest=new('d',64);
        var status=new AstroPeerStatus(1,sender,recipient,nonce,now,now+30_000,LocalTranslationLotus.Capability,"test-model",digest,16,
            new AstroPerformance(1,20,100,10,200,now),false);
        var signed=AstroBinaryStatus.Encode(status,key);
        Check(signed.Length==20+208+10+64&&AstroBinaryStatus.Verify(signed,sender,recipient,nonce,key,now)==status,
            "Binary signed status roundtrip.");
        Check(AstroBinaryStatus.Verify(signed,sender,recipient,nonce,other,now)==null,"Wrong signing key.");
        Check(AstroBinaryStatus.Verify(signed,sender,recipient,new string('e',64),key,now)==null,"Wrong nonce.");
        Check(AstroBinaryStatus.Verify(signed,sender,recipient,nonce,key,now+30_000)==null,"Expiry.");
        var tampered=(byte[])signed.Clone();tampered[20+168]^=1;
        Check(AstroBinaryStatus.Verify(tampered,sender,recipient,nonce,key,now)==null,"Signed core tamper.");
        var legacy=AstroPeerReports.Sign(status,key);
        Check(AstroPeerReports.Verify(legacy,sender,recipient,nonce,key,now)==status,"Legacy negotiation path retained.");
        Console.WriteLine("Roots binary dictionary, inventory, signed status and malformed-frame checks passed.");
    }
}
