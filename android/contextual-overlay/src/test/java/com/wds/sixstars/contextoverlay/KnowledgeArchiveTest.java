package com.wds.sixstars.contextoverlay;

import java.util.*;
import org.junit.Test;
import static org.junit.Assert.*;

public class KnowledgeArchiveTest {
    @Test public void sharedBinaryArchiveFixtureAndManifest()throws Exception{
        MeshItem item=MeshItem.graphItem(new MeshItem.Graph("fragment","record.x.body","local:x:abc","ja",1000),"こんにちは。");
        byte[] raw=BinaryKnowledge.archive(List.of(BinaryKnowledge.row(item)),1);
        assertEquals("5242494e01000303010000008800000088000000010000008000000001000d000b00020012000000951967e11436834e2203eb075ca90513a6eecde0e1fe9a60b669e6610f557a899bfb5dba3ba59e02fe4731fd246e4edacc526721def7b24f7274fce66c28808de8030000000000007265636f72642e782e626f64796c6f63616c3a783a6162636a61e38193e38293e381abe381a1e381afe38082",MeshItem.hex(raw));
        assertEquals(item,BinaryKnowledge.readArchive(raw,List.of(item.id()),1).get(0));
        KnowledgeChunk.Packed packed=KnowledgeChunk.packBinary(List.of(item),65536,65536);
        assertEquals(item,KnowledgeChunk.unpack(packed.bytes(),packed.codec(),packed.sha(),packed.rawSize(),
            List.of(item.id()),1,65536,65536,true).get(0));
        KnowledgeManifest manifest=new KnowledgeManifest(List.of(item.id()));
        List<KnowledgeManifest.Part> parts=BinaryKnowledge.readManifest(BinaryKnowledge.manifest(manifest));
        for(int i=0;i<64;i++)assertEquals(manifest.part(i),parts.get(i));
        byte[] damaged=raw.clone();damaged[damaged.length-1]^=1;
        try{BinaryKnowledge.readArchive(damaged,List.of(item.id()),1);fail("Corrupt payload accepted");}
        catch(java.io.IOException|IllegalArgumentException expected){}
    }
    @Test public void archiveSizingStartsAt4096AndAdapts(){
        assertEquals(4096,ArchiveSizing.choose(4096,8000,16*1024*1024,8*1024*1024,0,0,0));
        assertEquals(800,ArchiveSizing.choose(4096,8000,16*1024*1024,8*1024*1024,10,400,100));
        assertEquals(8192,ArchiveSizing.choose(4096,8000,16*1024*1024,8*1024*1024,.1,100,20));
    }
    @Test public void requestIdsAreBinaryAndUnboundedByLegacyFrame()throws Exception{
        List<String> ids=new ArrayList<>();
        for(int i=0;i<4096;i++)ids.add(String.format(java.util.Locale.ROOT,"%064x",i));
        byte[] bytes=KnowledgeChunk.encodeIds(ids);
        assertEquals(131072,bytes.length);
        assertEquals(ids,KnowledgeChunk.decodeIds(bytes,4096));
    }
    @Test public void partitionsDoNotChangeWhenUnrelatedKnowledgeGrows()throws Exception{
        String first="0"+"0".repeat(63),second="f".repeat(64);
        KnowledgeManifest manifest=new KnowledgeManifest(Collections.singleton(first));
        KnowledgeManifest.Part old=manifest.part(0);
        manifest.add(second);
        assertEquals(old,manifest.part(0));
        assertEquals(1,manifest.part(63).count());
    }
}
