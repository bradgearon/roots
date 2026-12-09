package com.wds.sixstars.contextoverlay;
import org.junit.Test;
import static org.junit.Assert.*;
import java.util.*;
public class SpatialSampleStoreTest {
 @Test public void randomAccessIsStableAndPaged(){
   assertEquals(SpatialSampleStore.get(93),SpatialSampleStore.get(93));
   assertEquals(SpatialSampleStore.get(93),SpatialSampleStore.page(3).get(3));
   assertEquals(30,SpatialSampleStore.page(0).size());
   assertTrue(SpatialSampleStore.page(800).isEmpty());
   assertTrue(SpatialSampleStore.get(0).observedMs()>SpatialSampleStore.get(1).observedMs());
 }
 @Test public void realRelationshipsWithinTheFictionalCorpus(){
   for(int id:new int[]{0,1,42,999,23999}){
     var p=SpatialSampleStore.get(id);var n=SpatialSampleStore.neighbors(p);
     assertFalse(n.community().isEmpty());assertFalse(n.content().isEmpty());
     assertTrue(n.community().size()<=20);assertTrue(n.content().size()<=20);
     for(var m:n.community()){assertNotEquals(id,m.post().id());assertTrue(p.handle().equals(m.post().handle())||p.community().equals(m.post().community()));}
     for(var m:n.content()){assertNotEquals(id,m.post().id());assertTrue(p.topic().equals(m.post().topic())||p.understanding().equals(m.post().understanding()));}
     assertEquals(n,SpatialSampleStore.neighbors(p));
   }
 }
 @Test public void diversityAndLocalization(){
   Set<String> authors=new HashSet<>(),topics=new HashSet<>(),bodies=new HashSet<>();int translations=0;
   for(int i=0;i<1000;i++){var p=SpatialSampleStore.get(i);authors.add(p.handle());topics.add(p.topic());bodies.add(p.body());assertTrue(p.key().startsWith("sample:"));if(!p.localized().isEmpty())translations++;}
   assertEquals(30,authors.size());assertEquals(10,topics.size());assertTrue(bodies.size()>200);assertTrue(translations>0);
 }
}
