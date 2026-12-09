package com.wds.sixstars.contextoverlay;
import org.junit.Test;
import static org.junit.Assert.*;
import java.util.*;
public class SpatialFeedSpaceTest {
 @Test public void fullScreensUseOnlyMatchingChronologicalRecords(){
   var index=SpatialFeedSpace.Index.build();var id=SpatialSampleStore.identity(0);
   for(int axis:new int[]{1,2})for(int direction:new int[]{-1,1}){
     var t=SpatialFeedSpace.target(index,SpatialFeedSpace.ROOT,id,axis,direction,Collections.emptyList());
     assertNotNull(t);var s=index.get(t.state().key());assertTrue(s.size()>30);
     int last=-1;for(int p=0;p<s.size();p++){int n=s.idAt(p);assertTrue(n>last);last=n;var x=SpatialSampleStore.identity(n);
       String value=s.key.value();switch(s.key.kind()){
         case SpatialFeedSpace.AUTHOR -> assertEquals(value,x.handle());
         case SpatialFeedSpace.COMMUNITY -> assertEquals(value,x.community());
         case SpatialFeedSpace.TOPIC -> assertEquals(value,x.topic());
         case SpatialFeedSpace.CONCEPT -> assertEquals(value,x.bridge());
         default -> fail();
       }
     }
     assertEquals(s.idAt(0),s.page(0).get(0).id());
     var previous=new SpatialFeedSpace.State(SpatialFeedSpace.ROOT,42,-17);
     var back=SpatialFeedSpace.target(index,s.key,id,axis,-direction,Collections.singletonList(new SpatialFeedSpace.Trail(previous,axis,direction)));
     assertTrue(back.returning());assertEquals(previous,back.state());
   }
 }
 @Test public void leftPeelExposesBeginningAndReversesWithoutSnap(){
   int width=400;float p=SpatialFeedSpace.advance(0,-90,-1,width);
   assertEquals(90,p,0);assertTrue(SpatialFeedSpace.revealed(0,p,width,-1));assertFalse(SpatialFeedSpace.revealed(100,p,width,-1));
   p=SpatialFeedSpace.advance(p,40,-1,width);assertEquals(50,p,0);
   assertEquals(400,SpatialFeedSpace.advance(p,-700,-1,width),0);
   assertEquals(0,SpatialFeedSpace.advance(p,100,-1,width),0);
 }
 @Test public void rightPeelBeginsAtRightBoundary(){
   assertFalse(SpatialFeedSpace.revealed(299,100,400,1));assertTrue(SpatialFeedSpace.revealed(300,100,400,1));
 }
}
