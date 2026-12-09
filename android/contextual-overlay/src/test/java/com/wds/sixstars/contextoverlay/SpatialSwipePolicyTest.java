package com.wds.sixstars.contextoverlay;
import org.junit.Test;
import static org.junit.Assert.*;
public class SpatialSwipePolicyTest {
 @Test public void slopAndDiagonalsDoNotActivate(){assertEquals(0,SpatialSwipePolicy.axis(3,1,8));assertEquals(0,SpatialSwipePolicy.axis(20,20,8));}
 @Test public void bothHorizontalDirectionsActivate(){assertEquals(1,SpatialSwipePolicy.axis(24,4,8));assertEquals(1,SpatialSwipePolicy.axis(-24,4,8));}
 @Test public void verticalScrollingWins(){assertEquals(2,SpatialSwipePolicy.axis(4,24,8));assertEquals(2,SpatialSwipePolicy.axis(4,-24,8));}
}
