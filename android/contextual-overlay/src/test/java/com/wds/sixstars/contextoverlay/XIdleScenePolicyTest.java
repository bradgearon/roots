package com.wds.sixstars.contextoverlay;
import org.junit.Test;
import static org.junit.Assert.*;

public class XIdleScenePolicyTest {
    @Test public void idleHeartbeatsDoNotInvalidateOrRescan(){
        assertFalse(XIdleScenePolicy.refreshCache(false,100,100000,350));
        assertFalse(XIdleScenePolicy.rescan(false,false,false,false,100,100000,900));
    }
    @Test public void dirtyAndWindowChangesStillRefresh(){
        assertFalse(XIdleScenePolicy.refreshCache(true,100,200,350));
        assertTrue(XIdleScenePolicy.refreshCache(true,100,450,350));
        assertTrue(XIdleScenePolicy.refreshCache(false,-1,10,350));
        assertTrue(XIdleScenePolicy.rescan(true,false,false,false,100,1000,900));
        assertTrue(XIdleScenePolicy.rescan(false,false,false,true,100,101,900));
        assertTrue(XIdleScenePolicy.rescan(false,false,true,false,100,101,900));
    }
    @Test public void noStaleRetentionOnMotionNavigationOrPrivateScene(){
        assertTrue(XIdleScenePolicy.retainOnFailedScan(true,false,false,false,false));
        assertFalse(XIdleScenePolicy.retainOnFailedScan(false,false,false,false,false));
        assertFalse(XIdleScenePolicy.retainOnFailedScan(true,true,false,false,false));
        assertFalse(XIdleScenePolicy.retainOnFailedScan(true,false,true,false,false));
        assertFalse(XIdleScenePolicy.retainOnFailedScan(true,false,false,true,false));
        assertFalse(XIdleScenePolicy.retainOnFailedScan(true,false,false,false,true));
    }
}
