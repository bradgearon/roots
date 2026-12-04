package com.wds.sixstars.contextoverlay;

import org.junit.Test;
import static org.junit.Assert.*;

public class DevelopmentLotusClientTest {
    @Test public void onlyGrantScopedRemoteControlsAllowed(){
        for(String op:new String[]{"catalog","start","status","resume","cancel"})
            assertTrue(DevelopmentLotusClient.operationAllowed("lotus.cognitive.development."+op+".v1"));
        for(String op:new String[]{"apply","grants","workspace","file","exec","shell","apply-preview"})
            assertFalse(DevelopmentLotusClient.operationAllowed("lotus.cognitive.development."+op+".v1"));
        assertFalse(DevelopmentLotusClient.operationAllowed("lotus.cognitive.development.start.v2"));
        assertFalse(DevelopmentLotusClient.operationAllowed(null));
    }
}
