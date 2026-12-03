package com.wds.sixstars.contextoverlay;

import org.junit.Test;
import static org.junit.Assert.*;

public class CognitiveLotusAddressTest {
    @Test public void presenceDoesNotBecomeOfflineWhenAnExchangeEnds(){
        assertEquals(AxonPresence.State.EXCHANGING,AxonPresence.evaluate(false,true,0));
        assertEquals(AxonPresence.State.REACHABLE,AxonPresence.evaluate(false,false,0));
        assertEquals(AxonPresence.State.REACHABLE,AxonPresence.evaluate(false,false,AxonPresence.FRESH_MS));
        assertEquals(AxonPresence.State.NOT_RECENTLY_SEEN,AxonPresence.evaluate(false,false,AxonPresence.FRESH_MS+1));
        assertEquals(AxonPresence.State.NOT_RECENTLY_SEEN,AxonPresence.evaluate(false,false,-1));
        assertEquals(AxonPresence.State.BLOCKED,AxonPresence.evaluate(true,true,0));
    }
    @Test public void routesByStablePrimaryNotLocator(){
        String pin="a".repeat(64);
        assertEquals(pin,CognitiveLotusClient.primary("root://id/"+pin+"/lotus/"+"b".repeat(32)));
    }
    @Test public void rejectsUntrustedLocatorAndNoncanonicalIds(){
        for(String value:new String[]{"https://localhost/lotus/1","root://id/"+"a".repeat(64)+"/lotus/"+"b".repeat(32)+"/extra",
            "root://id/"+"0".repeat(64)+"/lotus/"+"b".repeat(32),"root://id/"+"a".repeat(64)+"/lotus/"+"0".repeat(32)}){
            try{CognitiveLotusClient.primary(value);fail("Accepted invalid address");}catch(IllegalArgumentException expected){}
        }
    }
}
