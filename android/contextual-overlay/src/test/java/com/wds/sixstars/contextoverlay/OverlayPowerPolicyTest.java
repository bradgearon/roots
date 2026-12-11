package com.wds.sixstars.contextoverlay;

import org.junit.Test;
import static org.junit.Assert.*;

public class OverlayPowerPolicyTest {
    @Test public void translationWaitsForActualScrollToSettle(){
        assertTrue(OverlayPowerPolicy.settled(-1,0));
        assertFalse(OverlayPowerPolicy.settled(1000,1000));
        assertFalse(OverlayPowerPolicy.settled(1000,1449));
        assertTrue(OverlayPowerPolicy.settled(1000,1450));
        assertFalse(OverlayPowerPolicy.settled(1500,1499));
    }
    @Test public void captureIsSampledNotPerFrame(){
        assertTrue(OverlayPowerPolicy.captureDue(-1,0));
        assertFalse(OverlayPowerPolicy.captureDue(1000,1999));
        assertTrue(OverlayPowerPolicy.captureDue(1000,2000));
    }
}
