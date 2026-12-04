package com.wds.sixstars.contextoverlay;
import org.junit.Test;
import static org.junit.Assert.*;

public final class XEmotionPriorityTest {
    @Test public void prioritizesTheUpcomingEdge(){
        assertTrue(XEmotionPriority.before(700,880,5,100,240,1,1));
        assertFalse(XEmotionPriority.before(700,880,5,100,240,1,-1));
        assertTrue(XEmotionPriority.before(100,240,1,700,880,5,-1));
    }
    @Test public void equalPositionsUseStableOrder(){
        assertTrue(XEmotionPriority.before(100,240,1,100,240,2,1));
        assertFalse(XEmotionPriority.before(100,240,2,100,240,1,-1));
    }
}
