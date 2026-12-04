package com.wds.sixstars.contextoverlay;

import org.junit.Test;
import static org.junit.Assert.*;

public final class LotusTailFollowTest {
    @Test public void followsInitialOutputAndContinuesAcrossAppends(){
        LotusTailFollow tail=new LotusTailFollow();
        tail.contentChanged();
        assertTrue(tail.shouldFollow(false));
        tail.followed();
        assertFalse(tail.shouldFollow(false));
        tail.contentChanged();
        assertTrue(tail.shouldFollow(false));
    }

    @Test public void pausesDuringTouchAndFlingThenFollowsOnlyAtTail(){
        LotusTailFollow tail=new LotusTailFollow();
        tail.touchStarted();
        tail.contentChanged();
        assertFalse(tail.shouldFollow(false));
        tail.touchEnded();
        tail.motionStarted();
        tail.scrolled(false);
        assertFalse(tail.shouldFollow(false));
        tail.motionSettled();
        tail.contentChanged();
        assertFalse(tail.shouldFollow(false));
        tail.scrolled(true);
        assertFalse(tail.shouldFollow(false));
        tail.motionSettled();
        assertTrue(tail.shouldFollow(false));
    }

    @Test public void touchWithoutScrollDefersOutputUntilRelease(){
        LotusTailFollow tail=new LotusTailFollow();
        tail.touchStarted();
        tail.contentChanged();
        tail.motionSettled();
        assertFalse(tail.shouldFollow(false));
        tail.touchEnded();
        tail.motionSettled();
        assertTrue(tail.shouldFollow(false));
    }

    @Test public void readingOlderOutputStaysDetachedAcrossManyAppends(){
        LotusTailFollow tail=new LotusTailFollow();
        tail.scrolled(false);
        tail.motionSettled();
        for(int i=0;i<100;i++){
            tail.contentChanged();
            assertFalse(tail.shouldFollow(false));
        }
        tail.reset();
        assertTrue(tail.shouldFollow(false));
    }

    @Test public void textSelectionDefersAnOtherwisePendingFollow(){
        LotusTailFollow tail=new LotusTailFollow();
        tail.contentChanged();
        assertFalse(tail.shouldFollow(true));
        assertTrue(tail.shouldFollow(false));
    }
}
