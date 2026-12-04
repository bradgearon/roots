package com.wds.sixstars.contextoverlay;

import org.junit.Test;
import static org.junit.Assert.*;

public final class LotusLogFollowTest {
    @Test public void initialLogFollowsAndPublishes(){
        LotusLogFollow f=new LotusLogFollow();
        assertTrue(f.follows());assertTrue(f.canPublish());
    }
    @Test public void fingerAndMomentumBothSuspendAdapterChanges(){
        LotusLogFollow f=new LotusLogFollow();
        f.touch(true);assertFalse(f.canPublish());
        f.scroll(true);f.touch(false);assertFalse(f.canPublish());
        f.userViewport(false);f.scroll(false);
        assertTrue(f.canPublish());assertFalse(f.follows());
    }
    @Test public void readingOlderEntriesNeverResumesWithoutUserAction(){
        LotusLogFollow f=new LotusLogFollow();
        f.userViewport(false);
        for(int i=0;i<100;i++){assertTrue(f.canPublish());assertFalse(f.follows());}
        f.userViewport(true);assertTrue(f.follows());
        f.userViewport(false);f.latest();assertTrue(f.follows());
    }
    @Test public void tappingDoesNotChangeFollowIntent(){
        LotusLogFollow f=new LotusLogFollow();
        f.touch(true);f.touch(false);
        assertTrue(f.canPublish());assertTrue(f.follows());
        f.userViewport(false);f.touch(true);f.touch(false);
        assertFalse(f.follows());
    }
    @Test public void staticEntryReaderAndNewJournal(){
        LotusLogFollow f=new LotusLogFollow();
        f.read(true);assertFalse(f.canPublish());
        f.read(false);assertTrue(f.canPublish());
        f.userViewport(false);f.touch(true);f.scroll(true);f.read(true);
        f.reset();assertTrue(f.canPublish());assertTrue(f.follows());
    }
}
