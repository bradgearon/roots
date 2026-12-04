package com.wds.sixstars.contextoverlay;

/** Tail-follow intent is independent of layout changes and the native scroller. */
final class LotusTailFollow {
    private boolean following=true, touching, moving, pending;

    void reset(){following=true;touching=false;moving=false;pending=true;}
    void contentChanged(){if(following)pending=true;}
    void touchStarted(){touching=true;moving=true;}
    void touchEnded(){touching=false;moving=true;}
    void motionStarted(){moving=true;}
    void scrolled(boolean nearBottom){
        following=nearBottom;
        pending=nearBottom;
        moving=true;
    }
    void motionSettled(){moving=false;}
    boolean shouldFollow(boolean selectingText){
        return following&&pending&&!touching&&!moving&&!selectingText;
    }
    void followed(){pending=false;}
}
