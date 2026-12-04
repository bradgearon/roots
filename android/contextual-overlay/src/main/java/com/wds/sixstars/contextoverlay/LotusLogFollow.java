package com.wds.sixstars.contextoverlay;

/** Follow intent stays independent of native list layout and gesture state. */
final class LotusLogFollow {
    private boolean following=true, touching, scrolling, reading;

    void reset(){following=true;touching=false;scrolling=false;reading=false;}
    void touch(boolean active){touching=active;}
    void scroll(boolean active){scrolling=active;}
    void read(boolean active){reading=active;}
    void userViewport(boolean nearEnd){following=nearEnd;}
    void latest(){following=true;}
    boolean follows(){return following;}
    boolean scrolling(){return scrolling;}
    boolean canPublish(){return !touching&&!scrolling&&!reading;}
}
