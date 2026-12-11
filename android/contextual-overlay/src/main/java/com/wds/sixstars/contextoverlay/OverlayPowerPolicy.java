package com.wds.sixstars.contextoverlay;

/** Pure timing decisions, independent of Android callbacks. */
final class OverlayPowerPolicy {
    private OverlayPowerPolicy(){}
    static boolean settled(long lastScroll,long now){
        return lastScroll<0||now>=lastScroll&&now-lastScroll>=TranslationDemand.MOTION_IDLE_MS;
    }
    static boolean captureDue(long lastCapture,long now){
        return lastCapture<0||now>=lastCapture&&now-lastCapture>=1000L;
    }
}
