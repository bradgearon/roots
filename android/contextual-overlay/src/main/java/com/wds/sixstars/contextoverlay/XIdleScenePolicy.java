package com.wds.sixstars.contextoverlay;

/** An idle heartbeat is not evidence of scroll, reflow or navigation.
 * Keep the last measured scene; a real X event can invalidate it. */
final class XIdleScenePolicy {
    private XIdleScenePolicy(){}
    static boolean refreshCache(boolean dirty,long lastRefresh,long now,long minimumInterval){
        return (dirty||lastRefresh<0)&&(lastRefresh<0||now-lastRefresh>=minimumInterval);
    }
    static boolean rescan(boolean dirty,boolean initial,boolean settingsChanged,boolean windowChanged,
                          long lastScene,long now,long minimumInterval){
        return (initial||settingsChanged||windowChanged||dirty)&&
            (lastScene<0||initial||settingsChanged||windowChanged||now-lastScene>=minimumInterval);
    }
    static boolean retainOnFailedScan(boolean verifiedSameWindow,boolean locked,boolean dirty,boolean moving,
                                      boolean privateScene){
        return verifiedSameWindow&&!locked&&!dirty&&!moving&&!privateScene;
    }
}
