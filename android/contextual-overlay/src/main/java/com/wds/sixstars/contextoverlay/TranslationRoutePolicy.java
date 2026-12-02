package com.wds.sixstars.contextoverlay;

/** Route selection is independent of compute or capture authorization.
 * A remembered LAN stays preferred; cellular/other validated non-VPN
 * networks are eligible only after explicit external sharing consent. */
final class TranslationRoutePolicy {
    static final String DHT="root://paired/translation";
    static String choose(boolean wifi,boolean familiar,boolean internet,boolean external,
                         boolean routeAvailable,String lan){
        if(wifi&&familiar)return lan;
        if(internet&&external&&routeAvailable)return DHT;
        return "";
    }
    static boolean tunneled(String base){return DHT.equals(base);}
}
