package com.wds.sixstars.contextoverlay;

import android.os.SystemClock;
import java.util.concurrent.ConcurrentHashMap;

/** In-process evidence of authenticated reachability, not a permanent
 * socket or a claim that a device can currently run inference. */
final class AxonPresence {
    private AxonPresence(){}
    static final long FRESH_MS=60_000;
    enum State { EXCHANGING, REACHABLE, NOT_RECENTLY_SEEN, BLOCKED }
    private static final ConcurrentHashMap<String,Long> seen=new ConcurrentHashMap<>();
    static void observe(String id){
        if(!MeshNetworkAccess.validHex(id))return;
        if(seen.size()>=1024&&!seen.containsKey(id))seen.entrySet().removeIf(e->SystemClock.elapsedRealtime()-e.getValue()>FRESH_MS);
        if(seen.size()<1024||seen.containsKey(id))seen.put(id,SystemClock.elapsedRealtime());
    }
    static void forget(String id){seen.remove(id);}
    static State evaluate(boolean blocked,boolean exchanging,long age){
        if(blocked)return State.BLOCKED;
        if(exchanging)return State.EXCHANGING;
        return age>=0&&age<=FRESH_MS?State.REACHABLE:State.NOT_RECENTLY_SEEN;
    }
    static State state(String id,boolean blocked){
        Long last=seen.get(id);
        return evaluate(blocked,id.equals(EncounterService.activePeer()),last==null?-1:SystemClock.elapsedRealtime()-last);
    }
    static boolean reachable(String id,boolean blocked){
        State s=state(id,blocked);return s==State.EXCHANGING||s==State.REACHABLE;
    }
    static String label(String id,boolean blocked){
        return switch(state(id,blocked)){
            case BLOCKED -> "Blocked";
            case EXCHANGING -> "Connected · exchanging";
            case REACHABLE -> "Connected · verified";
            case NOT_RECENTLY_SEEN -> "Bound · not recently seen";
        };
    }
}
