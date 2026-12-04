package com.wds.sixstars.contextoverlay;

import android.content.Context;
import android.os.SystemClock;
import java.io.IOException;
import java.net.*;
import java.nio.charset.StandardCharsets;
import java.util.*;
import java.util.concurrent.ConcurrentHashMap;

/** Shared LAN resolution for bound Axons. A cached address is a locator,
 * never a credential. Every caller must prove the expected REP identity. */
final class AxonLanRoutes {
    private AxonLanRoutes(){}
    static final String PREFIX="ROOTS-AXON/1 ";
    static final String LEGACY_PREFIX="ROOTS-LOTUS/1 ";
    private static final String STORE="roots_axon_lan_routes";
    private static final long MAX_AGE=30L*24*60*60*1000;
    private static final ConcurrentHashMap<String,String> transientHints=new ConcurrentHashMap<>();
    static boolean bound(Context app,String id){
        return EncounterBindings.get(app).subscriptions().stream()
            .anyMatch(p->!p.blocked()&&id.equals(p.binding().peer()));
    }
    static void authenticated(Context app,String id,InetAddress address){
        if(!EncounterBindings.digest(id)||!(address instanceof Inet4Address)||!address.isSiteLocalAddress()||
            EncounterBindings.get(app).blocked(id))return;
        AxonPresence.observe(id);
        String host=address.getHostAddress();
        if(transientHints.size()>=128&&!transientHints.containsKey(id))transientHints.clear();
        transientHints.put(id,host);
        // New peers may finish their first bind after the TLS handshake.
        // The exchange-completion hook calls this again after binding.
        if(bound(app,id)){
            var prefs=app.getSharedPreferences(STORE,Context.MODE_PRIVATE);
            String previous=prefs.getString(id,"");
            long now=System.currentTimeMillis();
            if(!previous.startsWith(host+"|")||now-parseTime(previous)>60_000)
                prefs.edit().putString(id,host+"|"+now).apply();
        }
    }
    private static long parseTime(String value){
        try{return Long.parseLong(value.substring(value.indexOf('|')+1));}catch(Exception e){return 0;}
    }
    static void forget(Context app,String id){
        transientHints.remove(id);
        app.getSharedPreferences(STORE,Context.MODE_PRIVATE).edit().remove(id).apply();
    }
    static InetAddress cached(Context app,EncounterLanUpgrade.Route route,String id){
        if(!bound(app,id))return null;
        String host=transientHints.get(id);
        if(host==null){
            String saved=app.getSharedPreferences(STORE,Context.MODE_PRIVATE).getString(id,"");
            long age=System.currentTimeMillis()-parseTime(saved);
            int delimiter=saved.indexOf('|');
            if(delimiter>0&&age>=0&&age<=MAX_AGE)host=saved.substring(0,delimiter);
        }
        try{return EncounterLanUpgrade.target(route,host);}catch(IOException e){return null;}
    }
    static InetAddress discover(EncounterLanUpgrade.Route route,String id)throws Exception{
        byte[] address=route.local().getAddress(),broadcast=address.clone();
        for(int bit=route.prefix();bit<32;bit++)broadcast[bit/8]|=(byte)(1<<(7-bit%8));
        String nonce=UUID.randomUUID().toString().replace("-","");
        InetAddress destination=InetAddress.getByAddress(broadcast);
        try(DatagramSocket socket=new DatagramSocket(null)){
            route.network().bindSocket(socket);socket.bind(new InetSocketAddress(route.local(),0));socket.setBroadcast(true);
            // First use the general Axon query; also accept the earlier Lotus
            // reply during rolling upgrades. No subnet scan or public lookup.
            for(String prefix:List.of(PREFIX,LEGACY_PREFIX)){
                byte[] query=(prefix+nonce+" "+id).getBytes(StandardCharsets.US_ASCII);
                socket.send(new DatagramPacket(query,query.length,destination,EncounterLanEndpoint.PORT));
            }
            long end=SystemClock.elapsedRealtime()+2500;
            while(SystemClock.elapsedRealtime()<end){
                socket.setSoTimeout((int)Math.max(1,end-SystemClock.elapsedRealtime()));
                byte[] data=new byte[180];DatagramPacket packet=new DatagramPacket(data,data.length);
                try{socket.receive(packet);}catch(SocketTimeoutException timeout){break;}
                if(packet.getPort()!=EncounterLanEndpoint.PORT)continue;
                String reply=new String(data,0,packet.getLength(),StandardCharsets.US_ASCII);
                if(!reply.equals(PREFIX+nonce+" "+id+" "+EncounterLanEndpoint.PORT)&&
                    !reply.equals(LEGACY_PREFIX+nonce+" "+id+" "+EncounterLanEndpoint.PORT))continue;
                try{return EncounterLanUpgrade.target(route,packet.getAddress().getHostAddress());}catch(IOException ignored){}
            }
        }
        throw new IOException("No current LAN route for this bound Axon. The saved binding is retained.");
    }
}
