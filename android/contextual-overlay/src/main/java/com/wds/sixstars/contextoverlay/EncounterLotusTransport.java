package com.wds.sixstars.contextoverlay;

import android.content.Context;
import android.os.SystemClock;
import java.io.IOException;
import java.net.*;
import java.nio.charset.StandardCharsets;
import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;
import javax.net.ssl.SSLSocket;
import org.json.JSONObject;
import org.json.JSONArray;
import javax.crypto.Mac;
import javax.crypto.spec.SecretKeySpec;

/** Route a Lotus request over the already bound Encounter identity. A route
 * hint is never a credential: the existing REP/2 TLS transcript must prove
 * the saved peer key before any private Lotus data can be sent. */
final class EncounterLotusTransport {
    private EncounterLotusTransport(){}
    static final String PREFIX="ROOTS-LOTUS/1 ";
    private record Hint(String host,long at){}
    private static final ConcurrentHashMap<String,Hint> hints=new ConcurrentHashMap<>();
    static boolean bound(Context app,String id){
        return EncounterBindings.get(app).subscriptions().stream().anyMatch(p->!p.blocked()&&id.equals(p.binding().peer()));
    }
    static void observe(String id,InetAddress address){
        if(!EncounterBindings.digest(id)||!(address instanceof Inet4Address)||!address.isSiteLocalAddress())return;
        if(hints.size()>=64&&!hints.containsKey(id))hints.clear();
        hints.put(id,new Hint(address.getHostAddress(),SystemClock.elapsedRealtime()));
    }
    private static InetAddress discover(EncounterLanUpgrade.Route route,String id)throws Exception{
        byte[] address=route.local().getAddress(),broadcast=address.clone();
        for(int bit=route.prefix();bit<32;bit++)broadcast[bit/8]|=(byte)(1<<(7-bit%8));
        String nonce=UUID.randomUUID().toString().replace("-","");
        byte[] query=(PREFIX+nonce+" "+id).getBytes(StandardCharsets.US_ASCII);
        String expected=PREFIX+nonce+" "+id+" "+EncounterLanEndpoint.PORT;
        try(DatagramSocket socket=new DatagramSocket(null)){
            route.network().bindSocket(socket);socket.bind(new InetSocketAddress(route.local(),0));socket.setBroadcast(true);
            socket.send(new DatagramPacket(query,query.length,InetAddress.getByAddress(broadcast),EncounterLanEndpoint.PORT));
            long end=SystemClock.elapsedRealtime()+2500;
            while(SystemClock.elapsedRealtime()<end){
                socket.setSoTimeout((int)Math.max(1,end-SystemClock.elapsedRealtime()));
                byte[] data=new byte[160];DatagramPacket packet=new DatagramPacket(data,data.length);
                try{socket.receive(packet);}catch(SocketTimeoutException timeout){break;}
                if(packet.getPort()!=EncounterLanEndpoint.PORT||!expected.equals(new String(data,0,packet.getLength(),StandardCharsets.US_ASCII)))continue;
                InetAddress ip=packet.getAddress();
                try{return EncounterLanUpgrade.target(route,ip.getHostAddress());}catch(IOException ignored){}
            }
        }
        throw new IOException("The bound Axon is not answering Lotus control on this Wi-Fi. Update and restart its Roots host; check TCP/UDP 8235.");
    }
    static JSONObject call(Context app,String id,String op,JSONObject data)throws Exception{
        if(!bound(app,id))throw new IOException("This Encounter Axon is not bound or is blocked.");
        var route=EncounterLanUpgrade.wifi(app);
        if(route==null)throw new IOException("Connect to the bound leader's private Wi-Fi for Encounter Lotus control.");
        InetAddress address=null;
        Hint hint=hints.get(id);
        if(hint!=null&&SystemClock.elapsedRealtime()-hint.at()<120000){
            try{address=EncounterLanUpgrade.target(route,hint.host());}catch(IOException ignored){}
        }
        if(address!=null){
            try{return exchange(app,route,id,address,op,data);}
            catch(MeshConnectionDiagnostics.Failure failure){throw failure;}
            catch(IOException failure){hints.remove(id,hint);}
        }
        address=discover(route,id);
        JSONObject response=exchange(app,route,id,address,op,data);
        observe(id,address);return response;
    }
    private static JSONArray pairingProofs(Context app,String leader,String actor,String binding,String op)throws Exception{
        JSONArray result=new JSONArray();
        java.util.Set<String> keys=new java.util.LinkedHashSet<>();
        keys.add(OverlayTranslationKeyStore.read(app));keys.add(DesktopIntelligenceKeyStore.read(app));
        for(String saved:keys){
            if(saved==null||!saved.matches("[0-9a-fA-F]{64}:[0-9a-fA-F]{64}"))continue;
            String credential=saved.toLowerCase(java.util.Locale.ROOT);
            byte[] key=new byte[32];for(int i=0;i<32;i++)key[i]=(byte)Integer.parseInt(credential.substring(i*2,i*2+2),16);
            Mac mac=Mac.getInstance("HmacSHA256");mac.init(new SecretKeySpec(key,"HmacSHA256"));
            String message=credential.substring(65)+"\nroots.axon.paired-cognitive.v1\n"+leader+"\n"+actor+"\n"+binding+"\n"+op;
            result.put(TranslationRouteRecord.hex(mac.doFinal(message.getBytes(StandardCharsets.UTF_8))));
            java.util.Arrays.fill(key,(byte)0);
        }
        return result;
    }
    private static JSONObject exchange(Context app,EncounterLanUpgrade.Route route,String id,InetAddress address,String op,JSONObject data)throws Exception{
        if(!bound(app,id))throw new IOException("The Axon binding was removed or blocked.");
        try(Socket raw=route.network().getSocketFactory().createSocket()){
            raw.connect(new InetSocketAddress(address,EncounterLanEndpoint.PORT),2500);raw.setSoTimeout(8000);raw.setTcpNoDelay(true);
            try(SSLSocket tls=EncounterTls.client(raw)){
                tls.setSoTimeout(8000);
                var identity=EncounterService.identity();
                EncounterChannel channel=EncounterTls.authenticate(tls,identity,true,id);
                AxonPresence.observe(id);
                if(!bound(app,id)||!route.equals(EncounterLanUpgrade.wifi(app)))throw new IOException("The bound Axon route changed.");
                JSONObject message=new JSONObject().put("version",1).put("op",op).put("data",data)
                    .put("pairing_proofs",pairingProofs(app,id,EncounterChannel.identityId(identity.getPublic()),channel.channelBinding,op));
                channel.send(message.toString().getBytes(StandardCharsets.UTF_8));
                JSONObject reply=new JSONObject(new String(channel.receive(),StandardCharsets.UTF_8));
                if(!bound(app,id))throw new IOException("The Axon binding was removed or blocked.");
                if(reply.optInt("version")!=1)throw new IOException("The leader returned an unsupported Lotus protocol.");
                if(reply.has("error"))throw MeshConnectionDiagnostics.protocolFailure(reply.optString("error"));
                if(!op.equals(reply.optString("op"))||!reply.optBoolean("session"))throw new IOException("Lotus response correlation failed.");
                return reply.getJSONObject("data");
            }
        }
    }
}
