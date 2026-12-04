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
    static boolean bound(Context app,String id){return AxonLanRoutes.bound(app,id);}
    static JSONObject call(Context app,String id,String op,JSONObject data)throws Exception{
        if(!bound(app,id))throw new IOException("This Encounter Axon is not bound or is blocked.");
        var route=EncounterLanUpgrade.wifi(app);
        if(route==null)throw new IOException("No private Wi-Fi route to this bound Axon.");
        InetAddress cached=AxonLanRoutes.cached(app,route,id);
        Exception last=null;
        if(cached!=null){
            try{return exchange(app,route,id,cached,op,data);}
            catch(MeshConnectionDiagnostics.Failure failure){throw failure;}
            catch(RequestDispatched failure){throw failure;}
            catch(Exception failure){last=failure;}
        }
        InetAddress address;
        try{address=AxonLanRoutes.discover(route,id);}
        catch(IOException unavailable){
            if(last!=null)throw new IOException("Bound Axon route known, but authenticated control is unavailable ("+last.getClass().getSimpleName()+"). Tree exchange may still be active.",last);
            throw unavailable;
        }
        if(cached!=null&&address.equals(cached)&&last!=null)
            throw new IOException("Bound Axon discovered, but its control session failed ("+last.getClass().getSimpleName()+").",last);
        return exchange(app,route,id,address,op,data);
    }
    static final class RequestDispatched extends IOException{
        RequestDispatched(Exception cause){super("Axon request was sent but its reply was interrupted. Retry the same operation.",cause);}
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
    static JSONObject message(Context app,String id,String own,String binding,String op,JSONObject data)throws Exception{
        JSONObject message=new JSONObject().put("version",1).put("op",op).put("data",data);
        if(op.startsWith("lotus.cognitive.")||op.equals("lotus.expression.compose.v1"))message.put("pairing_proofs",pairingProofs(app,id,own,binding,op));
        return message;
    }
    static JSONObject response(String op,JSONObject reply)throws Exception{
        if(reply.optInt("version")!=1)throw new IOException("The leader returned an unsupported Axon protocol.");
        if(reply.has("error"))throw MeshConnectionDiagnostics.protocolFailure(reply.optString("error"));
        if(!op.equals(reply.optString("op"))||!reply.optBoolean("session"))throw new IOException("Axon response correlation failed.");
        return reply.getJSONObject("data");
    }
    private static JSONObject exchange(Context app,EncounterLanUpgrade.Route route,String id,InetAddress address,String op,JSONObject data)throws Exception{
        if(!bound(app,id))throw new IOException("The Axon binding was removed or blocked.");
        try(Socket raw=route.network().getSocketFactory().createSocket()){
            raw.connect(new InetSocketAddress(address,EncounterLanEndpoint.PORT),2500);raw.setSoTimeout(8000);raw.setTcpNoDelay(true);
            try(SSLSocket tls=EncounterTls.client(raw)){
                tls.setSoTimeout(8000);
                var identity=EncounterService.identity();
                EncounterChannel channel=EncounterTls.authenticate(tls,identity,true,id);
                AxonLanRoutes.authenticated(app,id,address);
                if(!bound(app,id)||!route.equals(EncounterLanUpgrade.wifi(app)))throw new IOException("The bound Axon route changed.");
                JSONObject message=message(app,id,EncounterChannel.identityId(identity.getPublic()),channel.channelBinding,op,data);
                JSONObject reply;
                try{channel.send(message.toString().getBytes(StandardCharsets.UTF_8));
                    reply=new JSONObject(new String(channel.receive(),StandardCharsets.UTF_8));}
                catch(Exception e){throw new RequestDispatched(e);}
                AxonLanRoutes.authenticated(app,id,address);
                if(!bound(app,id))throw new IOException("The Axon binding was removed or blocked.");
                try{return response(op,reply);}
                catch(MeshConnectionDiagnostics.Failure e){throw e;}
                catch(Exception e){throw new RequestDispatched(e);}
            }
        }
    }
}
