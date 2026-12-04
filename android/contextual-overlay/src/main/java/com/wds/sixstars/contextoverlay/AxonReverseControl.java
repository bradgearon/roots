package com.wds.sixstars.contextoverlay;

import android.content.Context;
import android.os.SystemClock;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.util.*;
import java.util.concurrent.*;
import org.json.*;

/** Reverse request delivery over an already authenticated, bound REP/2
 * session. This is a route adapter for the same device service, not a new
 * identity or permission. Each desire is delivered at most once by this
 * queue; the durable Lotus request ID handles an explicit retry. */
final class AxonReverseControl {
    private AxonReverseControl(){}
    static final String POLL="axon.control.poll.v1",RESULTS="axon.control.results.v1";
    private static final Object gate=new Object();
    private static final LinkedHashMap<UUID,Pending> pending=new LinkedHashMap<>();
    private static final int MAX_PENDING=24,MAX_BATCH=4;
    private static final class Pending{
        final AxonDeviceService.Desire desire;
        final JSONObject data;
        final CompletableFuture<JSONObject> reply=new CompletableFuture<>();
        boolean dispatched;
        Pending(AxonDeviceService.Desire desire,JSONObject data){this.desire=desire;this.data=data;}
    }
    static JSONObject request(Context app,AxonDeviceService.Desire desire,JSONObject data)throws Exception{
        if(!AxonLanRoutes.bound(app,desire.target())||!EncounterSettings.eligible(app))
            throw new IOException("The bound Axon has no enabled reverse mesh route.");
        desire.validate();
        Pending entry=new Pending(desire,new JSONObject(data.toString()));
        synchronized(gate){
            if(pending.size()>=MAX_PENDING||pending.containsKey(desire.id()))throw new IOException("Axon control queue is full.");
            pending.put(desire.id(),entry);
        }
        try{
            EncounterSettings.startIfAllowed(app);
            JSONObject reply=entry.reply.get(Math.max(1,desire.deadline()-SystemClock.elapsedRealtime()),TimeUnit.MILLISECONDS);
            if(!AxonLanRoutes.bound(app,desire.target()))throw new IOException("Axon binding withdrawn.");
            return EncounterLotusTransport.response(desire.operation(),reply);
        }catch(TimeoutException timeout){
            synchronized(gate){
                throw new IOException(entry.dispatched?"The Axon received the request but its reply timed out. Retry the same Lotus operation.":
                    "Waiting for the bound Axon's authenticated return route. The desktop has not polled this device yet.");
            }
        }catch(ExecutionException e){
            if(e.getCause() instanceof Exception failure)throw failure;
            throw new IOException("Axon return route failed.",e);
        }finally{synchronized(gate){pending.remove(desire.id());}}
    }
    static boolean serve(Context app,EncounterChannel channel,JSONObject poll,boolean active)throws Exception{
        String peer=channel.peerId;
        String nonce=poll.optString("nonce","");
        if(!active||!channel.overTls()||!POLL.equals(poll.optString("op"))||poll.optInt("version")!=1||
            !nonce.matches("[0-9a-f]{32}")||!AxonLanRoutes.bound(app,peer))return false;
        AxonPresence.observe(peer);
        List<Pending> batch=new ArrayList<>();
        synchronized(gate){
            for(Pending entry:pending.values()){
                if(batch.size()>=MAX_BATCH)break;
                if(!entry.dispatched&&peer.equals(entry.desire.target())&&entry.desire.deadline()>SystemClock.elapsedRealtime()){
                    entry.dispatched=true;batch.add(entry);
                }
            }
        }
        try{
            JSONArray requests=new JSONArray();
            String own=EncounterChannel.identityId(EncounterService.identity().getPublic());
            for(Pending entry:batch){
                JSONObject request=EncounterLotusTransport.message(app,peer,own,channel.channelBinding,
                    entry.desire.operation(),entry.data);
                requests.put(new JSONObject().put("id",entry.desire.id().toString()).put("request",request));
            }
            channel.send(new JSONObject().put("version",1).put("op",POLL).put("nonce",nonce)
                .put("requests",requests).toString().getBytes(StandardCharsets.UTF_8));
            JSONObject response=new JSONObject(new String(channel.receive(),StandardCharsets.UTF_8));
            JSONArray rows=response.optJSONArray("results");
            if(response.optInt("version")!=1||!RESULTS.equals(response.optString("op"))||!nonce.equals(response.optString("nonce"))||
                rows==null||rows.length()!=batch.size()||!AxonLanRoutes.bound(app,peer))
                throw new IOException("Axon reverse response correlation failed.");
            List<JSONObject> replies=new ArrayList<>();
            for(int i=0;i<batch.size();i++){
                JSONObject row=rows.getJSONObject(i);
                if(!batch.get(i).desire.id().toString().equals(row.getString("id")))throw new IOException("Wrong Axon reverse response.");
                replies.add(row.getJSONObject("response"));
            }
            for(int i=0;i<batch.size();i++)batch.get(i).reply.complete(replies.get(i));
            AxonPresence.observe(peer);return true;
        }catch(Exception e){
            for(Pending entry:batch)entry.reply.completeExceptionally(new IOException("Authenticated Axon return route interrupted after dispatch.",e));
            throw e;
        }
    }
}
