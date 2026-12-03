package com.wds.sixstars.contextoverlay;

import android.content.Context;
import java.io.IOException;
import java.util.List;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.UUID;
import org.json.JSONObject;
import org.json.JSONArray;

/** Native model state stays on the intelligence workers. */
final class CognitiveLotusClient {
    private final Context app;
    CognitiveLotusClient(Context context){app=context.getApplicationContext();}
    static String id(){return UUID.randomUUID().toString();}
    static String primary(String address){
        if(address==null||!address.matches("root://id/[0-9a-f]{64}/lotus/[0-9a-f]{32}"))
            throw new IllegalArgumentException("Enter a complete Lotus address.");
        String[] fields=address.substring("root://id/".length()).split("/");
        if(fields[0].matches("0{64}")||fields[2].matches("0{32}"))
            throw new IllegalArgumentException("Invalid Lotus identity.");
        return fields[0];
    }
    record BoundAxon(String pin,String label,boolean encounter){}
    List<BoundAxon> peers(){
        var registry=AxonRegistry.load(app);
        var result=new LinkedHashMap<String,BoundAxon>();
        // The same nonblocked subscriptions and names as the Roots home
        // screen. Connected Encounter Axons precede offline ones.
        for(var p:registry.entries())if(!p.blocked()&&p.transport().equals("Bluetooth")){
            result.put(p.id(),new BoundAxon(p.id(),p.label()+" · "+(p.connected()?"Connected":"Bound / offline"),true));
        }
        // Legacy explicit invitations still work, but their absence is not
        // a failure and never hides a valid Encounter binding.
        try{
            var access=MeshPeerAccess.resolve(app,"",true);
            if(access.ready())for(var p:access.peers())result.putIfAbsent(p.pin(),
                new BoundAxon(p.pin(),"Axon "+p.pin().substring(0,12)+" · Private LAN",false));
        }catch(Exception ignored){}
        return new ArrayList<>(result.values());
    }
    private boolean encounter(String pin){return EncounterLotusTransport.bound(app,pin);}
    private String ownIdentity(String leader)throws Exception{
        return encounter(leader)?EncounterChannel.identityId(EncounterService.identity().getPublic()):
            MeshTlsIdentity.fingerprint(MeshTlsIdentity.loadOrCreate(app));
    }
    private JSONObject call(String pin,String op,JSONObject input)throws Exception{
        String operation="lotus.cognitive."+op+".v1";
        if(encounter(pin))return EncounterLotusTransport.call(app,pin,operation,input);
        return MeshPeer.get(app).cognitive(pin,operation,input);
    }
    JSONObject catalog(String pin,int after)throws Exception{
        JSONObject result=call(pin,"catalog",new JSONObject().put("after",after));
        if(!pin.equals(result.getString("primary"))||result.getJSONArray("items").length()>24)
            throw new IOException("Lotus catalog identity mismatch.");
        return result;
    }
    JSONObject create(String pin,String id,String title,String objective,String worker)throws Exception{
        return create(pin,id,title,objective,worker,List.of());
    }
    JSONObject create(String pin,String id,String title,String objective,String worker,List<String> participants)throws Exception{
        return create(pin,id,title,objective,worker,participants,null,null);
    }
    JSONObject create(String pin,String id,String title,String objective,String worker,List<String> participants,String modelId,String knowledgeTopic)throws Exception{
        JSONObject request=new JSONObject().put("id",id).put("title",title).put("objective",objective)
            .put("worker",worker==null?JSONObject.NULL:worker).put("participants",new JSONArray(participants))
            .put("modelId",modelId==null?JSONObject.NULL:modelId).put("knowledgeTopic",knowledgeTopic==null?JSONObject.NULL:knowledgeTopic);
        JSONObject response=call(pin,"create",request);
        JSONObject info=response.getJSONObject("info");
        String address=info.getString("address");
        if(!pin.equals(primary(address))||!address.endsWith("/"+id.replace("-",""))||
            !title.equals(info.getString("title"))||!objective.equals(info.getString("objective"))||
            !ownIdentity(pin).equals(info.getString("creator"))||
            !(worker==null?info.isNull("worker"):worker.equals(info.optString("worker")))||
            !(modelId==null?info.isNull("modelId"):modelId.equals(info.optString("modelId")))||
            !(knowledgeTopic==null?info.isNull("knowledgeTopic"):knowledgeTopic.equals(info.optString("knowledgeTopic"))))
            throw new IOException("Lotus creation receipt mismatch.");
        JSONArray members=info.getJSONArray("members");
        java.util.Set<String> actual=new java.util.HashSet<>();
        for(int i=0;i<members.length();i++)actual.add(members.getString(i));
        if(!actual.containsAll(participants))throw new IOException("Lotus participant receipt mismatch.");
        return response;
    }
    JSONObject join(String address,String requestId,List<String> nodes)throws Exception{
        JSONObject receipt=call(primary(address),"join",new JSONObject().put("address",address).put("requestId",requestId).put("nodes",new JSONArray(nodes)));
        if(!address.equals(receipt.getString("address"))||!List.of("Pending","Approved","Declined").contains(receipt.getString("status")))
            throw new IOException("Lotus join receipt mismatch.");
        UUID.fromString(receipt.getString("requestId"));return receipt;
    }
    JSONObject decide(String address,String requestId,boolean approve)throws Exception{
        JSONObject receipt=call(primary(address),"join-decision",new JSONObject().put("address",address).put("requestId",requestId).put("approve",approve));
        if(!address.equals(receipt.getString("address"))||!requestId.equals(receipt.getString("requestId"))||!List.of("Approved","Declined").contains(receipt.getString("status")))
            throw new IOException("Lotus membership receipt mismatch.");
        return receipt;
    }
    JSONObject open(String address,int after)throws Exception{
        JSONObject result=call(primary(address),"open",new JSONObject().put("address",address).put("after",after));
        JSONObject info=result.getJSONObject("summary").getJSONObject("info");
        JSONArray events=result.getJSONArray("events");
        if(!address.equals(info.getString("address"))||!primary(address).equals(info.getString("primary"))||events.length()>2)
            throw new IOException("Lotus stream identity mismatch.");
        for(int i=0;i<events.length();i++)if(events.getJSONObject(i).getInt("sequence")!=after+i+1)
            throw new IOException("Lotus stream sequence mismatch.");
        return result;
    }
    void instruct(String address,String id,String text)throws Exception{
        JSONObject result=call(primary(address),"instruction",new JSONObject().put("address",address).put("requestId",id).put("text",text));
        if(!"Instruction".equals(result.getString("kind"))||!id.equals(result.getString("requestId"))||
            !text.equals(result.getString("text"))||!ownIdentity(primary(address)).equals(result.getString("actor")))
            throw new IOException("Lotus instruction receipt mismatch.");
    }
}
