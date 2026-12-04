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
    private final AxonDeviceService devices;
    final CognitiveLotusIndex index;
    CognitiveLotusClient(Context context){devices=new AxonDeviceService(context);index=new CognitiveLotusIndex(context);}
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
        List<BoundAxon> peers=new ArrayList<>();
        for(var p:devices.peers())peers.add(new BoundAxon(p.pin(),p.label(),p.encounter()));
        return peers;
    }
    String ownIdentity(String leader)throws Exception{return devices.ownIdentity(leader);}
    private JSONObject call(String pin,String op,JSONObject input)throws Exception{
        String operation="lotus.cognitive."+op+".v1";
        return devices.request(AxonDeviceService.Desire.to(AxonDeviceService.Capability.COGNITIVE,pin,operation,
            android.os.SystemClock.elapsedRealtime()+65_000),input);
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
        JSONObject request=new JSONObject().put("id",id).put("title",title).put("objective",objective)
            .put("worker",worker==null?JSONObject.NULL:worker).put("participants",new JSONArray(participants));
        JSONObject response=call(pin,"create",request);
        JSONObject info=response.getJSONObject("info");
        String address=info.getString("address");
        if(!pin.equals(primary(address))||!address.endsWith("/"+id.replace("-",""))||
            !title.equals(info.getString("title"))||!objective.equals(info.getString("objective"))||
            !ownIdentity(pin).equals(info.getString("creator"))||
            !(worker==null?info.isNull("worker"):worker.equals(info.optString("worker"))))
            throw new IOException("Lotus creation receipt mismatch.");
        JSONArray members=info.getJSONArray("members");
        java.util.Set<String> actual=new java.util.HashSet<>();
        for(int i=0;i<members.length();i++)actual.add(members.getString(i));
        if(!actual.containsAll(participants))throw new IOException("Lotus participant receipt mismatch.");
        index.remember(address,title,response.optString("status","Queued"));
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
        index.remember(address,info.getString("title"),result.getJSONObject("summary").getString("status"));
        return result;
    }
    void instruct(String address,String id,String text)throws Exception{
        JSONObject result=call(primary(address),"instruction",new JSONObject().put("address",address).put("requestId",id).put("text",text));
        if(!"Instruction".equals(result.getString("kind"))||!id.equals(result.getString("requestId"))||
            !text.equals(result.getString("text"))||!ownIdentity(primary(address)).equals(result.getString("actor")))
            throw new IOException("Lotus instruction receipt mismatch.");
    }
}
