package com.wds.sixstars.contextoverlay;

import android.content.Context;
import android.os.SystemClock;
import java.io.IOException;
import java.util.List;
import java.util.UUID;
import org.json.JSONArray;
import org.json.JSONObject;

/** Only grant IDs cross this authenticated control plane, never paths. */
final class DevelopmentLotusClient {
    private static final String PREFIX="lotus.cognitive.development.";
    private static final List<String> OPERATIONS=List.of("catalog","start","status","resume","cancel");
    private final AxonDeviceService devices;
    DevelopmentLotusClient(Context context){devices=new AxonDeviceService(context);}
    static boolean operationAllowed(String op){
        return op!=null&&OPERATIONS.stream().anyMatch(x->(PREFIX+x+".v1").equals(op));
    }
    List<AxonDeviceService.Peer> peers(){return devices.peers();}
    private JSONObject call(String peer,String op,JSONObject data)throws Exception{
        String operation=PREFIX+op+".v1";
        if(!operationAllowed(operation))throw new IOException("Unsupported development operation.");
        return devices.request(AxonDeviceService.Desire.to(AxonDeviceService.Capability.COGNITIVE,
            peer,operation,SystemClock.elapsedRealtime()+65_000),data);
    }
    JSONObject catalog(String peer)throws Exception{
        JSONObject r=call(peer,"catalog",new JSONObject());
        JSONArray grants=r.getJSONArray("grants"),runs=r.getJSONArray("runs");
        if(grants.length()>32||runs.length()>32)throw new IOException("Development catalog bounds.");
        for(int i=0;i<grants.length();i++)UUID.fromString(grants.getJSONObject(i).getString("id"));
        for(int i=0;i<runs.length();i++)validate(runs.getJSONObject(i),null);
        return r;
    }
    JSONObject start(String peer,String grant,String run,String objective)throws Exception{
        UUID.fromString(grant);UUID.fromString(run);
        JSONObject r=call(peer,"start",new JSONObject().put("grant",grant).put("run",run).put("objective",objective));
        validate(r,run);
        if(!grant.equals(r.getString("grant")))throw new IOException("Development grant correlation.");
        return r;
    }
    JSONObject job(String peer,String operation,String run)throws Exception{
        UUID.fromString(run);
        if(!List.of("status","resume","cancel").contains(operation))throw new IOException("Invalid job operation.");
        JSONObject r=call(peer,operation,new JSONObject().put("run",run));validate(r,run);return r;
    }
    private static void validate(JSONObject r,String run)throws Exception{
        String actual=r.getString("run");UUID.fromString(actual);UUID.fromString(r.getString("grant"));
        if(run!=null&&!run.equals(actual))throw new IOException("Development job correlation.");
        if(r.getJSONArray("operations").length()>5||r.getJSONArray("completed").length()>5||
            r.getInt("changes")<0||r.getInt("changes")>2048||
            !List.of("Queued","Running","Completed","Failed","Interrupted").contains(r.getString("status")))
            throw new IOException("Invalid development job projection.");
    }
}
