package com.wds.sixstars.contextoverlay;

import android.content.Context;
import android.os.SystemClock;
import java.io.IOException;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.UUID;
import org.json.JSONObject;

/** Shared device resolver. Feature clients name a bound identity and a
 * capability, not a socket or a choice of authentication protocol. */
final class AxonDeviceService {
    enum Capability { PRESENCE, KNOWLEDGE, COGNITIVE, TRANSLATION, NATIVE_STATE }
    record Desire(UUID id,Capability capability,String target,String operation,long deadline){
        static Desire to(Capability capability,String target,String operation,long deadline){
            return new Desire(UUID.randomUUID(),capability,target,operation,deadline);
        }
        void validate()throws IOException{
            if(id==null||!MeshNetworkAccess.validHex(target)||operation==null||operation.isBlank()||
                operation.length()>128||deadline<=SystemClock.elapsedRealtime())
                throw new IOException("Invalid or expired Axon desire.");
        }
    }
    record Peer(String pin,String label,boolean encounter){}
    private final Context app;
    AxonDeviceService(Context app){this.app=app.getApplicationContext();}
    List<Peer> peers(){
        var registry=AxonRegistry.load(app);
        var result=new LinkedHashMap<String,Peer>();
        for(var p:registry.entries())if(!p.blocked()&&p.transport().equals("Bluetooth"))
            result.put(p.id(),new Peer(p.id(),p.label()+" · "+AxonPresence.label(p.id(),false),true));
        try{
            var access=MeshPeerAccess.resolve(app,"",true);
            if(access.ready())for(var p:access.peers())result.putIfAbsent(p.pin(),
                new Peer(p.pin(),"Axon "+p.pin().substring(0,12)+" · "+AxonPresence.label(p.pin(),false),false));
        }catch(Exception ignored){}
        return new ArrayList<>(result.values());
    }
    private boolean encounter(String pin){return EncounterLotusTransport.bound(app,pin);}
    String ownIdentity(String peer)throws Exception{
        return encounter(peer)?EncounterChannel.identityId(EncounterService.identity().getPublic()):
            MeshTlsIdentity.fingerprint(MeshTlsIdentity.loadOrCreate(app));
    }
    JSONObject request(Desire desire,JSONObject data)throws Exception{
        desire.validate();
        if(desire.capability()!=Capability.COGNITIVE||!desire.operation().startsWith("lotus.cognitive."))
            throw new IOException("Unsupported Axon control capability.");
        // Never retry a mutation through another identity domain.
        JSONObject reply=encounter(desire.target())?
            EncounterLotusTransport.call(app,desire.target(),desire.operation(),data):
            MeshPeer.get(app).cognitive(desire.target(),desire.operation(),data);
        desire.validate();
        AxonPresence.observe(desire.target());return reply;
    }
    List<MeshItem> knowledge(Desire desire,MeshPeer.Invite authorized,String topic,String language,int limit)throws Exception{
        desire.validate();
        if(desire.capability()!=Capability.KNOWLEDGE||!desire.target().equals(authorized.pin()))
            throw new IOException("Knowledge desire is outside its authorized Axon.");
        // The caller supplies a scoped, already armed grant. Transport remains
        // inside the device service rather than in the knowledge planner.
        var items=MeshPeer.get(app).need(authorized,topic,language,limit,desire.deadline());
        desire.validate();AxonPresence.observe(desire.target());return items;
    }
}
