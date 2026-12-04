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
    enum Capability { PRESENCE, KNOWLEDGE, COGNITIVE, TRANSLATION, NATIVE_STATE, EXPRESSION }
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
    private static final java.util.concurrent.ExecutorService PRESENCE_SWEEP=java.util.concurrent.Executors.newSingleThreadExecutor(r->{Thread t=new Thread(r,"RootsAxonPresence");t.setDaemon(true);return t;});
    private static final java.util.concurrent.ExecutorService PRESENCE_WORK=java.util.concurrent.Executors.newFixedThreadPool(4,r->{Thread t=new Thread(r,"RootsAxonProbe");t.setDaemon(true);return t;});
    private static final java.util.concurrent.atomic.AtomicBoolean sweeping=new java.util.concurrent.atomic.AtomicBoolean();
    private static volatile long lastSweep=-30_000;
    private static int offset;
    static void refreshPresence(Context context){
        Context app=context.getApplicationContext();
        long now=SystemClock.elapsedRealtime();
        if(now-lastSweep<15_000||!sweeping.compareAndSet(false,true))return;
        lastSweep=now;
        PRESENCE_SWEEP.execute(()->{
            try{
                var all=EncounterBindings.get(app).subscriptions().stream().filter(p->!p.blocked()).collect(java.util.stream.Collectors.toList());
                if(all.isEmpty()||EncounterLanUpgrade.wifi(app)==null)return;
                // One bounded round, rotated across larger registries.
                List<java.util.concurrent.Future<?>> tasks=new ArrayList<>();
                int count=Math.min(12,all.size());
                for(int i=0;i<count;i++){
                    var p=all.get((offset+i)%all.size());
                    String id=p.binding().peer();
                    tasks.add(PRESENCE_WORK.submit(()->{
                        try{new AxonDeviceService(app).probe(id);}
                        catch(Exception ignored){}
                    }));
                }
                offset=(offset+count)%all.size();
                for(var task:tasks)try{task.get();}catch(Exception ignored){}
            }finally{sweeping.set(false);}
        });
    }
    private void probe(String id)throws Exception{
        if(!AxonLanRoutes.bound(app,id))return;
        String nonce=UUID.randomUUID().toString().replace("-","");
        var response=request(Desire.to(Capability.PRESENCE,id,"axon.presence.v1",SystemClock.elapsedRealtime()+25_000),
            new JSONObject().put("nonce",nonce));
        if(!id.equals(response.optString("identity"))||!nonce.equals(response.optString("nonce")))
            throw new IOException("Axon presence correlation failed.");
    }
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
        if(!(desire.capability()==Capability.COGNITIVE&&desire.operation().startsWith("lotus.cognitive.")||
            desire.capability()==Capability.EXPRESSION&&desire.operation().equals("lotus.expression.compose.v1")||
            desire.capability()==Capability.PRESENCE&&desire.operation().equals("axon.presence.v1")&&encounter(desire.target())))
            throw new IOException("Unsupported Axon control capability.");
        // Never retry a mutation through another identity domain.
        JSONObject reply;
        if(encounter(desire.target())){
            try{reply=EncounterLotusTransport.call(app,desire.target(),desire.operation(),data);}
            catch(MeshConnectionDiagnostics.Failure|EncounterLotusTransport.RequestDispatched e){throw e;}
            catch(Exception unavailable){
                if(desire.capability()!=Capability.COGNITIVE&&desire.capability()!=Capability.EXPRESSION)throw unavailable;
                reply=AxonReverseControl.request(app,desire,data);
            }
        }else reply=MeshPeer.get(app).cognitive(desire.target(),desire.operation(),data);
        desire.validate();
        if(desire.capability()!=Capability.PRESENCE)AxonPresence.observe(desire.target());return reply;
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
