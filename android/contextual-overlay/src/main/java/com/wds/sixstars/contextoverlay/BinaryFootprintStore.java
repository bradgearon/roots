// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
package com.wds.sixstars.contextoverlay;

import android.content.Context;
import android.util.AtomicFile;
import java.io.*;
import java.security.KeyPair;
import java.util.*;

// Store only signed, direct-owner public REP samples from actual bindings.
// No public directory lookup creates a binding or triggers a connection.
final class BinaryFootprintStore {
    static final int LIMIT=1024;
    private static BinaryFootprintStore instance;
    static synchronized BinaryFootprintStore get(Context context){
        if(instance==null)instance=new BinaryFootprintStore(context.getApplicationContext());
        return instance;
    }
    private final File directory;
    private final EncounterBindings bindings;
    private final Context context;
    private final Map<String,BinaryPublicFootprint.Card> relayed=new HashMap<>();
    private final Map<String,BinaryPublicFootprint.Card> cards=new HashMap<>();
    private boolean loaded;
    private BinaryFootprintStore(Context c){
        context=c;
        directory=new File(c.getNoBackupFilesDir(),"public-footprints-rbin");
        bindings=EncounterBindings.get(c);
    }
    private File path(String id){return new File(directory,id+".rbin");}
    private void load(){
        if(loaded)return;
        long now=System.currentTimeMillis();
        for(var p:bindings.subscriptions()){
            if(cards.size()>=LIMIT)break;
            String id=p.binding().peer();if(p.blocked()||!BinaryPublicFootprint.hash(id))continue;
            try(FileInputStream in=new AtomicFile(path(id)).openRead()){
                ByteArrayOutputStream bytes=new ByteArrayOutputStream();byte[] buf=new byte[256];int n;
                while((n=in.read(buf))!=-1){
                    if(bytes.size()+n>BinaryPublicFootprint.MAX_BYTES)throw new IOException("Oversized public footprint");
                    bytes.write(buf,0,n);
                }
                cards.put(id,BinaryPublicFootprint.verify(bytes.toByteArray(),id,now));
            }catch(Exception ignored){}
        }
        loaded=true;
    }
    synchronized byte[] offer(KeyPair key)throws Exception{
        List<String> links=new ArrayList<>();
        // EncounterBindings is the public external registry; never query
        // AxonPeerStore, Internal Mesh or private invitation state.
        for(var p:bindings.subscriptions())if(!p.blocked())links.add(p.binding().peer());
        return BinaryPublicFootprint.sign(key,links,System.currentTimeMillis(),relayEnabled());
    }
    synchronized void receive(BinaryPublicFootprint.Card card)throws Exception{
        load();
        if(bindings.blocked(card.owner())||bindings.subscriptions().stream().noneMatch(p->p.binding().peer().equals(card.owner())))return;
        var prior=cards.get(card.owner());
        if(prior!=null&&prior.issued()>=card.issued())return;
        if(prior==null&&cards.size()>=LIMIT)return;
        if(!directory.isDirectory()&&!directory.mkdirs())throw new IOException("Cannot create public footprint store");
        AtomicFile file=new AtomicFile(path(card.owner()));FileOutputStream out=file.startWrite();
        try{out.write(card.bytes());file.finishWrite(out);}catch(Exception e){file.failWrite(out);throw e;}
        cards.put(card.owner(),card);
        var oldRelay=relayed.get(card.owner());if(oldRelay!=null&&oldRelay.issued()<=card.issued())relayed.remove(card.owner());
    }
    synchronized List<BinaryPublicFootprint.Card> snapshot(){
        load();long now=System.currentTimeMillis();
        cards.values().removeIf(c->c.expires()<=now);
        relayed.values().removeIf(c->c.expires()<=now);
        Map<String,BinaryPublicFootprint.Card> newest=new HashMap<>(cards);
        for(var c:relayed.values())newest.merge(c.owner(),c,(a,b)->a.issued()>=b.issued()?a:b);
        List<BinaryPublicFootprint.Card> result=new ArrayList<>();
        for(var c:newest.values())if(!bindings.blocked(c.owner()))result.add(c);
        result.sort(Comparator.comparingLong(BinaryPublicFootprint.Card::issued).reversed());
        return Collections.unmodifiableList(result);
    }
    void exchange(EncounterChannel channel,KeyPair key,boolean client,boolean directory,Check check)throws Exception{
        if(!channel.overTls())throw new IOException("Public footprint exchange requires existing TLS channel");
        byte[] own=offer(key);check.run();
        if(client)channel.sendPublicBytes(own,BinaryPublicFootprint.MAX_BYTES);
        byte[] received=channel.receivePublicBytes(-1,BinaryPublicFootprint.MAX_BYTES);
        var card=BinaryPublicFootprint.verify(received,channel.peerId,System.currentTimeMillis());
        check.run();
        if(!client)channel.sendPublicBytes(own,BinaryPublicFootprint.MAX_BYTES);
        check.run();
        try{receive(card);}catch(IOException e){android.util.Log.w("RootsMesh","Public footprint cache unavailable");}
        if(directory)exchangeDirectory(channel,key,client,check);
    }
    boolean relayEnabled(){return EncounterSettings.prefs(context).getBoolean("public_directory_relay_v1",false);}
    void setRelayEnabled(boolean value){EncounterSettings.prefs(context).edit().putBoolean("public_directory_relay_v1",value).apply();}
    void exchangeDirectory(EncounterChannel channel,KeyPair key,boolean client,Check check)throws Exception{
        String self=BinaryPublicFootprint.hex(BinaryPublicFootprint.digest(key.getPublic().getEncoded()));
        List<BinaryPublicFootprint.Card> offered=new ArrayList<>();
        if(relayEnabled())for(var c:snapshot())if(c.relayAllowed()&&!c.owner().equals(channel.peerId)&&!c.owner().equals(self))offered.add(c);
        byte[] own=BinaryPublicFootprint.directory(offered,System.currentTimeMillis());
        check.run();if(client)channel.sendPublicBytes(own,BinaryPublicFootprint.DIRECTORY_MAX);
        var received=BinaryPublicFootprint.readDirectory(channel.receivePublicBytes(-1,BinaryPublicFootprint.DIRECTORY_MAX),System.currentTimeMillis());
        check.run();if(!client)channel.sendPublicBytes(own,BinaryPublicFootprint.DIRECTORY_MAX);
        check.run();
        synchronized(this){
            load();relayed.values().removeIf(c->c.expires()<=System.currentTimeMillis());
            for(var c:received){
                if(c.owner().equals(self)||c.owner().equals(channel.peerId)||bindings.blocked(c.owner()))continue;
                var direct=cards.get(c.owner());if(direct!=null&&direct.issued()>=c.issued())continue;
                var old=relayed.get(c.owner());if(old!=null&&old.issued()>=c.issued())continue;
                if(old==null&&relayed.size()>=LIMIT)continue;
                relayed.put(c.owner(),c);
            }
        }
    }
    interface Check{void run()throws IOException;}
}
