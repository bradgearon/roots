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
    private final Map<String,BinaryPublicFootprint.Card> cards=new HashMap<>();
    private boolean loaded;
    private BinaryFootprintStore(Context c){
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
        return BinaryPublicFootprint.sign(key,links,System.currentTimeMillis());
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
    }
    synchronized List<BinaryPublicFootprint.Card> snapshot(){
        load();long now=System.currentTimeMillis();
        cards.values().removeIf(c->c.expires()<=now);
        List<BinaryPublicFootprint.Card> result=new ArrayList<>();
        for(var c:cards.values())if(!bindings.blocked(c.owner()))result.add(c);
        result.sort(Comparator.comparingLong(BinaryPublicFootprint.Card::issued).reversed());
        return Collections.unmodifiableList(result);
    }
    void exchange(EncounterChannel channel,KeyPair key,boolean client,Check check)throws Exception{
        if(!channel.overTls())throw new IOException("Public footprint exchange requires existing TLS channel");
        byte[] own=offer(key);check.run();
        if(client)channel.sendPublicBytes(own,BinaryPublicFootprint.MAX_BYTES);
        byte[] received=channel.receivePublicBytes(-1,BinaryPublicFootprint.MAX_BYTES);
        var card=BinaryPublicFootprint.verify(received,channel.peerId,System.currentTimeMillis());
        check.run();
        if(!client)channel.sendPublicBytes(own,BinaryPublicFootprint.MAX_BYTES);
        check.run();
        try{receive(card);}catch(IOException e){android.util.Log.w("RootsMesh","Public footprint cache unavailable");}
    }
    interface Check{void run()throws IOException;}
}
