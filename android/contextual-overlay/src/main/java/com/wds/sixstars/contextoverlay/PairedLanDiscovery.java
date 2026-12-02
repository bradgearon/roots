package com.wds.sixstars.contextoverlay;

import android.net.Network;
import java.net.*;
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.util.*;
import javax.crypto.Mac;
import javax.crypto.spec.SecretKeySpec;

/** Key-derived, unicast-response mDNS lookup using the existing Roots
 * responder. Every candidate is untrusted until the pinned TLS handshake. */
final class PairedLanDiscovery {
    static String name(String key)throws Exception{
        if(!key.matches("[0-9a-f]{64}:[0-9a-f]{64}"))throw new IOException("Pairing key required");
        byte[] token=TranslationRouteRecord.unhex(key.substring(0,64));
        try{
            Mac mac=Mac.getInstance("HmacSHA256");mac.init(new SecretKeySpec(token,"HmacSHA256"));
            return "roots-"+TranslationRouteRecord.hex(mac.doFinal("roots.browser.name.v2".getBytes(StandardCharsets.US_ASCII))).substring(0,32)+".local";
        }finally{Arrays.fill(token,(byte)0);}
    }
    static String lookup(Network network,String key)throws Exception{
        String name=name(key);
        int id=new java.security.SecureRandom().nextInt(65536);
        ByteArrayOutputStream bytes=new ByteArrayOutputStream();
        DataOutputStream out=new DataOutputStream(bytes);
        out.writeShort(id);out.writeShort(0);out.writeShort(1);out.writeShort(0);out.writeShort(0);out.writeShort(0);
        for(String label:name.split("\\.")){byte[] b=label.getBytes(StandardCharsets.US_ASCII);out.writeByte(b.length);out.write(b);}
        out.writeByte(0);out.writeShort(1);out.writeShort(0x8001);
        byte[] query=bytes.toByteArray();
        try(DatagramSocket socket=new DatagramSocket(null)){
            network.bindSocket(socket);socket.bind(new InetSocketAddress(0));socket.setSoTimeout(1200);
            socket.send(new DatagramPacket(query,query.length,InetAddress.getByName("224.0.0.251"),5353));
            long end=android.os.SystemClock.elapsedRealtime()+1200;
            while(android.os.SystemClock.elapsedRealtime()<end){
                socket.setSoTimeout((int)Math.max(1,end-android.os.SystemClock.elapsedRealtime()));
                byte[] reply=new byte[2048];DatagramPacket p=new DatagramPacket(reply,reply.length);
                socket.receive(p);
                if(p.getPort()!=5353||p.getLength()<12||!privateAddress(p.getAddress()))continue;
                int answerId=((reply[0]&255)<<8)|(reply[1]&255);
                if(answerId!=id||(reply[2]&128)==0)continue;
                // The reply's source IP is the candidate, not a claimed
                // arbitrary address from untrusted DNS record contents.
                return "https://"+p.getAddress().getHostAddress()+":8223";
            }
        }
        throw new IOException("Paired desktop not found on LAN");
    }
    static boolean privateAddress(InetAddress a){
        byte[] b=a.getAddress();return b.length==4&&((b[0]&255)==10||
            (b[0]&255)==172&&(b[1]&255)>=16&&(b[1]&255)<=31||
            (b[0]&255)==192&&(b[1]&255)==168);
    }
}
