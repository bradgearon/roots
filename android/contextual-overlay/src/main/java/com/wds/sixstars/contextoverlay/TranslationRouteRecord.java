// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
package com.wds.sixstars.contextoverlay;

import java.io.*;
import java.net.URI;
import java.nio.*;
import java.nio.charset.StandardCharsets;
import java.security.*;
import java.security.cert.*;
import java.util.*;
import javax.crypto.Mac;
import javax.crypto.spec.SecretKeySpec;

/** Existing compute certificate is the authority, not the DHT router.
 * Verify the exact bounded binary descriptor before native dialing. */
final class TranslationRouteRecord {
    static final int MAX_BYTES=8192,DESCRIPTOR=0x0109,ENVELOPE=0x010a;
    static final long TTL=300000;
    record Route(String endpoint,String relay,long issued,long expires){}
    static byte[] locator(String pairing)throws Exception{
        if(!pairing.matches("[0-9a-f]{64}:[0-9a-f]{64}"))throw new IOException("Paired desktop key required");
        byte[] secret=unhex(pairing.substring(0,64));
        try{
            Mac mac=Mac.getInstance("HmacSHA256");mac.init(new SecretKeySpec(secret,"HmacSHA256"));
            mac.update("roots.translation.route.v1\0".getBytes(StandardCharsets.US_ASCII));
            return mac.doFinal(unhex(pairing.substring(65)));
        }finally{Arrays.fill(secret,(byte)0);}
    }
    static byte[] unhex(String s)throws IOException{
        if(s.length()%2!=0)throw new IOException("Invalid hex");
        byte[] b=new byte[s.length()/2];
        for(int i=0;i<b.length;i++){
            int a=Character.digit(s.charAt(i*2),16),c=Character.digit(s.charAt(i*2+1),16);
            if(a<0||c<0)throw new IOException("Invalid hex");b[i]=(byte)((a<<4)|c);
        }
        return b;
    }
    static String hex(byte[] b){
        StringBuilder s=new StringBuilder(b.length*2);
        for(byte v:b)s.append(Character.forDigit((v>>>4)&15,16)).append(Character.forDigit(v&15,16));
        return s.toString();
    }
    static byte[] bytes(ByteBuffer b,int n)throws IOException{
        if(n<0||n>b.remaining())throw new IOException("Truncated route");byte[] result=new byte[n];b.get(result);return result;
    }
    static ByteBuffer core(byte[] raw,int type)throws IOException{
        if(raw==null||raw.length<20||raw.length>MAX_BYTES)throw new IOException("Route record length");
        ByteBuffer b=ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN);
        if(b.get()!='R'||b.get()!='B'||b.get()!='I'||b.get()!='N'||b.getShort()!=1||
            Short.toUnsignedInt(b.getShort())!=type||b.getShort()!=1||b.getShort()!=0||
            b.getInt()!=raw.length-20||b.getInt()!=raw.length-20)throw new IOException("Route envelope");
        return b;
    }
    static Route verify(byte[] raw,String pairing,long now)throws Exception{
        byte[] expected=locator(pairing);
        ByteBuffer b=core(raw,ENVELOPE);
        if(b.remaining()<40||!MessageDigest.isEqual(bytes(b,32),expected))throw new IOException("Route lookup mismatch");
        int n=b.getInt(),k=Short.toUnsignedInt(b.getShort()),s=Short.toUnsignedInt(b.getShort());
        if(n<113||n>616||k<1||k>4096||s<256||s>512||b.remaining()!=n+k+s)throw new IOException("Route bounds");
        byte[] inner=bytes(b,n),der=bytes(b,k),signature=bytes(b,s);
        if(!MessageDigest.isEqual(MessageDigest.getInstance("SHA-256").digest(der),unhex(pairing.substring(65))))
            throw new GeneralSecurityException("Desktop route pin mismatch");
        X509Certificate cert=(X509Certificate)CertificateFactory.getInstance("X.509").generateCertificate(new ByteArrayInputStream(der));
        cert.checkValidity(new Date(now));
        Signature verifier=Signature.getInstance("SHA256withRSA");verifier.initVerify(cert.getPublicKey());verifier.update(inner);
        if(!verifier.verify(signature))throw new GeneralSecurityException("Route signature mismatch");
        ByteBuffer c=core(inner,DESCRIPTOR);
        if(c.remaining()<84||!MessageDigest.isEqual(bytes(c,32),expected))throw new IOException("Route descriptor mismatch");
        String endpoint=hex(bytes(c,32));long issued=c.getLong(),expires=c.getLong();
        int length=Short.toUnsignedInt(c.getShort());
        if(c.getShort()!=0||length<9||length>512||c.remaining()!=length||issued<0||issued>now+5000||
            expires<=now||expires<=issued||expires-issued>TTL)throw new IOException("Expired or malformed route");
        byte[] url=bytes(c,length);
        for(byte v:url)if((v&255)<33||(v&255)>126)throw new IOException("Invalid relay URL bytes");
        String relay=new String(url,StandardCharsets.US_ASCII);
        URI u=new URI(relay);
        if(!"https".equals(u.getScheme())||u.getHost()==null||u.getUserInfo()!=null||u.getQuery()!=null||u.getFragment()!=null||
            !(u.getPath()==null||u.getPath().isEmpty()||u.getPath().equals("/")))throw new IOException("Invalid relay route");
        return new Route(endpoint,relay,issued,expires);
    }
    static Route newest(byte[] batch,String pairing,long now)throws Exception{
        if(batch==null||batch.length<4||batch.length>4+8*(4+MAX_BYTES))throw new IOException("DHT response bounds");
        ByteBuffer b=ByteBuffer.wrap(batch).order(ByteOrder.LITTLE_ENDIAN);
        int count=b.getInt();if(count<1||count>8)throw new IOException("DHT candidate count");
        Route best=null;
        for(int i=0;i<count;i++){
            if(b.remaining()<4)throw new IOException("Truncated candidate");
            int n=b.getInt();if(n<20||n>MAX_BYTES||n>b.remaining())throw new IOException("Candidate bounds");
            byte[] raw=bytes(b,n);
            try{Route r=verify(raw,pairing,now);if(best==null||r.issued()>best.issued())best=r;}
            catch(Exception ignored){} // no unsigned hint can authorize a dial
        }
        if(b.hasRemaining()||best==null)throw new IOException("No verified current route for paired desktop");
        return best;
    }
}
