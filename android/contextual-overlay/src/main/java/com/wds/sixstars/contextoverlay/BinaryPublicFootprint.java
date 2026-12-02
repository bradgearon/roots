// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
package com.wds.sixstars.contextoverlay;

import java.io.IOException;
import java.nio.*;
import java.security.*;
import java.security.interfaces.ECPublicKey;
import java.security.spec.*;
import java.util.*;

// Pure Java counterpart of PublicMeshFootprint. Android/JVM use the same
// bytes. No Android storage, networking, JSON, or identity alias assumptions.
final class BinaryPublicFootprint {
    static final int TYPE=0x0106,HEADER=20,PREFIX=56,MAX_LINKS=8,MAX_BYTES=1024;
    static final long LIFETIME=900000,SKEW=5000;
    record Card(String owner,long issued,long expires,List<String> links,byte[] bytes,boolean relayAllowed){}
    static boolean hash(String s){return s!=null&&s.matches("[0-9a-f]{64}");}
    static String hex(byte[] b){
        StringBuilder s=new StringBuilder(b.length*2);
        for(byte x:b)s.append(Character.forDigit((x>>>4)&15,16)).append(Character.forDigit(x&15,16));
        return s.toString();
    }
    static byte[] unhex(String s)throws IOException{
        if((s.length()&1)!=0)throw new IOException("Invalid hex");
        byte[] b=new byte[s.length()/2];
        for(int i=0;i<b.length;i++){
            int a=Character.digit(s.charAt(i*2),16),c=Character.digit(s.charAt(i*2+1),16);
            if(a<0||c<0)throw new IOException("Invalid hex");b[i]=(byte)((a<<4)|c);
        }
        return b;
    }
    static byte[] digest(byte[] b)throws GeneralSecurityException{return MessageDigest.getInstance("SHA-256").digest(b);}
    static PublicKey publicKey(byte[] spki)throws GeneralSecurityException{
        PublicKey k=KeyFactory.getInstance("EC").generatePublic(new X509EncodedKeySpec(spki));
        if(!(k instanceof ECPublicKey ec)||!Arrays.equals(k.getEncoded(),spki))throw new GeneralSecurityException("Noncanonical REP key");
        AlgorithmParameters parameters=AlgorithmParameters.getInstance("EC");
        parameters.init(new ECGenParameterSpec("secp256r1"));
        ECParameterSpec e=parameters.getParameterSpec(ECParameterSpec.class),a=ec.getParams();
        if(!a.getCurve().equals(e.getCurve())||!a.getGenerator().equals(e.getGenerator())||
            !a.getOrder().equals(e.getOrder())||a.getCofactor()!=e.getCofactor())
            throw new GeneralSecurityException("Expected P-256 REP key");
        return k;
    }
    // Android providers expose DER ECDSA; RBIN uses the fixed 64-byte P1363
    // representation. Only canonical positive short-form DER integers.
    static byte[] fromDer(byte[] der)throws GeneralSecurityException{
        if(der.length<8||der.length>72||der[0]!=0x30||(der[1]&255)!=der.length-2)
            throw new GeneralSecurityException("Invalid ECDSA DER");
        byte[] raw=new byte[64];int p=2;
        for(int i=0;i<2;i++){
            if(p+2>der.length||der[p++]!=2)throw new GeneralSecurityException("Invalid ECDSA integer");
            int n=der[p++]&255;
            if(n<1||n>33||p+n>der.length||(der[p]&128)!=0||
                (n>1&&der[p]==0&&(der[p+1]&128)==0))throw new GeneralSecurityException("Invalid ECDSA integer");
            if(n==33&&der[p]!=0)throw new GeneralSecurityException("Invalid ECDSA integer length");
            int start=der[p]==0&&n>1?1:0;
            System.arraycopy(der,p+start,raw,i*32+32-(n-start),n-start);p+=n;
        }
        if(p!=der.length)throw new GeneralSecurityException("Trailing ECDSA bytes");
        return raw;
    }
    static byte[] toDer(byte[] raw)throws GeneralSecurityException{
        if(raw.length!=64)throw new GeneralSecurityException("Invalid P1363 signature");
        byte[][] ints=new byte[2][];
        for(int i=0;i<2;i++){
            int p=i*32,end=p+32;
            while(p<end-1&&raw[p]==0)p++;
            int leading=(raw[p]&128)!=0?1:0,n=end-p;
            ints[i]=new byte[n+leading];System.arraycopy(raw,p,ints[i],leading,n);
        }
        ByteBuffer b=ByteBuffer.allocate(6+ints[0].length+ints[1].length);
        b.put((byte)0x30).put((byte)(b.capacity()-2));
        for(byte[] v:ints)b.put((byte)2).put((byte)v.length).put(v);
        return b.array();
    }
    static byte[] sign(KeyPair key,Iterable<String> candidates,long now)throws Exception{return sign(key,candidates,now,false);}
    static byte[] sign(KeyPair key,Iterable<String> candidates,long now,boolean relayAllowed)throws Exception{
        if(now<0||now>Long.MAX_VALUE-LIFETIME)throw new IOException("Invalid footprint time");
        byte[] spki=key.getPublic().getEncoded();
        if(spki.length<1||spki.length>256)throw new IOException("Invalid key size");
        publicKey(spki);
        byte[] owner=digest(spki);String own=hex(owner);
        TreeSet<String> links=new TreeSet<>();
        for(String id:candidates){if(hash(id)&&!id.equals(own))links.add(id);if(links.size()==MAX_LINKS)break;}
        int core=PREFIX+links.size()*32+spki.length;
        ByteBuffer b=ByteBuffer.allocate(HEADER+core+64+(relayAllowed?9:0)).order(ByteOrder.LITTLE_ENDIAN);
        b.put(new byte[]{'R','B','I','N'}).putShort((short)1).putShort((short)TYPE).putShort((short)1).putShort((short)1)
            .putInt(core+64+(relayAllowed?9:0)).putInt(core).putShort((short)2).putShort((short)links.size()).putLong(now).putLong(now+LIFETIME)
            .put(owner).putShort((short)spki.length).putShort((short)0);
        for(String id:links)b.put(unhex(id));b.put(spki);
        if(relayAllowed)b.putShort((short)1).putShort((short)0).putInt(1).put((byte)1);
        Signature signer=Signature.getInstance("SHA256withECDSA");signer.initSign(key.getPrivate());
        signer.update(b.array(),0,b.position());b.put(fromDer(signer.sign()));return b.array();
    }
    static Card verify(byte[] frame,String expected,long now)throws Exception{
        if(frame.length<HEADER+PREFIX+64||frame.length>MAX_BYTES||!hash(expected)||now<0)throw new IOException("Footprint size");
        ByteBuffer b=ByteBuffer.wrap(frame).order(ByteOrder.LITTLE_ENDIAN);
        if(b.get()!='R'||b.get()!='B'||b.get()!='I'||b.get()!='N'||b.getShort()!=1||b.getShort()!=TYPE||
            b.getShort()!=1||b.getShort()!=1||b.getInt()!=frame.length-HEADER)throw new IOException("Footprint envelope");
        int core=b.getInt();
        if(core<PREFIX||core>frame.length-HEADER-64||b.getShort()!=2)throw new IOException("Footprint core");
        int count=Short.toUnsignedInt(b.getShort());long issued=b.getLong(),expires=b.getLong();
        byte[] owner=new byte[32];b.get(owner);int keyLength=Short.toUnsignedInt(b.getShort());
        if(b.getShort()!=0||count>MAX_LINKS||keyLength<1||keyLength>256||core!=PREFIX+count*32+keyLength||
            issued<0||(issued>now&&issued-now>SKEW)||expires<=now||expires<=issued||expires-issued>LIFETIME||
            !hex(owner).equals(expected))throw new IOException("Footprint owner/time/bounds");
        List<String> links=new ArrayList<>();String prior="";
        for(int i=0;i<count;i++){
            byte[] id=new byte[32];b.get(id);String link=hex(id);
            if(link.equals(expected)||link.compareTo(prior)<=0)throw new IOException("Unordered footprint links");
            links.add(link);prior=link;
        }
        byte[] spki=new byte[keyLength];b.get(spki);
        // Same optional TLV convention as RootsBinaryFrame, covered by signature.
        int signedLength=frame.length-64,tag=0;boolean relayAllowed=false;
        while(b.position()<signedLength){
            if(signedLength-b.position()<8)throw new IOException("Truncated extension");
            int next=Short.toUnsignedInt(b.getShort()),flags=Short.toUnsignedInt(b.getShort()),size=b.getInt();
            if(next<=tag||flags!=0||size<0||size>signedLength-b.position())throw new IOException("Invalid extension");
            if(next==1){if(size!=1||b.get(b.position())!=1)throw new IOException("Invalid public relay consent");relayAllowed=true;}
            b.position(b.position()+size);tag=next;
        }
        if(!MessageDigest.isEqual(owner,digest(spki)))throw new GeneralSecurityException("REP key identity mismatch");
        Signature verifier=Signature.getInstance("SHA256withECDSA");verifier.initVerify(publicKey(spki));
        verifier.update(frame,0,signedLength);
        if(!verifier.verify(toDer(Arrays.copyOfRange(frame,signedLength,frame.length))))
            throw new GeneralSecurityException("Invalid public footprint signature");
        return new Card(expected,issued,expires,Collections.unmodifiableList(links),frame.clone(),relayAllowed);
    }
    static final int DIRECTORY_TYPE=0x0108,DIRECTORY_LIMIT=8,DIRECTORY_MAX=20+4+DIRECTORY_LIMIT*(2+MAX_BYTES);
    static byte[] directory(List<Card> cards,long now)throws Exception{
        TreeMap<String,Card> sorted=new TreeMap<>();
        for(Card c:cards)if(c.relayAllowed()&&c.expires()>now+5000&&!sorted.containsKey(c.owner())&&sorted.size()<DIRECTORY_LIMIT)sorted.put(c.owner(),c);
        int size=4;for(Card c:sorted.values())size+=2+c.bytes().length;
        ByteBuffer b=ByteBuffer.allocate(HEADER+size).order(ByteOrder.LITTLE_ENDIAN);
        b.put(new byte[]{'R','B','I','N'}).putShort((short)1).putShort((short)DIRECTORY_TYPE).putShort((short)1)
            .putShort((short)0).putInt(size).putInt(size).putShort((short)sorted.size()).putShort((short)0);
        for(Card c:sorted.values())b.putShort((short)c.bytes().length).put(c.bytes());
        return b.array();
    }
    static List<Card> readDirectory(byte[] frame,long now)throws Exception{
        if(frame.length<24||frame.length>DIRECTORY_MAX)throw new IOException("Public directory bounds");
        ByteBuffer b=ByteBuffer.wrap(frame).order(ByteOrder.LITTLE_ENDIAN);
        if(b.get()!='R'||b.get()!='B'||b.get()!='I'||b.get()!='N'||b.getShort()!=1||b.getShort()!=DIRECTORY_TYPE||
            b.getShort()!=1||b.getShort()!=0||b.getInt()!=frame.length-20||b.getInt()!=frame.length-20)
            throw new IOException("Public directory profile");
        int count=Short.toUnsignedInt(b.getShort());if(count>DIRECTORY_LIMIT||b.getShort()!=0)throw new IOException("Public directory count");
        List<Card> cards=new ArrayList<>();String previous="";
        for(int i=0;i<count;i++){
            if(b.remaining()<2)throw new IOException("Truncated card length");
            int n=Short.toUnsignedInt(b.getShort());
            if(n<HEADER+PREFIX+64||n>MAX_BYTES||n>b.remaining())throw new IOException("Card bounds");
            byte[] bytes=new byte[n];b.get(bytes);String owner=hex(Arrays.copyOfRange(bytes,HEADER+20,HEADER+52));
            if(owner.compareTo(previous)<=0)throw new IOException("Directory order");previous=owner;
            Card card=verify(bytes,owner,now);
            if(!card.relayAllowed())throw new IOException("Owner has not authorized public relay");
            cards.add(card);
        }
        if(b.hasRemaining())throw new IOException("Trailing directory bytes");return Collections.unmodifiableList(cards);
    }
}
