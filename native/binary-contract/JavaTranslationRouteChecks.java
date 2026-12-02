package com.wds.sixstars.contextoverlay;
import java.nio.*;
import java.nio.file.*;
public class JavaTranslationRouteChecks {
    static void check(boolean ok,String why){if(!ok)throw new AssertionError(why);}
    interface Attempt{void run()throws Exception;}
    static void deny(Attempt attempt)throws Exception{try{attempt.run();}catch(Exception expected){return;}throw new AssertionError("Invalid route accepted");}
    public static void main(String[] args)throws Exception{
        Path p=Path.of(args[0]);String key=Files.readString(p.resolve("pairing.txt")).trim();
        byte[] bytes=Files.readAllBytes(p.resolve("route.rbin"));
        long now=System.currentTimeMillis();
        var route=TranslationRouteRecord.verify(bytes,key,now);
        check(route.endpoint().equals("b".repeat(64))&&route.relay().equals("https://relay.example.org/"),"Actual .NET signed fixture");
        byte[] corrupt=bytes.clone();corrupt[corrupt.length-1]^=1;
        deny(()->TranslationRouteRecord.verify(corrupt,key,now));
        deny(()->TranslationRouteRecord.verify(bytes,"c".repeat(64)+key.substring(64),now));
        deny(()->TranslationRouteRecord.verify(bytes,key,route.expires()));
        ByteBuffer batch=ByteBuffer.allocate(12+2*bytes.length).order(ByteOrder.LITTLE_ENDIAN);
        batch.putInt(2).putInt(corrupt.length).put(corrupt).putInt(bytes.length).put(bytes);
        check(TranslationRouteRecord.newest(batch.array(),key,now).equals(route),"Untrusted DHT candidate filtered");
        String lan="https://192.168.1.100:8223";
        check(TranslationRoutePolicy.choose(true,true,true,true,true,lan).equals(lan),"Familiar LAN preferred");
        check(TranslationRoutePolicy.choose(false,false,true,true,true,lan).equals(TranslationRoutePolicy.DHT),"Cellular chooses DHT");
        check(TranslationRoutePolicy.choose(false,false,true,false,true,lan).isEmpty(),"No external consent");
        check(TranslationRoutePolicy.choose(false,false,true,true,false,lan).isEmpty(),"No bootstrap");
        check(TranslationRoutePolicy.choose(false,false,false,true,true,lan).isEmpty(),"No validated Internet");
        System.out.println("Production Java verification of .NET signed route and LAN/cellular selection passed.");
    }
}
