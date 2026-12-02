package com.wds.sixstars.contextoverlay;
import java.nio.file.*;
import java.security.*;
import java.security.spec.*;
import java.util.*;
final class JavaFootprintChecks {
    static void check(boolean ok,String what){if(!ok)throw new AssertionError(what);}
    public static void main(String[] args)throws Exception{
        String owner="11086649cd3e5d1892200a4200b165bbea5c9f9b47ca83792d4f9a1ef0dc8921";
        byte[] fixture=BinaryPublicFootprint.unhex(Files.readString(Path.of(args[0])).trim());
        var card=BinaryPublicFootprint.verify(fixture,owner,1000000);
        check(card.links().equals(List.of("11".repeat(32),"22".repeat(32))),"Portable P256 fixture");
        check(Arrays.equals(card.bytes(),fixture),"Retain exact bytes");
        fixture[fixture.length-1]^=1;
        try{BinaryPublicFootprint.verify(fixture,owner,1000000);throw new AssertionError("Tamper accepted");}
        catch(GeneralSecurityException expected){}
        var gen=KeyPairGenerator.getInstance("EC");gen.initialize(new ECGenParameterSpec("secp256r1"));
        var key=gen.generateKeyPair();String id=BinaryPublicFootprint.hex(BinaryPublicFootprint.digest(key.getPublic().getEncoded()));
        byte[] own=BinaryPublicFootprint.sign(key,List.of("aa".repeat(32),"aa".repeat(32),id,"11".repeat(32)),2000000);
        check(BinaryPublicFootprint.verify(own,id,2000000).links().equals(List.of("11".repeat(32),"aa".repeat(32))),"Canonical bounded set");
        try{BinaryPublicFootprint.verify(own,id,2900000);throw new AssertionError("Expired card accepted");}
        catch(java.io.IOException expected){}
        byte[] allowed=BinaryPublicFootprint.sign(key,List.of("11".repeat(32)),2000000,true);
        var relay=BinaryPublicFootprint.verify(allowed,id,2000000);
        var direct=BinaryPublicFootprint.verify(own,id,2000000);
        check(relay.relayAllowed()&&!direct.relayAllowed(),"Signed forwarding consent");
        var cards=BinaryPublicFootprint.readDirectory(BinaryPublicFootprint.directory(List.of(direct,relay),2000000),2000000);
        check(cards.size()==1&&Arrays.equals(cards.get(0).bytes(),allowed),"Exact relay-authorized card forwarding");
        System.out.println("Production Java public footprint and directory batch codec passed.");
    }
}
