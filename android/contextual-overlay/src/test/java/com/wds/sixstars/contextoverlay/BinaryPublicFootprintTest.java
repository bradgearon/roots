package com.wds.sixstars.contextoverlay;

import java.security.*;
import java.security.spec.ECGenParameterSpec;
import java.util.*;
import org.junit.Test;
import static org.junit.Assert.*;

public class BinaryPublicFootprintTest {
    @Test public void signedPublicSnapshotIsBoundedAndOwnerVerified()throws Exception{
        var generator=KeyPairGenerator.getInstance("EC");generator.initialize(new ECGenParameterSpec("secp256r1"));
        var key=generator.generateKeyPair();
        String owner=BinaryPublicFootprint.hex(BinaryPublicFootprint.digest(key.getPublic().getEncoded()));
        var ids=new ArrayList<String>();
        ids.add(owner);
        for(int i=1;i<=20;i++)ids.add(String.format(Locale.ROOT,"%064x",i));
        byte[] bytes=BinaryPublicFootprint.sign(key,ids,1000000);
        var card=BinaryPublicFootprint.verify(bytes,owner,1000001);
        assertEquals(8,card.links().size());assertArrayEquals(bytes,card.bytes());assertFalse(card.links().contains(owner));
        try{BinaryPublicFootprint.verify(bytes,"0".repeat(64),1000001);fail("Wrong owner accepted");}
        catch(java.io.IOException expected){}
        try{BinaryPublicFootprint.verify(bytes,owner,1900000);fail("Expired card accepted");}
        catch(java.io.IOException expected){}
        bytes[bytes.length-1]^=1;
        try{BinaryPublicFootprint.verify(bytes,owner,1000001);fail("Tampered card accepted");}
        catch(GeneralSecurityException expected){}
    }
}
