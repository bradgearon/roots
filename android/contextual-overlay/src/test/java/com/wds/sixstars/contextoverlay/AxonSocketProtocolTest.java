package com.wds.sixstars.contextoverlay;

import org.junit.Test;
import static org.junit.Assert.*;

public final class AxonSocketProtocolTest {
    @Test public void lanAndVerifiedTunnelUseSameCapabilityPath(){
        assertEquals("wss://192.168.1.179:8223/api/axon/v1/socket",
            AxonSocketProtocol.socketUrl("https://192.168.1.179:8223"));
        assertEquals("wss://127.0.0.1:53142/api/axon/v1/socket",
            AxonSocketProtocol.socketUrl("https://127.0.0.1:53142"));
    }
    @Test public void refusesPlainHttpAndCredentialsInLocator(){
        for(String invalid:new String[]{"http://example.local","https://user:secret@example.local",
            "https://example.local?key=secret","https://example.local/api/translation/v1/socket"}){
            try{AxonSocketProtocol.socketUrl(invalid);fail("Invalid route accepted");}
            catch(IllegalArgumentException expected){}
        }
    }
}
