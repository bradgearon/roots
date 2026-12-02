package com.wds.sixstars.contextoverlay;

import java.net.URI;

/** Transport adapter: resolve a verified route into the common capability
 * socket URL. Identity, pairing keys and permissions never enter this URL. */
final class AxonSocketProtocol {
    static final String PATH="/api/axon/v1/socket";
    static String socketUrl(String base){
        try{
            URI uri=new URI(base);
            if(!"https".equalsIgnoreCase(uri.getScheme())||uri.getHost()==null||uri.getRawUserInfo()!=null||
                uri.getRawQuery()!=null||uri.getRawFragment()!=null||uri.getPort()>65535||
                !(uri.getRawPath()==null||uri.getRawPath().isEmpty()||uri.getRawPath().equals("/")))
                throw new IllegalArgumentException();
            return new URI("wss",null,uri.getHost(),uri.getPort(),PATH,null,null).toASCIIString();
        }catch(Exception e){throw new IllegalArgumentException("Verified HTTPS Axon base route required");}
    }
}
