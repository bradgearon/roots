package com.wds.sixstars.contextoverlay;

import android.net.Network;
import android.os.SystemClock;
import org.json.JSONObject;
import java.io.IOException;
import java.util.Arrays;
import java.util.Objects;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.Semaphore;
import java.util.concurrent.locks.ReentrantLock;
import okhttp3.OkHttpClient;
import okhttp3.Request;
import okhttp3.Response;
import okhttp3.WebSocket;
import okhttp3.WebSocketListener;

/** One paired compute connection. A standard TLS WebSocket with authenticated upgrade. Independent correlated capability requests per socket. */
final class SecureComputeSocket {
    private static final long RETRY_MS=8000;
    private static void trace(String message){android.util.Log.i("RootsCompute",message);}
    static final class Failure extends IOException {
        Failure(String reason){super(reason);}
    }
    static String reason(Exception error){
        if(error instanceof Failure)return error.getMessage();
        if(error instanceof javax.net.ssl.SSLException)return "Desktop TLS certificate or connection failed; refresh connection key";
        if(error instanceof java.net.UnknownHostException)return "Desktop address not resolved";
        if(error instanceof java.net.ConnectException)return "Desktop connection refused";
        if(error instanceof java.net.SocketTimeoutException)return "Desktop connection timed out";
        return "Desktop exchange failed ("+error.getClass().getSimpleName()+")";
    }
    private final android.content.Context context;
    SecureComputeSocket(android.content.Context context){this.context=context.getApplicationContext();}
    private final ReentrantLock connectGate=new ReentrantLock();
    private final Semaphore slots=new Semaphore(6);
    private final Object lifecycle=new Object();
    private volatile Session current;
    private volatile long retryAt;
    private long generation;
    private volatile Network retryNetwork;
    private volatile String retryBase="",retryKey="";
    private static final class Pending {
        final CountDownLatch done=new CountDownLatch(1);
        final String capability;
        Pending(String capability){this.capability=capability;}
        volatile boolean cancelled;
        volatile String reply;
        final String id=java.util.UUID.randomUUID().toString();
    }
    private static final class Session {
        final Network network;final String base,key;
        final OkHttpClient client;
        final DesktopWhirlwind.TranslationTunnel tunnel;
        final CountDownLatch opened=new CountDownLatch(1);
        final ConcurrentHashMap<String,Pending> pending=new ConcurrentHashMap<>();
        volatile WebSocket socket;
        volatile boolean open,ready,closed;
        volatile String failure="Desktop socket disconnected";
        volatile String destination="";
         
        Session(Network network,String base,String key,DesktopWhirlwind.TranslationTunnel tunnel)throws Exception{
            this.network=network;this.base=base;this.key=key;this.tunnel=tunnel;
            if(!key.matches("[0-9a-f]{64}:[0-9a-f]{64}"))throw new Failure("Refresh connection key using get-key.cmd");
            DesktopTlsPin pin=new DesktopTlsPin(key.substring(65));
            javax.net.ssl.SSLContext tls=javax.net.ssl.SSLContext.getInstance("TLS");
            tls.init(null,new javax.net.ssl.TrustManager[]{pin},null);
            OkHttpClient.Builder builder=new OkHttpClient.Builder();
            // The native relay owns a local listener; binding that socket to
            // Android's cellular Network would bypass loopback routing.
            if(tunnel==null)builder.socketFactory(network.getSocketFactory()).dns(host->Arrays.asList(network.getAllByName(host)));
            client=builder
                .sslSocketFactory(tls.getSocketFactory(),pin)
                .hostnameVerifier((hostname,session)->pin.matchesPeer(session))
                .followRedirects(false).followSslRedirects(false)
                .proxy(java.net.Proxy.NO_PROXY)
                .eventListener(new okhttp3.EventListener(){
                    @Override public void connectStart(okhttp3.Call call,java.net.InetSocketAddress address,java.net.Proxy proxy){
                        destination=address.getAddress()==null?address.getHostString()+":"+address.getPort():address.getAddress().getHostAddress()+":"+address.getPort();
                        trace("TCP connect "+destination);
                    }
                    @Override public void connectFailed(okhttp3.Call call,java.net.InetSocketAddress address,java.net.Proxy proxy,okhttp3.Protocol protocol,IOException error){
                        trace("TCP/TLS connect failed "+destination+" ("+error.getClass().getSimpleName()+")");
                    }
                    @Override public void secureConnectStart(okhttp3.Call call){trace("TLS handshake started "+destination);}
                    @Override public void secureConnectEnd(okhttp3.Call call,okhttp3.Handshake handshake){trace("TLS handshake complete "+destination);}
                })
                .connectTimeout(3000,TimeUnit.MILLISECONDS).build();
        }
        boolean matches(Network n,String b,String k){return network.equals(n)&&base.equals(b)&&key.equals(k);}
    }
    boolean ready(Network network,String base,String key){
        Session s=current;
        return s!=null&&s.matches(network,base,key)&&s.ready&&!s.closed;
    }
    private void fail(Session s){
        synchronized(lifecycle){
            if(s.closed)return;
            s.closed=true;s.open=false;s.ready=false;s.opened.countDown();
            for(Pending p:s.pending.values())p.done.countDown();
            if(current==s){
                current=null;retryNetwork=s.network;retryBase=s.base;retryKey=s.key;
                retryAt=SystemClock.elapsedRealtime()+RETRY_MS;
            }
        }
        WebSocket ws=s.socket;if(ws!=null)ws.cancel();
        s.client.connectionPool().evictAll();
        s.client.dispatcher().executorService().shutdown();
        if(s.tunnel!=null)s.tunnel.close();
    }
    void cancelIntelligence(){
        Session s=current;
        if(s!=null)for(Pending p:s.pending.values())if(p.capability.startsWith("intelligence.")){
            p.cancelled=true;p.done.countDown();
        }
    }
    void disconnect(){
        Session old;
        synchronized(lifecycle){generation++;old=current;current=null;retryAt=0;retryNetwork=null;retryBase="";retryKey="";}
        if(old!=null)fail(old);
    }
    private Session connect(Network network,String base,String key)throws Exception{
        connectGate.lockInterruptibly();
        try{return connectCore(network,base,key);}
        finally{connectGate.unlock();}
    }
    private Session connectCore(Network network,String base,String key)throws Exception{
        Session s;
        long version;
        synchronized(lifecycle){
            Session old=current;
            if(old!=null&&!old.matches(network,base,key)){fail(old);retryAt=0;}
            if(current!=null)return current;
            long now=SystemClock.elapsedRealtime();
            if(now<retryAt&&Objects.equals(retryNetwork,network)&&retryBase.equals(base)&&retryKey.equals(key))throw new Failure("Desktop retry cooldown after failed connection");
            version=generation;
        }
        boolean external=TranslationRoutePolicy.tunneled(base);
        DesktopWhirlwind.TranslationTunnel tunnel=null;
        String destination=base;
        // DHT lookup and NAT/relay handshake are off the lifecycle lock;
        // Android network change callbacks can invalidate a cold attempt.
        try{
            if(external){tunnel=DesktopWhirlwind.openTranslation(context,key);destination=tunnel.base();}
            okhttp3.HttpUrl address=okhttp3.HttpUrl.parse(destination);
            if(address==null||!address.isHttps())throw new Failure("Desktop URL must use HTTPS");
            String host=address.host();
            if(!external&&(host.equalsIgnoreCase("localhost")||host.equals("::1")||host.startsWith("127.")||host.equals("0.0.0.0")||host.equals("::")))
                throw new Failure("Saved desktop address points to this phone, not your PC");
            s=new Session(network,base,key,tunnel);
        }catch(Exception e){
            if(tunnel!=null)tunnel.close();
            synchronized(lifecycle){if(generation==version){retryNetwork=network;retryBase=base;retryKey=key;retryAt=SystemClock.elapsedRealtime()+RETRY_MS;}}
            throw e;
        }
        synchronized(lifecycle){
            if(generation!=version){fail(s);throw new Failure("Desktop route changed during setup");}
            String url=AxonSocketProtocol.socketUrl(destination);
            current=s;
            trace(external?"Whirlwind TLS Axon upgrade requested":"LAN TLS Axon upgrade requested");
            try{
                Request.Builder request=new Request.Builder().url(url).header("X-SixStars-Token",key.substring(0,64));
                {
                    try{request.header("X-Roots-Translation-Device",DesktopWhirlwind.translationIdentity(context));}
                    catch(Exception|LinkageError unavailable){}
                }
                s.socket=s.client.newWebSocket(request.build(),new WebSocketListener(){
                    @Override public void onOpen(WebSocket ws,Response response){if(s.closed){ws.cancel();return;}trace("WebSocket upgrade accepted");s.open=true;}
                    @Override public void onMessage(WebSocket ws,String message){
                        try{
                            if(message.length()>98304)throw new IOException("Frame too large");
                            JSONObject frame=new JSONObject(message);
                            if("auth".equals(frame.optString("type"))){
                                if(!frame.optBoolean("ok"))throw new IOException("Authentication rejected");
                                PairedTranslationRoutes.accept(context,s.key,frame.optJSONObject("binding"));
                                PairedTranslationRoutes.acceptAxon(context,s.key,frame);
                                s.ready=true;s.opened.countDown();return;
                            }
                            if("route".equals(frame.optString("type"))){PairedTranslationRoutes.accept(context,s.key,frame.optJSONObject("binding"));return;}
                            if("pong".equals(frame.optString("type")))return;
                            if(!"result".equals(frame.optString("type")))throw new IOException("Unexpected frame");
                            Pending p=s.pending.get(frame.optString("id"));
                            // Cancelled/late results must not tear down other capabilities.
                            if(p!=null&&p.reply==null){p.reply=message;p.done.countDown();}
                        }catch(Exception e){s.failure="Invalid desktop JSON response";fail(s);}
                    }
                    @Override public void onMessage(WebSocket ws,okio.ByteString bytes){fail(s);}
                    @Override public void onClosing(WebSocket ws,int code,String reason){s.failure=closeReason(code);fail(s);}
                    @Override public void onClosed(WebSocket ws,int code,String reason){s.failure=closeReason(code);fail(s);}
                    @Override public void onFailure(WebSocket ws,Throwable error,Response response){
                        s.failure=response!=null?"Desktop WebSocket HTTP "+response.code():
                            error instanceof java.net.ConnectException?"Desktop connection refused; check IP, port 8223 and LAN listener":
                            error instanceof java.net.SocketTimeoutException?"Desktop connection timed out; check firewall":
                            error instanceof java.net.UnknownHostException?"Desktop address not resolved":
                            error instanceof javax.net.ssl.SSLException?"Desktop TLS connection failed":
                            "Desktop socket failed ("+error.getClass().getSimpleName()+")";
                        s.failure += " · "+s.base+(s.destination.isEmpty()?"":" · TCP "+s.destination);
                        trace(s.failure);
                        fail(s);
                    }
                });
            }catch(Exception e){fail(s);throw e;}
        }
        if(!s.opened.await(s.tunnel!=null?8000:3500,TimeUnit.MILLISECONDS)){fail(s);throw new Failure("Desktop WebSocket connect timed out · "+base+(s.destination.isEmpty()?"":" · TCP "+s.destination));}
        if(!s.open||!s.ready||s.closed){fail(s);throw new Failure(s.failure);}
        return s;
    }
    private static String closeReason(int code){
        if(code==1008)return "Desktop rejected authentication or request; check connection key";
        if(code==1011)return "Desktop model inference unavailable";
        if(code==1013)return "Desktop temporarily busy";
        return "Desktop closed socket ("+code+")";
    }
    /** Authenticated route maintenance, with no inference or captured text. */
    boolean refreshRoute(Network network,String base,String key)throws Exception{
        if(!connectGate.tryLock())return false;
        try{
            Session existing=current;
            if(existing!=null&&!existing.matches(network,base,key)&&!existing.pending.isEmpty())return false;
            Session s=connectCore(network,base,key);
            if(s.closed||!s.ready)throw new IOException("Paired route unavailable");
            s.socket.send("{\"type\":\"route\"}");
            return true;
        }finally{connectGate.unlock();}
    }
    JSONObject translate(Network network,String base,String key,JSONObject payload,Runnable started)throws Exception{
        return invoke(network,base,key,"language.translate",payload.getJSONObject("request"),30000,started).getJSONObject("output");
    }
    JSONObject detect(Network network,String base,String key,String text)throws Exception{
        return invoke(network,base,key,"language.detect",new JSONObject().put("text",text),2500,()->{}).getJSONObject("output");
    }
    JSONObject intelligence(Network network,String base,String key,JSONObject payload,boolean generate)throws Exception{
        JSONObject frame=invoke(network,base,key,generate?"intelligence.generate":"intelligence.health",
            payload==null?new JSONObject():payload,generate?90000:12000,()->{});
        return frame.getJSONObject("output");
    }
    private boolean authorized(Session s,String operation){
        OverlayPreferences p=new OverlayPreferences(context);
        boolean permitted=operation.startsWith("intelligence.")?p.desktopIntelligenceEnabled():p.enabled()&&p.desktopTranslationEnabled();
        if(!permitted||!s.key.equals(OverlayTranslationKeyStore.read(context)))return false;
        android.net.ConnectivityManager cm=(android.net.ConnectivityManager)context.getSystemService(android.content.Context.CONNECTIVITY_SERVICE);
        if(cm==null||!s.network.equals(cm.getActiveNetwork()))return false;
        return s.tunnel!=null?p.externalTranslationEnabled():s.base.equals(p.bridgeUrl());
    }
    private JSONObject invoke(Network network,String base,String key,String operation,JSONObject input,long timeout,Runnable started)throws Exception{
        // Check capability consent before dialing as well as before sending.
        OverlayPreferences permission=new OverlayPreferences(context);
        if(operation.startsWith("intelligence.")?!permission.desktopIntelligenceEnabled():!permission.enabled()||!permission.desktopTranslationEnabled())throw new Failure("Axon capability disabled");
        if(!slots.tryAcquire())throw new Failure("Axon request capacity exhausted");
        Session s=null;Pending pending=new Pending(operation);boolean sent=false,complete=false;
        try{
            s=connect(network,base,key);
            if(s.closed||!s.ready||!authorized(s,operation))throw new Failure("Axon permission or route changed");
            s.pending.put(pending.id,pending);
            JSONObject frame=new JSONObject().put("type","invoke").put("id",pending.id).put("capability",operation).put("input",input);
            if(s.closed||!authorized(s,operation)||!s.socket.send(frame.toString()))throw new Failure("Axon send failed");
            sent=true;started.run();
            if(!pending.done.await(timeout,TimeUnit.MILLISECONDS))throw new Failure("Desktop inference response timed out");
            if(pending.cancelled)throw new Failure("Axon capability cancelled");
            if(s.closed||pending.reply==null)throw new Failure(s.failure);
            JSONObject reply=new JSONObject(pending.reply);complete=true;
            if(!authorized(s,operation))throw new Failure("Axon permission or route changed");
            if(!reply.optBoolean("ok"))throw new Failure("Desktop inference rejected: "+safeError(reply.optString("error")));
            if(!operation.equals(reply.optString("capability")))throw new Failure("Mismatched Axon capability result");
            return reply;
        }finally{
            if(s!=null){
                s.pending.remove(pending.id,pending);
                if(sent&&!complete&&!s.closed)try{s.socket.send(new JSONObject().put("type","cancel").put("id",pending.id).toString());}catch(Exception ignored){}
            }
            slots.release();
        }
    }
    private static String safeError(String error){
        return java.util.Set.of("invalid_request","translation_unavailable","detection_unavailable","too_many_requests","duplicate_id","capability_denied","capability_unavailable","unsupported_capability","intelligence_unavailable","intelligence_timeout","busy","model_mismatch","backend_model_mismatch").contains(error)?error:"unknown_error";
    }
}
