package com.wds.sixstars.contextoverlay;

import android.content.Context;
import android.net.ConnectivityManager;
import android.net.Network;
import android.net.NetworkCapabilities;
import android.os.SystemClock;
import org.json.JSONObject;
import java.util.HashMap;
import java.util.Map;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.ThreadPoolExecutor;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;

/** Capability-based routing. Wi-Fi availability is only a transport hint.
 * Identity is possession of the paired key, proven by an encrypted response. */
final class FastestComputeRouter implements TranslationProvider {
    private static volatile FastestComputeRouter instance;
    private static volatile String status="On-device PLaMo";
    private static final java.util.concurrent.atomic.AtomicLong generation=new java.util.concurrent.atomic.AtomicLong();
    private final SecureComputeSocket socket;
    private ConnectivityManager.NetworkCallback networkCallback;
    private volatile Network selectedNetwork;
    private volatile String selectedFingerprint="";
    private final FamiliarComputeNetworks familiar;
    private volatile boolean maintaining;
    private volatile String connection="Not connected";
    private final Context app;
    private final OverlayPreferences prefs;
    private final LocalComputeAxon local;
    private final java.util.concurrent.ScheduledExecutorService routeMaintenance=java.util.concurrent.Executors.newSingleThreadScheduledExecutor();
    private java.util.concurrent.ScheduledFuture<?> maintenance;
    private final AtomicBoolean discovering=new AtomicBoolean();
    private volatile long lanUnavailableUntil;
    private final ThreadPoolExecutor routes=new ThreadPoolExecutor(1,1,0,TimeUnit.MILLISECONDS,new ArrayBlockingQueue<>(3));
    private final Map<String,Estimate> timings=new HashMap<>();
    private final OnDeviceLanguageDetector localDetector=new OnDeviceLanguageDetector();
    private long detectorRetryAfter;
    private String detectorRoute="";
    private static final class Estimate {double ms;long at;int count;}
    static synchronized FastestComputeRouter get(Context context){
        if(instance==null)instance=new FastestComputeRouter(context.getApplicationContext());
        return instance;
    }
    static String status(){
        FastestComputeRouter router=instance;
        return status+(router==null?"":" · "+router.connection);
    }
    static synchronized void cancelIntelligence(){
        if(instance!=null)instance.socket.cancelIntelligence();
    }
    static synchronized void invalidate(){
        generation.incrementAndGet();status="On-device PLaMo";
        if(instance!=null){instance.socket.disconnect();instance.updateNetworkState();}
    }
    synchronized void startBackground(){
        if(maintaining)return;
        maintaining=true;
        ConnectivityManager cm=manager();
        if(cm!=null){
            networkCallback=new ConnectivityManager.NetworkCallback(){
                @Override public void onAvailable(Network n){updateNetworkState();}
                @Override public void onLost(Network n){updateNetworkState();}
                @Override public void onCapabilitiesChanged(Network n,NetworkCapabilities caps){updateNetworkState();}
                @Override public void onLinkPropertiesChanged(Network n,android.net.LinkProperties props){updateNetworkState();}
            };
            try{cm.registerDefaultNetworkCallback(networkCallback);}
            catch(RuntimeException e){networkCallback=null;}
        }
        updateNetworkState();
        maintenance=routeMaintenance.scheduleWithFixedDelay(this::maintainPairing,0,25,TimeUnit.SECONDS);
    }
    synchronized void stopBackground(){
        maintaining=false;generation.incrementAndGet();
        if(maintenance!=null){maintenance.cancel(true);maintenance=null;}
        if(networkCallback!=null){
            try{manager().unregisterNetworkCallback(networkCallback);}catch(RuntimeException ignored){}
            networkCallback=null;
        }
        selectedNetwork=null;selectedFingerprint="";socket.disconnect();connection="Compute connection stopped";
    }
    /** Android callbacks change the routing state; no packets sent here. */
    private synchronized void updateNetworkState(){
        Network next=maintaining&&pairedEnabled()?active():null;
        String base=choose(next);
        String fingerprint=next==null?"":base+"|"+familiar.fingerprint(next);
        if(!java.util.Objects.equals(next,selectedNetwork)||!fingerprint.equals(selectedFingerprint)){
            DesktopWhirlwind.networkChanged();socket.disconnect();
            if(maintaining)routeMaintenance.execute(this::maintainPairing);
        }
        selectedNetwork=next;selectedFingerprint=fingerprint;
        if(next==null)connection="Local compute";
        else if(TranslationRoutePolicy.tunneled(base))connection="External Mesh · paired desktop eligible";
        else if(base.isEmpty())connection="Network not eligible · local compute";
        else connection="Familiar network · paired desktop eligible";
    }
    private boolean pairedEnabled(){return prefs.enabled()&&prefs.desktopTranslationEnabled()||prefs.desktopIntelligenceEnabled();}
    private void maintainPairing(){
        // Only establish/refresh LAN pairing in this background lane.
        // Internet dialing remains on demand so cold DHT setup cannot
        // delay an unrelated model job or keep a metered link awake.
        if(!maintaining||!pairedEnabled())return;
        Network network=wifi();String key=OverlayTranslationKeyStore.read(app);
        if(network==null||!key.contains(":")||!discovering.compareAndSet(false,true))return;
        long version=generation.get();
        try{
            String configured=prefs.bridgeUrl(),base=configured;
            boolean known=familiar.contains(configured,familiar.fingerprint(network));
            if(!known||configured.startsWith("https://127.")){
                try{base=PairedLanDiscovery.lookup(network,key);}catch(Exception e){if(configured.startsWith("https://127.")||configured.isBlank())return;}
            }
            if(version!=generation.get()||!maintaining||!pairedEnabled()||
                !network.equals(wifi())||!key.equals(OverlayTranslationKeyStore.read(app)))return;
            try{
                if(!socket.refreshRoute(network,base,key))return;
            }catch(Exception e){
                // A moved desktop may have a stale LAN address even on
                // the same remembered Wi-Fi. Resolve once, then retry.
                String moved=PairedLanDiscovery.lookup(network,key);
                if(moved.equals(base)||!network.equals(wifi())||!key.equals(OverlayTranslationKeyStore.read(app)))return;
                if(!socket.refreshRoute(network,moved,key))return;
                base=moved;
            }
            if(version!=generation.get()||!maintaining||!pairedEnabled()||
                !network.equals(wifi())||!key.equals(OverlayTranslationKeyStore.read(app)))return;
            // TLS authentication succeeded; only now remember the address
            // and network. A discovery hint alone never changes pairing.
            prefs.setBridgeUrl(base);familiar.remember(base,familiar.fingerprint(network));lanUnavailableUntil=0;
            connection="Paired desktop · authenticated LAN route";
        }catch(Exception|LinkageError unavailable){}finally{discovering.set(false);}
    }
    private FastestComputeRouter(Context app){
        this.app=app;socket=new SecureComputeSocket(app);prefs=new OverlayPreferences(app);local=new LocalComputeAxon(app);
        familiar=new FamiliarComputeNetworks(app);
    }
    private ConnectivityManager manager(){return (ConnectivityManager)app.getSystemService(Context.CONNECTIVITY_SERVICE);}
    private Network active(){
        ConnectivityManager cm=manager();if(cm==null)return null;
        Network n=cm.getActiveNetwork();NetworkCapabilities c=n==null?null:cm.getNetworkCapabilities(n);
        return c!=null&&c.hasCapability(NetworkCapabilities.NET_CAPABILITY_NOT_VPN)?n:null;
    }
    private String choose(Network n){
        if(n==null)return "";
        NetworkCapabilities c=manager().getNetworkCapabilities(n);if(c==null)return "";
        boolean wifi=c.hasTransport(NetworkCapabilities.TRANSPORT_WIFI);
        boolean internet=c.hasCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET)&&c.hasCapability(NetworkCapabilities.NET_CAPABILITY_VALIDATED);
        String lan=prefs.bridgeUrl();
        boolean known=wifi&&familiar.contains(lan,familiar.fingerprint(n))&&SystemClock.elapsedRealtime()>=lanUnavailableUntil;
        if(known)return lan;
        return TranslationRoutePolicy.choose(wifi,false,internet,
            prefs.externalTranslationEnabled(),PairedTranslationRoutes.available(app,OverlayTranslationKeyStore.read(app)),lan);
    }
    static JSONObject intelligence(Context context,JSONObject input,boolean generate)throws Exception{
        FastestComputeRouter r=get(context);
        if(!r.prefs.desktopIntelligenceEnabled())throw new SecureComputeSocket.Failure("Enable paired desktop intelligence first");
        r.startBackground();
        String key=OverlayTranslationKeyStore.read(r.app);
        Network network=r.active();
        if(network==null||!key.contains(":"))throw new SecureComputeSocket.Failure("No paired desktop Axon or network");
        String base=r.choose(network);
        if(base.isEmpty()&&r.wifi()!=null){
            r.maintainPairing();base=r.choose(network);
            if(base.isEmpty()&&r.discovering.get()){
                // A background pairing may already be authenticating; use
                // the same connect gate once the bounded LAN lookup completes.
                long until=SystemClock.elapsedRealtime()+4500;
                while(r.discovering.get()&&SystemClock.elapsedRealtime()<until)Thread.sleep(50);
                base=r.choose(network);
            }
        }
        if(base.isEmpty())throw new SecureComputeSocket.Failure("Paired Axon route unavailable");
        return r.socket.intelligence(network,base,key,input,generate);
    }
    private boolean current(Network n,String base){return n!=null&&n.equals(active())&&base.equals(choose(n));}
    private Network wifi(){
        ConnectivityManager cm=manager();
        if(cm==null)return null;
        Network n=cm.getActiveNetwork();NetworkCapabilities caps=n==null?null:cm.getNetworkCapabilities(n);
        return caps!=null&&caps.hasTransport(NetworkCapabilities.TRANSPORT_WIFI)&&caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_NOT_VPN)?n:null;
    }
    static boolean rememberCurrent(Context context){
        FastestComputeRouter r=get(context);Network n=r.wifi();
        if(n==null||!OverlayTranslationKeyStore.isConfigured(context))return false;
        r.routeMaintenance.execute(r::maintainPairing);
        return r.familiar.contains(r.prefs.bridgeUrl(),r.familiar.fingerprint(n));
    }
    static void forgetNetworks(Context context){
        FastestComputeRouter r=get(context);r.familiar.clear();r.updateNetworkState();
    }
    interface DesktopTestResult {void completed(String message,String error);}
    static void testDesktop(Context context,DesktopTestResult result){
        FastestComputeRouter r=get(context);
        if(!r.prefs.enabled()||!r.prefs.desktopTranslationEnabled()){
            result.completed(null,"Enable X processing and automatic paired compute first.");return;
        }
        final Network network=r.active();
        // Explicit LAN test still permits establishing a new familiar network.
        final String key=OverlayTranslationKeyStore.read(r.app);
        if(!key.contains(":")){result.completed(null,"Run get-key.cmd and save the updated connection key first.");return;}
        if(network==null){result.completed(null,"No eligible network.");return;}
        try{r.routes.execute(()->{
            if(r.wifi()!=null)r.maintainPairing();
            String chosen=r.choose(network);
            final String base=chosen.isEmpty()&&r.wifi()!=null?r.prefs.bridgeUrl():chosen;
            if(base.isEmpty()||base.startsWith("https://127.")){result.completed(null,"No authenticated route yet. Pair once on home Wi-Fi or configure a reachable bootstrap.");return;}
            if(!r.authorized(base,key)||!network.equals(r.active())){result.completed(null,"Network or desktop configuration changed.");return;}
            r.socket.disconnect(); // manual retry clears connection cooldown
            long start=SystemClock.elapsedRealtime();
            InferenceHistory.Attempt attempt=InferenceHistory.get(r.app).begin("Desktop","PLaMo","Desktop-only test","Explicit sample; no local fallback");
            try{
                JSONObject input=new JSONObject().put("text","Bonjour à tous!").put("sourceLang","fr").put("targetLang","en").put("maxTokens",64);
                JSONObject reply=r.socket.translate(network,base,key,new JSONObject().put("kind","translate").put("request",input),()->attempt.running("Sent"));
                String translated=reply.optString("translation","").trim();
                if(translated.isEmpty())throw new SecureComputeSocket.Failure("Desktop returned empty translation");
                if(!r.authorized(base,key)||!network.equals(r.active()))throw new SecureComputeSocket.Failure("Configuration or network changed during test");
                long elapsed=SystemClock.elapsedRealtime()-start;
                String fp=r.familiar.fingerprint(network);
                boolean remembered=!TranslationRoutePolicy.tunneled(base)&&r.familiar.remember(base,fp);
                r.updateNetworkState();
                r.observe("desktop:"+base+":"+fp,15,elapsed);
                status=TranslationRoutePolicy.tunneled(base)?"Paired desktop PLaMo · Whirlwind TLS":"Paired desktop PLaMo · TLS";
                r.connection="Authenticated TLS desktop response";
                attempt.finish(true,TranslationRoutePolicy.tunneled(base)?"Authenticated Axon · Whirlwind TLS":"Authenticated Axon · LAN TLS");
                result.completed("Desktop confirmed at "+base+": "+translated+" · "+elapsed+" ms"+(remembered?" · network remembered":" · network fingerprint unavailable"),null);
            }catch(Exception e){
                String why=SecureComputeSocket.reason(e);
                attempt.finish(false,why);r.connection=why;
                result.completed(null,why);
            }
        });}catch(java.util.concurrent.RejectedExecutionException e){result.completed(null,"Compute routing queue busy.");}
    }
    private boolean authorized(String base,String key){
        return prefs.enabled()&&prefs.desktopTranslationEnabled()&&key.equals(OverlayTranslationKeyStore.read(app))&&
            (TranslationRoutePolicy.tunneled(base)?prefs.externalTranslationEnabled():base.equals(prefs.bridgeUrl()));
    }
    private String localProfile(){return "local:"+(prefs.localVulkanEnabled()?"vulkan:":"cpu:")+prefs.localThreads();}
    private static String bucket(String route,int chars){return route+":"+(chars<=40?0:chars<=160?1:chars<=400?2:3);}
    private synchronized void observe(String route,int chars,long ms){
        if(timings.size()>128)timings.clear();
        Estimate e=timings.computeIfAbsent(bucket(route,chars),k->new Estimate());
        e.ms=e.count==0?ms:.75*e.ms+.25*ms;e.count++;e.at=SystemClock.elapsedRealtime();
    }
    @Override public void translate(String text,String source,String target,Result callback){
        translateChecked(text,source,target,false,false,callback);
    }
    @Override public void translateChecked(String text,String source,String target,boolean name,boolean automatic,Result callback){
        if(callback==null)return;
        if(!prefs.enabled()){callback.completed(null,"Translation permission is off.");return;}
        if(text==null||text.trim().isEmpty()||text.length()>1200||!TranslationLanguages.isModelLanguage(target)||text.contains("<|plamo:")){
            callback.completed(null,"Invalid translation request.");return;
        }
        AtomicBoolean finished=new AtomicBoolean();
        try{routes.execute(()->{
            if(!prefs.enabled()){finish(callback,finished,null,"Translation permission is off.");return;}
            String phone=localProfile();
            Network network=prefs.desktopTranslationEnabled()?active():null;
            String base=choose(network),key=network==null?"":OverlayTranslationKeyStore.read(app);
            String fingerprint=network==null?"":familiar.fingerprint(network);
            boolean remote=network!=null&&key.contains(":")&&!base.isEmpty();
            String reason=!prefs.desktopTranslationEnabled()?"Desktop permission off":
                network==null?"No eligible network":!key.contains(":")?"Desktop TLS connection key required":
                !remote?"Network not eligible":"Paired desktop preferred";
            String desktop="desktop:"+base+":"+fingerprint;
            String language="";
            try{language=localDetector.detect(text).accepted(name);}
            catch(Exception|LinkageError unavailable){android.util.Log.d("RootsLanguage","On-device classifier unavailable");}
            if(language.isEmpty()&&remote&&authorized(base,key)&&current(network,base)&&!PostLanguage.clean(text).isBlank()){
                long now=SystemClock.elapsedRealtime();
                if(!desktop.equals(detectorRoute)){detectorRoute=desktop;detectorRetryAfter=0;}
                if(now>=detectorRetryAfter){
                    try{
                        JSONObject detected=socket.detect(network,base,key,PostLanguage.clean(text));
                        if(authorized(base,key)&&current(network,base))
                            language=detected.optBoolean("reliable",false)&&detected.optDouble("confidence",0)>=.70
                                ?PostLanguage.code(detected.optString("language")):"";
                    }catch(Exception unavailable){
                        detectorRetryAfter=SystemClock.elapsedRealtime()+15000;
                    }
                }
            }
            if(!prefs.enabled()){finish(callback,finished,null,"Translation permission is off.");return;}
            if(language.isEmpty()&&automatic){
                finish(callback,finished,null,TranslationProvider.LANGUAGE_UNCERTAIN);return;
            }
            callback.identifiedLanguage(language);
            if(target.equalsIgnoreCase(language)){
                if(finished.compareAndSet(false,true))callback.alreadyLocalized(text,target);
                return;
            }
            // A manual request can still ask PLaMo to infer an uncertain language.
            final String effectiveSource=TranslationLanguages.sourceCode(language);
            // Scheduling decides which post is next, never where to run it.
            // A paired desktop is primary for all text sizes and both visible
            // and retained/off-screen work. Only an actual failed/busy request
            // or unavailable/disabled desktop permits a phone fallback.
            if(remote){
                if(remoteTranslate(network,base,key,desktop,text,effectiveSource,target,callback,finished))return;
                reason="Desktop fallback · "+connection;
            }
            if(!prefs.enabled()){finish(callback,finished,null,"Translation permission is off.");return;}
            status="On-device PLaMo · "+reason;
            long start=SystemClock.elapsedRealtime();
            final String localReason=reason;
            InferenceHistory.Attempt attempt=InferenceHistory.get(app).begin(
                phone.contains(":vulkan:")?"Phone · Vulkan":"Phone · CPU","PLaMo","Translation",localReason);
            local.translate(text,effectiveSource,target,new Result(){
                @Override public void started(){attempt.running("Running");if(!finished.get())callback.started();}
                @Override public void partial(String prefix){if(!finished.get()&&prefs.enabled())callback.partial(prefix);}
                @Override public void completed(String translated,String error){
                    boolean ok=error==null&&translated!=null&&!translated.trim().isEmpty();
                    attempt.finish(ok,ok?localReason:"Local model unavailable or inference failed · "+localReason);
                    if(ok){
                        observe(phone,text.length(),SystemClock.elapsedRealtime()-start);
                        finish(callback,finished,translated,null);return;
                    }
                    finish(callback,finished,null,error==null?"No translation returned.":error);
                }
            });
        });}catch(java.util.concurrent.RejectedExecutionException e){finish(callback,finished,null,"Compute routing queue is busy.");}
    }
    private boolean remoteTranslate(Network network,String base,String key,String route,String text,String source,String target,Result callback,AtomicBoolean finished){
        if(!authorized(base,key)||!current(network,base))return false;
        long start=SystemClock.elapsedRealtime();
        InferenceHistory.Attempt attempt=InferenceHistory.get(app).begin("Desktop","PLaMo","Translation","Paired desktop route");
        try{
            JSONObject input=new JSONObject().put("text",text).put("targetLang",target).put("maxTokens",512);
            String sourceCode=TranslationLanguages.sourceCode(source);
            if(!sourceCode.isEmpty())input.put("sourceLang",sourceCode);
            status=TranslationRoutePolicy.tunneled(base)?"Paired desktop PLaMo · Whirlwind TLS":"Paired desktop PLaMo · TLS";
            JSONObject reply=socket.translate(network,base,key,new JSONObject().put("kind","translate").put("request",input),()->{
                attempt.running("Sent");callback.started();
            });
            String translated=reply.optString("translation","").trim();
            if(translated.isEmpty())throw new IllegalStateException("Empty translation");
            attempt.finish(true,TranslationRoutePolicy.tunneled(base)?"Authenticated Axon · Whirlwind TLS":"Authenticated Axon · LAN TLS");
            if(!authorized(base,key)){finish(callback,finished,null,"Desktop compute permission changed.");return true;}
            if(!TranslationRoutePolicy.tunneled(base))familiar.remember(base,familiar.fingerprint(network));
            connection=TranslationRoutePolicy.tunneled(base)?"External Mesh · desktop responding":"Familiar network · desktop responding";
            observe(route,text.length(),SystemClock.elapsedRealtime()-start);
            finish(callback,finished,translated,null);return true;
        }catch(Exception e){
            String why=SecureComputeSocket.reason(e);
            attempt.finish(false,why+" · local fallback");
            connection=why;
            if(!TranslationRoutePolicy.tunneled(base))lanUnavailableUntil=SystemClock.elapsedRealtime()+25000;
            status="Desktop route unavailable · falling back to phone";return false;
        }
    }
    private static void finish(Result callback,AtomicBoolean finished,String value,String error){
        if(finished.compareAndSet(false,true))callback.completed(value,error);
    }
}
