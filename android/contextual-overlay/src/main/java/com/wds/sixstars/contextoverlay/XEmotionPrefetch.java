package com.wds.sixstars.contextoverlay;

import android.content.Context;
import android.os.Handler;
import android.os.Looper;
import android.os.SystemClock;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.UUID;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import org.json.JSONObject;

/** Submit every eligible post in the settled viewport concurrently, with
 * bounded outstanding jobs. The paired desktop admits its actual slots. */
final class XEmotionPrefetch {
    private static final String OP="lotus.cognitive.emotion.v1";
    private static final long IDLE=TranslationDemand.MOTION_IDLE_MS;
    private static final int MAX_IN_FLIGHT=2;
    private static volatile String lastStatus="Waiting for X emotion analysis";
    static String status(){return lastStatus;}
    private final Context app;
    private final OverlayPreferences prefs;
    private final AccessibilityOverlayRenderer renderer;
    private final Handler main=new Handler(Looper.getMainLooper());
    private final ExecutorService worker=Executors.newFixedThreadPool(MAX_IN_FLIGHT,r->{
        Thread t=new Thread(r,"RootsXEmotion");t.setDaemon(true);return t;
    });
    private final AxonDeviceService devices;
    private final LinkedHashMap<String,EmotionVector27> cache=new LinkedHashMap<>(32,.75f,true);
    private final LinkedHashMap<String,Long> failedUntil=new LinkedHashMap<>();
    private final Map<String,Long> inFlight=new LinkedHashMap<>();
    private List<TextCandidate> candidates=List.of();
    private volatile Set<String> demandIds=Set.of();
    private String target="";
    private long lastMotion=-1,sceneAt;
    private int direction=1;
    private boolean destroyed;
    private volatile long epoch,motionRevision;
    private volatile boolean active,sceneValid;
    private final Runnable wake=this::pump;

    XEmotionPrefetch(OverlayPreferences prefs,AccessibilityOverlayRenderer renderer){
        this.prefs=prefs;app=prefs.appContext();this.renderer=renderer;
        devices=new AxonDeviceService(app);
    }
    private boolean enabled(){
        return prefs.enabled()&&prefs.autoPreview()&&prefs.remoteEmotionEnabled()
            &&MeshNetworkAccess.validHex(prefs.emotionDesktop());
    }
    void measured(int deltaY,long now){
        if(deltaY!=0)direction=deltaY>0?1:-1;
        motion(now);
    }
    void motion(long now){
        if(now>lastMotion){lastMotion=now;++motionRevision;}
        if(now>=sceneAt)invalidate();
    }
    void invalidate(){
        sceneValid=false;candidates=List.of();main.removeCallbacks(wake);
        renderer.setAutoEmotionPositions(List.of());
    }
    void snapshot(List<TextCandidate> observed,boolean scrolling){
        if(destroyed)return;
        if(!enabled()){clear();return;}
        String pin=prefs.emotionDesktop();
        if(!target.equals(pin)){
            ++epoch;target=pin;cache.clear();failedUntil.clear();
        }
        active=true;
        long now=SystemClock.uptimeMillis();
        if(scrolling&&lastMotion<0){lastMotion=now;++motionRevision;}
        LinkedHashMap<String,TextCandidate> posts=new LinkedHashMap<>();
        for(TextCandidate c:observed)if(c.emotionEligible)posts.putIfAbsent(c.fingerprint,c);
        candidates=new ArrayList<>(posts.values());
        demandIds=Set.copyOf(posts.keySet());
        sceneAt=now;sceneValid=true;
        renderer.setAutoEmotionScores(new LinkedHashMap<>(cache));
        schedule(Math.max(0,lastMotion<0?0:IDLE-(now-lastMotion)));
    }
    private void schedule(long delay){
        main.removeCallbacks(wake);
        if(!destroyed&&active)main.postDelayed(wake,Math.max(0,delay));
    }
    private void pump(){
        if(destroyed||!active||!sceneValid||!enabled()||!target.equals(prefs.emotionDesktop()))return;
        long now=SystemClock.uptimeMillis();
        if(lastMotion>=0&&now-lastMotion<IDLE){schedule(IDLE-(now-lastMotion));return;}
        if(now-sceneAt>1800||candidates.isEmpty())return;
        ArrayList<TextCandidate> ranked=new ArrayList<>(candidates);
        int height=app.getResources().getDisplayMetrics().heightPixels;
        ranked.sort((a,b)->XEmotionPriority.compare(a.bounds.top,a.bounds.bottom,a.order,
            b.bounds.top,b.bounds.bottom,b.order,height,direction));
        long nextRetry=Long.MAX_VALUE;
        for(TextCandidate c:ranked){
            if(inFlight.size()>=MAX_IN_FLIGHT)break;
            if(cache.containsKey(c.fingerprint)||inFlight.containsKey(c.fingerprint)||c.text.isEmpty()||c.text.length()>1100)continue;
            long retry=failedUntil.getOrDefault(c.fingerprint,0L);
            if(retry>now){nextRetry=Math.min(nextRetry,retry);continue;}
            submit(c);
        }
        if(nextRetry!=Long.MAX_VALUE&&inFlight.size()<MAX_IN_FLIGHT)schedule(nextRetry-now);
    }
    private void submit(TextCandidate chosen){
        final String body=chosen.text,id=chosen.fingerprint,pin=target;
        final long generation=epoch,revision=motionRevision;
        inFlight.put(id,generation);lastStatus="Requesting paired Gemma 4 · "+inFlight.size()+" outstanding";
        worker.execute(()->{
            EmotionVector27 vector=null;
            String failure="No valid emotion vector returned";
            boolean skipped=false;
            try{
                if(!permitted(pin,generation,id)||!sceneValid||revision!=motionRevision)skipped=true;
                else vector=analyze(pin,body,id,generation,revision);
            }
            catch(MeshConnectionDiagnostics.Failure e){failure=e.check.detail();}
            catch(Exception e){failure="Emotion Axon unavailable ("+e.getClass().getSimpleName()+")";}
            final String diagnostic=failure;
            final EmotionVector27 result=vector;
            final boolean deferred=skipped;
            main.post(()->{
                if(java.util.Objects.equals(inFlight.get(id),generation))inFlight.remove(id);
                if(destroyed)return;
                if(active&&epoch==generation&&enabled()&&pin.equals(prefs.emotionDesktop())){
                    if(result!=null){
                        lastStatus="Gemma 4 emotion vector received";
                        failedUntil.remove(id);cache.put(id,result);
                        while(cache.size()>256)cache.remove(cache.keySet().iterator().next());
                        renderer.setAutoEmotionScores(new LinkedHashMap<>(cache));
                    }else if(!deferred&&demandIds.contains(id)&&revision==motionRevision){
                        lastStatus=diagnostic;
                        failedUntil.put(id,SystemClock.uptimeMillis()+3000);
                        while(failedUntil.size()>256)failedUntil.remove(failedUntil.keySet().iterator().next());
                        android.util.Log.d("RootsXEmotion",diagnostic);
                    }
                }
                schedule(0);
            });
        });
    }
    private boolean permitted(String pin,long generation,String fingerprint){
        return active&&epoch==generation&&enabled()&&pin.equals(prefs.emotionDesktop())&&demandIds.contains(fingerprint);
    }
    private JSONObject call(String pin,String id,String action,String text)throws Exception{
        JSONObject data=new JSONObject().put("schema",EmotionVector27.SCHEMA).put("id",id).put("action",action);
        if(text!=null)data.put("text",text);
        return devices.request(AxonDeviceService.Desire.to(AxonDeviceService.Capability.COGNITIVE,pin,OP,
            SystemClock.elapsedRealtime()+25_000),data);
    }
    private EmotionVector27 analyze(String pin,String text,String fingerprint,long generation,long revision)throws Exception{
        String id=UUID.randomUUID().toString();boolean started=false,finished=false;
        try{
            if(!permitted(pin,generation,fingerprint)||!sceneValid||revision!=motionRevision)return null;
            started=true;
            JSONObject response=call(pin,id,"start",text);
            long deadline=SystemClock.elapsedRealtime()+88_000;
            while(permitted(pin,generation,fingerprint)&&revision==motionRevision&&SystemClock.elapsedRealtime()<deadline){
                if(!id.equals(response.getString("id"))||!EmotionVector27.SCHEMA.equals(response.getString("schema")))
                    throw new java.io.IOException("Emotion Axon correlation failed");
                String state=response.getString("status");
                if("ready".equals(state)){
                    finished=true;return EmotionVector27.parse(response.getString("vector"));
                }
                if(!"queued".equals(state)&&!"running".equals(state)){finished=true;return null;}
                // Jobs that have not begun should not consume desktop time
                // after the reader starts moving toward another viewport.
                if("queued".equals(state)&&revision!=motionRevision)return null;
                Thread.sleep("queued".equals(state)?1500:1000);
                if(!permitted(pin,generation,fingerprint)||revision!=motionRevision)break;
                response=call(pin,id,"poll",null);
            }
            return null;
        }finally{
            if(started&&!finished)try{call(pin,id,"cancel",null);}catch(Exception ignored){}
        }
    }
    void clear(){
        if(active||!cache.isEmpty())++epoch;
        active=false;sceneValid=false;demandIds=Set.of();candidates=List.of();cache.clear();failedUntil.clear();lastMotion=-1;direction=1;
        main.removeCallbacks(wake);
        renderer.setAutoEmotionScores(Map.of());
    }
    void destroy(){clear();destroyed=true;worker.shutdownNow();}
}
