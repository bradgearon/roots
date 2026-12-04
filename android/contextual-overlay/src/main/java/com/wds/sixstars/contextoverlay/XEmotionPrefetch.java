package com.wds.sixstars.contextoverlay;

import android.content.Context;
import android.os.Handler;
import android.os.Looper;
import android.os.SystemClock;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.UUID;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import org.json.JSONObject;

/**
 * One speculative intelligence need at a time. Only foreground, already
 * exposed post bodies are eligible; X's private/offscreen feed is never
 * fetched, scrolled, or queried by this feature.
 */
final class XEmotionPrefetch {
    private static final String OP="lotus.cognitive.emotion.v1";
    private static volatile String lastStatus="Waiting for X emotion analysis";
    static String status(){return lastStatus;}
    private static final long IDLE=TranslationDemand.MOTION_IDLE_MS;
    private final Context app;
    private final OverlayPreferences prefs;
    private final AccessibilityOverlayRenderer renderer;
    private final Handler main=new Handler(Looper.getMainLooper());
    private final ExecutorService worker=Executors.newSingleThreadExecutor(r->{
        Thread t=new Thread(r,"RootsXEmotion");t.setDaemon(true);return t;
    });
    private final AxonDeviceService devices;
    private final LinkedHashMap<String,EmotionVector27> cache=new LinkedHashMap<>(32,.75f,true);
    private final LinkedHashMap<String,Long> failedUntil=new LinkedHashMap<>();
    private List<TextCandidate> candidates=List.of();
    private String target="";
    private long lastMotion=-1,retryAt,sceneAt;
    private int direction=1;
    private boolean running,destroyed;
    private volatile long epoch;
    private volatile boolean active;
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
        lastMotion=Math.max(lastMotion,now);
        candidates=List.of(); // need a fresh authoritative scan after motion
        main.removeCallbacks(wake);
    }
    void snapshot(List<TextCandidate> current,List<TextCandidate> discovered,boolean scrolling){
        if(destroyed)return;
        if(!enabled()){clear();return;}
        String pin=prefs.emotionDesktop();
        if(!target.equals(pin)){
            ++epoch;target=pin;cache.clear();failedUntil.clear();retryAt=0;
        }
        active=true;
        if(scrolling)lastMotion=SystemClock.uptimeMillis();
        LinkedHashMap<String,TextCandidate> posts=new LinkedHashMap<>();
        for(TextCandidate c:current)if(c.emotionEligible)posts.put(c.fingerprint,c);
        for(TextCandidate c:discovered)if(c.emotionEligible)posts.putIfAbsent(c.fingerprint,c);
        candidates=new ArrayList<>(posts.values());
        sceneAt=SystemClock.uptimeMillis();
        renderer.setAutoEmotionScores(new LinkedHashMap<>(cache));
        schedule(Math.max(0,lastMotion<0?0:IDLE-(sceneAt-lastMotion)));
    }
    private void schedule(long delay){
        main.removeCallbacks(wake);
        if(!destroyed&&active)main.postDelayed(wake,Math.max(0,delay));
    }
    private void pump(){
        if(destroyed||!active||running||!enabled()||!target.equals(prefs.emotionDesktop()))return;
        long now=SystemClock.uptimeMillis();
        if(lastMotion>=0&&now-lastMotion<IDLE){schedule(IDLE-(now-lastMotion));return;}
        if(now<retryAt){schedule(retryAt-now);return;}
        // Never continue rating an old snapshot if the scene stopped updating.
        if(now-sceneAt>1800||candidates.isEmpty())return;
        TextCandidate chosen=null;
        for(TextCandidate c:candidates){
            if(cache.containsKey(c.fingerprint)||failedUntil.getOrDefault(c.fingerprint,0L)>now||c.text.isEmpty()||c.text.length()>1100)continue;
            if(chosen==null||XEmotionPriority.before(c.bounds.top,c.bounds.bottom,c.order,
                    chosen.bounds.top,chosen.bounds.bottom,chosen.order,direction))chosen=c;
        }
        if(chosen==null)return;
        final String body=chosen.text,id=chosen.fingerprint,pin=target;
        final long generation=epoch;running=true;lastStatus="Requesting paired Gemma 4";
        worker.execute(()->{
            EmotionVector27 vector=null;
            String failure="No valid emotion vector returned";
            try{vector=analyze(pin,body,generation);}
            catch(MeshConnectionDiagnostics.Failure e){failure=e.check.detail();}
            catch(Exception e){failure="Emotion Axon unavailable ("+e.getClass().getSimpleName()+")";}
            final String diagnostic=failure;
            final EmotionVector27 result=vector;
            main.post(()->{
                running=false;
                if(destroyed)return;
                if(active&&epoch==generation&&enabled()&&pin.equals(prefs.emotionDesktop())){
                    if(result!=null){
                        lastStatus="Gemma 4 emotion vector received";
                        failedUntil.remove(id);cache.put(id,result);
                        while(cache.size()>256)cache.remove(cache.keySet().iterator().next());
                        renderer.setAutoEmotionScores(new LinkedHashMap<>(cache));
                    }else{lastStatus=diagnostic;retryAt=SystemClock.uptimeMillis()+6000;
                        failedUntil.put(id,SystemClock.uptimeMillis()+30_000);
                        while(failedUntil.size()>256)failedUntil.remove(failedUntil.keySet().iterator().next());
                        android.util.Log.d("RootsXEmotion",diagnostic);}
                }
                schedule(0);
            });
        });
    }
    private boolean permitted(String pin,long generation){
        return active&&epoch==generation&&enabled()&&pin.equals(prefs.emotionDesktop());
    }
    private JSONObject call(String pin,String id,String action,String text)throws Exception{
        JSONObject data=new JSONObject().put("schema",EmotionVector27.SCHEMA).put("id",id).put("action",action);
        if(text!=null)data.put("text",text);
        return devices.request(AxonDeviceService.Desire.to(AxonDeviceService.Capability.COGNITIVE,pin,OP,
            SystemClock.elapsedRealtime()+25_000),data);
    }
    private EmotionVector27 analyze(String pin,String text,long generation)throws Exception{
        String id=UUID.randomUUID().toString();boolean started=false,finished=false;
        try{
            if(!permitted(pin,generation))return null;
            JSONObject response=call(pin,id,"start",text);started=true;
            long deadline=SystemClock.elapsedRealtime()+48_000;
            while(permitted(pin,generation)&&SystemClock.elapsedRealtime()<deadline){
                if(!id.equals(response.getString("id"))||!EmotionVector27.SCHEMA.equals(response.getString("schema")))
                    throw new java.io.IOException("Emotion Axon correlation failed");
                String state=response.getString("status");
                if("ready".equals(state)){
                    finished=true;return EmotionVector27.parse(response.getString("vector"));
                }
                if(!"running".equals(state)){finished=true;return null;}
                Thread.sleep(500);
                if(!permitted(pin,generation))break;
                response=call(pin,id,"poll",null);
            }
            return null;
        }finally{
            // Cancellation contains only a scoped job identifier, never post text.
            if(started&&!finished)try{call(pin,id,"cancel",null);}catch(Exception ignored){}
        }
    }
    void clear(){
        if(active||!cache.isEmpty())++epoch;
        active=false;candidates=List.of();cache.clear();failedUntil.clear();retryAt=0;lastMotion=-1;direction=1;
        main.removeCallbacks(wake);
        renderer.setAutoEmotionScores(Map.of());
    }
    void destroy(){clear();destroyed=true;worker.shutdownNow();}
}
