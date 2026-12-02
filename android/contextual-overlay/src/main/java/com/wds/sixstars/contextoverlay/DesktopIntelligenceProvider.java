package com.wds.sixstars.contextoverlay;

import android.content.Context;
import android.net.ConnectivityManager;
import android.net.Network;
import android.net.NetworkCapabilities;
import java.io.IOException;
import java.net.InetAddress;
import java.net.Proxy;
import java.util.Arrays;
import java.util.Set;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.RejectedExecutionException;
import java.util.concurrent.ThreadPoolExecutor;
import java.util.concurrent.TimeUnit;
import javax.net.ssl.SSLContext;
import org.json.JSONObject;
import okhttp3.Call;
import okhttp3.MediaType;
import okhttp3.OkHttpClient;
import okhttp3.Request;
import okhttp3.RequestBody;
import okhttp3.Response;

/** Explicit general intelligence over the separately paired desktop listener.
 * No polling, redirects, translation route, or automatic local/cloud fallback. */
final class DesktopIntelligenceProvider {
    private static final ThreadPoolExecutor WORK=new ThreadPoolExecutor(1,1,0,TimeUnit.MILLISECONDS,new ArrayBlockingQueue<>(3),
        runnable->{Thread thread=new Thread(runnable,"RootsDesktopIntelligence");thread.setDaemon(true);return thread;},new ThreadPoolExecutor.AbortPolicy());
    private static final java.util.concurrent.atomic.AtomicLong REVISION=new java.util.concurrent.atomic.AtomicLong();
    private static final ThreadLocal<Long> REQUEST_REVISION=new ThreadLocal<>();
    private static volatile String lastStatus="No desktop intelligence connection test yet.";
    private static volatile IntelligenceModel lastStatusModel;
    private static volatile String lastTransport="LAN TLS";
    private DesktopIntelligenceProvider(){}

    static String status(Context context,IntelligenceModel model){
        OverlayPreferences prefs=new OverlayPreferences(context);
        return context.getString(R.string.roots_ui_desktop_intelligence_status, model.label, "Paired Axon", (OverlayTranslationKeyStore.isConfigured(context)?context.getString(R.string.roots_ui_desktop_intelligence_key_saved):context.getString(R.string.roots_ui_desktop_intelligence_key_missing)), (lastStatusModel==null||lastStatusModel==model?RootsStatusText.fixed(context,lastStatus):context.getString(R.string.roots_ui_desktop_intelligence_no_model_result)));
    }
    static void disconnect(){REVISION.incrementAndGet();FastestComputeRouter.cancelIntelligence();lastStatusModel=null;lastStatus="Connection settings changed; test the saved desktop connection.";}
    static void submit(Runnable task,LocalIntelligenceProvider.Result result){
        long revision=REVISION.get();
        try{WORK.execute(()->{
            if(revision!=REVISION.get()){result.completed(null,"Desktop intelligence settings changed. Run the request again.");return;}
            REQUEST_REVISION.set(revision);
            try{task.run();}finally{REQUEST_REVISION.remove();}
        });}catch(RejectedExecutionException error){result.completed(null,"Desktop intelligence queue is busy. Try again shortly.");}
    }
    static void generate(Context context,IntelligenceModel model,String prompt,LocalIntelligenceProvider.Result result){
        Context app=context.getApplicationContext();
        submit(()->{
            try{result.partial("Running intelligence on the paired desktop…");result.completed(generateBlocking(app,model,prompt),null);}
            catch(Exception error){result.completed(null,reason(error));}
        },result);
    }
    static String generateBlocking(Context context,IntelligenceModel model,String prompt)throws Exception{
        if(!new OverlayPreferences(context).desktopIntelligenceEnabled())throw new DesktopIntelligenceProtocol.Failure("Desktop intelligence is off. Enable it in Intelligence settings or use the local model.");
        JSONObject payload=DesktopIntelligenceProtocol.request(model,prompt);
        InferenceHistory.Attempt history=InferenceHistory.get(context).begin("Desktop · LLM",model.label,"Intelligence sample","General intelligence · paired desktop");
        history.running("Waiting for desktop");
        try{
            String text=DesktopIntelligenceProtocol.answer(exchange(context,DesktopIntelligenceProtocol.GENERATE,payload,true),model);
            history.finish(true,"Desktop intelligence completed");lastStatusModel=model;lastStatus="Last desktop intelligence request succeeded · "+lastTransport+".";return text;
        }catch(Exception error){history.finish(false,"Desktop intelligence failed");lastStatusModel=model;lastStatus=reason(error);throw error;}
    }
    static void testConnection(Context context,IntelligenceModel model,LocalIntelligenceProvider.Result result){
        Context app=context.getApplicationContext();
        submit(()->{
            try{
                DesktopIntelligenceProtocol.health(exchange(app,DesktopIntelligenceProtocol.HEALTH,null,false),model);
                lastStatusModel=model;lastStatus="Connected · "+lastTransport+" · pinned TLS, paired Axon and selected model verified.";
                result.completed(lastStatus,null);
            }catch(Exception error){lastStatusModel=model;lastStatus=reason(error);result.completed(null,lastStatus);}
        },result);
    }
    private static JSONObject exchange(Context context,String path,JSONObject payload,boolean generation)throws Exception{
        checkRevision();
        JSONObject result=FastestComputeRouter.intelligence(context,payload,generation);
        checkRevision();
        lastTransport="paired Axon";
        return result;
    }
    private static void checkRevision()throws DesktopIntelligenceProtocol.Failure{
        Long revision=REQUEST_REVISION.get();
        if(revision!=null&&revision!=REVISION.get())throw new DesktopIntelligenceProtocol.Failure("Desktop intelligence settings changed. Run the request again.");
    }
    static String reason(Exception error){
        if(error instanceof DesktopIntelligenceProtocol.Failure)return error.getMessage();
        return SecureComputeSocket.reason(error);
    }
}
