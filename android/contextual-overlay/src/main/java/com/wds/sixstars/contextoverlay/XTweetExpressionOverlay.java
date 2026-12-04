package com.wds.sixstars.contextoverlay;

import android.accessibilityservice.AccessibilityService;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.Context;
import android.graphics.PixelFormat;
import android.graphics.Rect;
import android.os.Handler;
import android.os.Looper;
import android.view.Gravity;
import android.view.View;
import android.view.WindowManager;
import android.view.accessibility.AccessibilityEvent;
import android.view.accessibility.AccessibilityNodeInfo;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.Future;
import java.util.concurrent.ThreadPoolExecutor;
import java.util.concurrent.TimeUnit;
import java.util.function.BooleanSupplier;
import java.util.function.Function;

/** Long-press creative works on X. All windows and snapshots are main-thread
 * owned. No touch-capturing window covers the body of a tweet. */
final class XTweetExpressionOverlay {
    private final AccessibilityService service;
    private final OverlayPreferences preferences;
    private final WindowManager windows;
    private final BooleanSupplier allowed;
    private final Function<TextCandidate,String> english;
    private final Handler main=new Handler(Looper.getMainLooper());
    private final ThreadPoolExecutor worker=new ThreadPoolExecutor(1,1,0L,TimeUnit.MILLISECONDS,
        new ArrayBlockingQueue<>(1),r->{Thread t=new Thread(r,"RootsTweetExpression");t.setDaemon(true);return t;});
    private final Map<String,Marker> markers=new LinkedHashMap<>();
    private Map<String,TextCandidate> visible=Map.of();
    private int windowId=-1;
    private LinearLayout panel,body;
    private TextView subtitle;
    private String selected,selectedEnglish;
    private String lastWindowError="";
    int visibleMarkerCount(){return markers.size();}
    String lastWindowError(){return lastWindowError;}
    private long revision;
    private Future<?> task;
    private boolean destroyed,translating;

    XTweetExpressionOverlay(AccessibilityService service,OverlayPreferences preferences,
                            BooleanSupplier allowed,Function<TextCandidate,String> english){
        this.service=service;this.preferences=preferences;this.allowed=allowed;this.english=english;
        windows=service.getSystemService(WindowManager.class);
    }
    private boolean active(){return !destroyed&&preferences.enabled()&&preferences.tweetOriginalsEnabled()&&allowed.getAsBoolean();}
    private int dp(int n){return Math.max(1,Math.round(n*service.getResources().getDisplayMetrics().density));}
    private AutoInlineThemeService.Palette palette(){return AutoInlineThemeService.resolve(service,preferences.inlineTheme());}
    private static XTweetExpressionPlacement.Box box(Rect r){
        return r==null||r.isEmpty()?null:new XTweetExpressionPlacement.Box(r.left,r.top,r.right,r.bottom);
    }
    private Rect markerBounds(TextCandidate c,Rect viewport,List<XTweetExpressionPlacement.Box> occupied){
        Rect avatar=new Rect(c.avatarBounds);
        if(!avatar.isEmpty())avatar.bottom+=dp(36);
        var placed=XTweetExpressionPlacement.choose(box(c.bounds),box(c.postBounds),box(avatar),box(viewport),dp(32),dp(2),occupied);
        return placed==null?null:new Rect(placed.left(),placed.top(),placed.right(),placed.bottom());
    }
    void reconcile(List<TextCandidate> candidates,int id,Rect viewport,boolean moving){
        if(!active()||id<0){clear();return;}
        // This is a fresh, verified geometry snapshot, including during
        // scroll. Scroll events invalidate old positions before this scan.
        if(windowId!=id){clear();windowId=id;}
        Rect screen=new Rect(viewport);
        var display=service.getResources().getDisplayMetrics();
        if(!screen.intersect(0,0,display.widthPixels,display.heightPixels)){clear();return;}
        int statusId=service.getResources().getIdentifier("status_bar_height","dimen","android");
        if(statusId!=0)screen.top=Math.max(screen.top,service.getResources().getDimensionPixelSize(statusId));
        if(screen.isEmpty()){clear();return;}
        Map<String,TextCandidate> next=new LinkedHashMap<>();
        Map<String,Integer> occurrences=new LinkedHashMap<>();
        // A repeated post may appear in two cards. Identity survives
        // unrelated accessibility node-order changes between scans.
        for(TextCandidate c:candidates){
            if(c.authorName||c.pollOption||c.text.isBlank()||!Rect.intersects(c.bounds,screen))continue;
            int occurrence=occurrences.merge(c.fingerprint,1,Integer::sum);
            next.put(c.fingerprint+":"+occurrence,c);
        }
        visible=next;lastWindowError="";
        if(selected!=null&&!visible.containsKey(selected))dismiss();
        for(String k:new ArrayList<>(markers.keySet()))if(!next.containsKey(k))removeMarker(k);
        List<XTweetExpressionPlacement.Box> occupied=new ArrayList<>();
        for(var entry:next.entrySet()){
            String k=entry.getKey();TextCandidate c=entry.getValue();
            Rect location=markerBounds(c,screen,occupied);
            if(location==null){removeMarker(k);continue;}
            occupied.add(box(location));
            Marker marker=markers.get(k);
            if(marker==null){
                TextView view=label("✦",20,true);
                view.setGravity(Gravity.CENTER);view.setIncludeFontPadding(false);
                styleMarker(view);
                view.setContentDescription("Expression: grow five original works from this post");
                view.setOnLongClickListener(v->{request(k,0);return true;});
                view.setOnClickListener(v->request(k,0));
                WindowManager.LayoutParams params=params(location.width(),location.height(),Gravity.TOP|Gravity.LEFT);
                params.x=location.left;params.y=location.top;params.setTitle("Roots post expression");
                try{windows.addView(view,params);markers.put(k,new Marker(view,params,location));}
                catch(RuntimeException error){lastWindowError=error.getClass().getSimpleName();remove(view);}
            }else{
                styleMarker(marker.view);
                if(!marker.bounds.equals(location)){
                    marker.params.x=location.left;marker.params.y=location.top;
                    marker.params.width=location.width();marker.params.height=location.height();
                    try{windows.updateViewLayout(marker.view,marker.params);marker.bounds=new Rect(location);}
                    catch(RuntimeException error){lastWindowError=error.getClass().getSimpleName();removeMarker(k);}
                }
            }
        }
    }
    private void styleMarker(TextView view){
        var p=palette();
        if(Integer.valueOf(p.background).equals(view.getTag()))return;
        view.setTag(p.background);
        int color=p.background==0xFFFFFFFF?0xFF006C63:0xFF63E6D3;
        android.graphics.drawable.GradientDrawable bg=new android.graphics.drawable.GradientDrawable();
        bg.setColor(p.background);bg.setCornerRadius(dp(7));bg.setStroke(dp(1),color);
        view.setTextColor(color);view.setBackground(bg);
    }
    /** X emits this event only for some native/Compose text implementations.
     * Require a current structural body, exact text, overlapping geometry,
     * and the verified foreground application window. */
    void longClick(AccessibilityEvent event){
        if(!active()||event.isPassword()||event.getWindowId()!=windowId)return;
        AccessibilityNodeInfo node=event.getSource();
        if(node==null)return;
        try{
            if(node.isEditable()||node.isPassword()||!node.isVisibleToUser()||
                node.getPackageName()==null||!XVisibleTextReader.X_PACKAGE.contentEquals(node.getPackageName()))return;
            Rect bounds=new Rect();node.getBoundsInScreen(bounds);
            String text=TextFingerprint.normalized(node.getText()==null?"":node.getText().toString());
            String description=TextFingerprint.normalized(node.getContentDescription()==null?"":node.getContentDescription().toString());
            for(var entry:visible.entrySet()){
                TextCandidate c=entry.getValue();
                if(Rect.intersects(bounds,c.bounds)&&(TextFingerprint.normalized(c.text).equals(text)||
                    TextFingerprint.normalized(c.text).equals(description))){
                    request(entry.getKey(),0);return;
                }
            }
        }finally{node.recycle();}
    }
    private void request(String key,int variation){
        if(!active())return;
        TextCandidate c=visible.get(key);
        if(c==null)return;
        if(key.equals(selected)&&translating)return;
        if(!key.equals(selected)){selectedEnglish=null;translating=false;}
        cancelTask();
        selected=key;
        long generation=++revision;
        showPanel();
        if(panel==null){selected=null;return;}
        subtitle.setText("Growing new writing from this post…");
        body.removeAllViews();
        body.addView(label("Discovering a subject and action in the English text.",14,false));
        String source=selectedEnglish==null?english.apply(c):selectedEnglish;
        if(source==null||source.isBlank()){
            // Explicitly selected post only: use the installed local
            // translator when an English representation is not cached.
            // Do not silently dispatch any text to a desktop.
            subtitle.setText("Preparing English roots on this device…");
            translating=true;
            new LocalPLaMoTranslationProvider(service.getApplicationContext()).translate(
                XTweetOriginals.translationExcerpt(c.text),c.languageHint,"en",(translated,error)->main.post(()->{
                    if(!current(key,generation))return;
                    translating=false;
                    if(error!=null||translated==null||translated.isBlank()){
                        subtitle.setText("English representation unavailable");
                        body.removeAllViews();
                        body.addView(label(error==null?"Local translation returned no text.":error,14,false));
                        body.addView(action("Retry",()->request(key,variation)));
                        return;
                    }
                    selectedEnglish=translated;
                    generate(key,generation,variation,translated);
                }));
            return;
        }
        selectedEnglish=source;
        generate(key,generation,variation,source);
    }
    private void generate(String key,long generation,int variation,String source){
        subtitle.setText("Growing new writing from this post…");
        try{
            task=worker.submit(()->{
                try{
                    List<XTweetOriginals.Work> works=XTweetOriginals.generate(service.getApplicationContext(),source,variation);
                    main.post(()->{
                        if(!current(key,generation))return;
                        render(key,variation,works);
                    });
                }catch(Exception|LinkageError error){
                    String message=error.getMessage();
                    main.post(()->{
                        if(!current(key,generation))return;
                        subtitle.setText("Couldn't grow expressions");
                        body.removeAllViews();
                        body.addView(label(message==null?"Local Expression runtime unavailable.":message,14,false));
                    });
                }
            });
        }catch(java.util.concurrent.RejectedExecutionException busy){
            subtitle.setText("Local expression worker is busy");
        }
    }
    private boolean current(String key,long generation){
        if(revision!=generation||!key.equals(selected)||panel==null)return false;
        if(!active()||!visible.containsKey(key)){dismiss();return false;}
        return true;
    }
    private void render(String key,int variation,List<XTweetOriginals.Work> works){
        XTweetOriginals.Work first=works.get(0);
        subtitle.setText("Roots: "+first.subject()+" · "+first.verb()+
            (first.object().isBlank()?"":" · "+first.object())+"   |   Original works");
        body.removeAllViews();
        for(XTweetOriginals.Work work:works){
            LinearLayout row=new LinearLayout(service);row.setOrientation(LinearLayout.VERTICAL);
            row.setPadding(dp(8),dp(9),dp(8),dp(9));
            row.addView(label(XTweetOriginals.label(work.style()),13,true));
            TextView writing=label(work.text(),16,false);writing.setPadding(0,dp(4),0,dp(5));row.addView(writing);
            if(!work.growth().isBlank())row.addView(label("Grown concept: "+work.growth(),12,false));
            TextView copy=action("Copy original",()->{
                ClipboardManager clipboard=service.getSystemService(ClipboardManager.class);
                if(clipboard!=null)clipboard.setPrimaryClip(ClipData.newPlainText("Roots original expression",work.text()));
            });
            row.addView(copy);body.addView(row);
            View rule=new View(service);rule.setBackgroundColor(palette().controlForeground);
            rule.setAlpha(.25f);body.addView(rule,new LinearLayout.LayoutParams(-1,dp(1)));
        }
        body.addView(action("Grow another set",()->request(key,(variation+1)%1000000)));
    }
    private TextView label(String text,int size,boolean bold){
        TextView v=new TextView(service);v.setText(text);v.setTextSize(size);
        v.setTextColor(palette().foreground);
        if(bold)v.setTypeface(android.graphics.Typeface.DEFAULT,android.graphics.Typeface.BOLD);
        return v;
    }
    private TextView action(String text,Runnable run){
        TextView v=label(text,14,true);v.setGravity(Gravity.CENTER_VERTICAL);
        v.setMinHeight(dp(40));v.setPadding(dp(10),dp(6),dp(10),dp(6));
        v.setOnClickListener(w->run.run());return v;
    }
    private WindowManager.LayoutParams params(int width,int height,int gravity){
        WindowManager.LayoutParams p=new WindowManager.LayoutParams(width,height,
            WindowManager.LayoutParams.TYPE_ACCESSIBILITY_OVERLAY,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE|WindowManager.LayoutParams.FLAG_NOT_TOUCH_MODAL|
            WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN,PixelFormat.TRANSLUCENT);
        p.gravity=gravity;return p;
    }
    private void showPanel(){
        if(panel!=null)return;
        LinearLayout next=new LinearLayout(service);next.setOrientation(LinearLayout.VERTICAL);
        next.setBackgroundColor(palette().background);next.setPadding(dp(14),dp(10),dp(14),dp(12));
        LinearLayout header=new LinearLayout(service);header.setGravity(Gravity.CENTER_VERTICAL);
        header.addView(label("Original expressions",19,true),new LinearLayout.LayoutParams(0,-2,1));
        header.addView(action("Close",this::dismiss));next.addView(header);
        subtitle=label("",13,false);next.addView(subtitle);
        ScrollView scroll=new ScrollView(service);body=new LinearLayout(service);body.setOrientation(LinearLayout.VERTICAL);
        scroll.addView(body);next.addView(scroll,new LinearLayout.LayoutParams(-1,0,1));
        var d=service.getResources().getDisplayMetrics();
        WindowManager.LayoutParams p=params(Math.max(dp(180),d.widthPixels-dp(20)),
            Math.min(dp(560),d.heightPixels*2/3),Gravity.BOTTOM|Gravity.CENTER_HORIZONTAL);
        p.y=dp(28);
        try{windows.addView(next,p);panel=next;}
        catch(RuntimeException ignored){body=null;subtitle=null;}
    }
    private void cancelTask(){
        if(task!=null){task.cancel(true);task=null;}
        worker.purge();
    }
    private void remove(View view){
        if(view!=null)try{windows.removeViewImmediate(view);}catch(RuntimeException ignored){}
    }
    private void removeMarker(String key){
        Marker m=markers.remove(key);if(m!=null)remove(m.view);
    }
    private void dismiss(){
        ++revision;cancelTask();remove(panel);panel=null;body=null;subtitle=null;selected=null;selectedEnglish=null;translating=false;
    }
    void clear(){
        dismiss();for(Marker m:markers.values())remove(m.view);
        markers.clear();visible=Map.of();windowId=-1;lastWindowError="";
    }
    void destroy(){destroyed=true;clear();worker.shutdownNow();}
    private static final class Marker {
        final TextView view;final WindowManager.LayoutParams params;Rect bounds;
        Marker(TextView view,WindowManager.LayoutParams params,Rect bounds){
            this.view=view;this.params=params;this.bounds=new Rect(bounds);
        }
    }
}
