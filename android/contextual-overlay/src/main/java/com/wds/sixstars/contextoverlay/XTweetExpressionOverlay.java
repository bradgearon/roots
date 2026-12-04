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
    private String selected;
    private long revision;
    private Future<?> task;
    private boolean destroyed;

    XTweetExpressionOverlay(AccessibilityService service,OverlayPreferences preferences,
                            BooleanSupplier allowed,Function<TextCandidate,String> english){
        this.service=service;this.preferences=preferences;this.allowed=allowed;this.english=english;
        windows=service.getSystemService(WindowManager.class);
    }
    private boolean active(){return !destroyed&&preferences.enabled()&&preferences.tweetOriginalsEnabled()&&allowed.getAsBoolean();}
    private int dp(int n){return Math.max(1,Math.round(n*service.getResources().getDisplayMetrics().density));}
    private AutoInlineThemeService.Palette palette(){return AutoInlineThemeService.resolve(service,preferences.inlineTheme());}
    private static String key(TextCandidate c){return c.fingerprint+":"+c.order;}
    private static boolean body(TextCandidate c){
        return !c.authorName&&!c.pollOption&&!c.text.isBlank()&&
            (c.knownPostTextId||(c.hasPostContainer&&!c.fromDescription&&c.bodyScore>=110));
    }
    private boolean exposed(Rect bounds){
        var d=service.getResources().getDisplayMetrics();
        return bounds.left>=0&&bounds.right<=d.widthPixels&&bounds.bottom>dp(24)&&
            bounds.top<d.heightPixels-dp(24)&&bounds.width()>dp(20)&&bounds.height()>0;
    }
    private Rect markerBounds(TextCandidate c){
        var d=service.getResources().getDisplayMetrics();
        int width=dp(30),height=dp(30);
        int y=Math.min(c.bounds.bottom-height,d.heightPixels-height-dp(24));
        if(y<Math.max(c.bounds.top,dp(24)))return null;
        // First try a genuine margin on the right; otherwise the left body
        // gutter. Avoid the avatar and reserve the name-details control area.
        int right=c.bounds.right+dp(2);
        if(right+width<=d.widthPixels-dp(2))return new Rect(right,y,right+width,y+height);
        int left=c.bounds.left-width-dp(3);
        if(left<dp(2))return null;
        Rect box=new Rect(left,y,left+width,y+height);
        if(!c.avatarBounds.isEmpty()){
            Rect reserved=new Rect(c.avatarBounds);
            reserved.bottom+=dp(38);
            if(Rect.intersects(box,reserved))return null;
        }else if(c.hasPostContainer&&y<c.postBounds.top+dp(85))return null;
        return box;
    }
    void reconcile(List<TextCandidate> candidates,int id,boolean moving){
        if(!active()||id<0||moving){clear();return;}
        if(windowId!=id){clear();windowId=id;}
        Map<String,TextCandidate> next=new LinkedHashMap<>();
        for(TextCandidate c:candidates)if(body(c)&&exposed(c.bounds))next.put(key(c),c);
        visible=next;
        if(selected!=null&&!visible.containsKey(selected))dismiss();
        for(String k:new ArrayList<>(markers.keySet()))if(!next.containsKey(k))removeMarker(k);
        for(var entry:next.entrySet()){
            String k=entry.getKey();TextCandidate c=entry.getValue();
            Rect box=markerBounds(c);
            if(box==null){removeMarker(k);continue;}
            Marker marker=markers.get(k);
            if(marker==null){
                TextView view=label("✦",17,true);
                view.setGravity(Gravity.CENTER);view.setBackgroundColor(palette().background);
                view.setContentDescription("Hold for five original expressions inspired by this post");
                view.setOnLongClickListener(v->{request(k,0);return true;});
                view.setOnClickListener(v->request(k,0));
                WindowManager.LayoutParams params=params(box.width(),box.height(),Gravity.TOP|Gravity.LEFT);
                params.x=box.left;params.y=box.top;
                try{windows.addView(view,params);markers.put(k,new Marker(view,params,box));}
                catch(RuntimeException ignored){}
            }else if(!marker.bounds.equals(box)){
                marker.params.x=box.left;marker.params.y=box.top;
                try{windows.updateViewLayout(marker.view,marker.params);marker.bounds=new Rect(box);}
                catch(RuntimeException ignored){removeMarker(k);}
            }
        }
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
        cancelTask();
        selected=key;
        long generation=++revision;
        showPanel();
        if(panel==null){selected=null;return;}
        subtitle.setText("Growing new writing from this post…");
        body.removeAllViews();
        body.addView(label("Discovering a subject and action in the English text.",14,false));
        String source=english.apply(c);
        if(source==null||source.isBlank()){
            subtitle.setText("English text needed");
            body.removeAllViews();
            body.addView(label("Translate this post to English first. Original expressions use the local English dictionary; this action does not send the post to another device.",14,false));
            return;
        }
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
        ++revision;cancelTask();remove(panel);panel=null;body=null;subtitle=null;selected=null;
    }
    void clear(){
        dismiss();for(Marker m:markers.values())remove(m.view);
        markers.clear();visible=Map.of();windowId=-1;
    }
    void destroy(){destroyed=true;clear();worker.shutdownNow();}
    private static final class Marker {
        final TextView view;final WindowManager.LayoutParams params;Rect bounds;
        Marker(TextView view,WindowManager.LayoutParams params,Rect bounds){
            this.view=view;this.params=params;this.bounds=new Rect(bounds);
        }
    }
}
