package com.wds.sixstars.contextoverlay;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.Intent;
import android.graphics.Rect;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.view.*;
import android.widget.*;
import android.text.TextUtils;
import com.wds.sixstars.contextoverlay.tree.TreeActivity;
import java.util.*;
import java.util.concurrent.*;

/** Two full feed viewports at most. No preview strips, no mandatory release snap. */
final class SpatialTimelineDemo {
    static final boolean ENABLED=true;
    private static final int ROW_DP=172,CUE_DP=26,ZONE_DP=38,CUE_MS=180,IDLE_MS=350;
    private static final int SOCIAL=SpatialFeedSpace.SOCIAL,CONTENT=SpatialFeedSpace.CONTENT;
    private final Activity activity;
    private final Handler ui=new Handler(Looper.getMainLooper());
    private final ThreadPoolExecutor loader=new ThreadPoolExecutor(1,1,0L,TimeUnit.MILLISECONDS,new LinkedBlockingQueue<>());
    private final ExecutorService explorer=Executors.newSingleThreadExecutor();
    private final ArrayDeque<SpatialFeedSpace.Trail> history=new ArrayDeque<>();
    private SpatialFeedSpace.Index index;
    private FrameLayout body;
    private View topCue,bottomCue,edge;
    private Screen current,incoming;
    private PostCell cueCell;
    private TextView subtitle;
    private Future<?> preparation;
    private SpatialFeedSpace.Target target;
    private int anchor=-1,generation,axis,direction;
    private float progress;
    private final OverScroller momentum;
    private int flingX,flingAxis;
    private boolean gliding,horizontalTouch;
    private final Runnable momentumFrame=this::advanceMomentum;
    private boolean closed,resumed,scrolling,ready,idleElapsed;
    private final Map<Integer,Prepared> prepared=new HashMap<>();
    private final Runnable cue=this::discover,idle=this::arm;
    private record Prepared(SpatialFeedSpace.Target target,SpatialFeedSpace.Space space,int page,List<SpatialSampleStore.Post> posts){}

    SpatialTimelineDemo(Activity activity,Bundle saved){
        this.activity=activity;
        momentum=new OverScroller(activity);
        LinearLayout shell=RootsUi.shell(activity);
        LinearLayout header=new LinearLayout(activity);header.setGravity(Gravity.CENTER_VERTICAL);header.setPadding(dp(14),dp(5),dp(10),dp(3));
        LinearLayout labels=RootsUi.column(activity);
        labels.addView(RootsUi.text(activity,"Roots",25,RootsUi.TEXT,true));
        subtitle=RootsUi.text(activity,"Spatial timeline · fictional sample",12,RootsUi.ACCENT,false);labels.addView(subtitle);
        header.addView(labels,new LinearLayout.LayoutParams(0,-2,1));
        TextView menu=RootsUi.action(activity,"☰",this::menu);menu.setContentDescription("Roots tools");header.addView(menu,new LinearLayout.LayoutParams(dp(52),-2));shell.addView(header);
        body=new GestureBody();body.setClipChildren(true);
        int first=saved==null?0:saved.getInt("spatial.position",0),offset=saved==null?0:saved.getInt("spatial.offset",0);
        SpatialFeedSpace.Key savedKey=saved==null?SpatialFeedSpace.ROOT:new SpatialFeedSpace.Key(saved.getInt("spatial.kind",0),saved.getString("spatial.key",""));
        current=new Screen(SpatialFeedSpace.HOME_SPACE,savedKey.equals(SpatialFeedSpace.ROOT)?first:0,savedKey.equals(SpatialFeedSpace.ROOT)?offset:0,null);body.addView(current.list,new FrameLayout.LayoutParams(-1,-1));
        topCue=makeCue();bottomCue=makeCue();
        edge=new View(activity);edge.setBackgroundColor(0x554b8584);edge.setVisibility(View.GONE);edge.setImportantForAccessibility(View.IMPORTANT_FOR_ACCESSIBILITY_NO);
        body.addView(edge,new FrameLayout.LayoutParams(dp(2),-1));
        shell.addView(body,new LinearLayout.LayoutParams(-1,0,1));shell.addView(RootsUi.navigation(activity,false));activity.setContentView(shell);
        current.start();
        explorer.execute(()->{
            SpatialFeedSpace.Index built=SpatialFeedSpace.Index.build();
            ui.post(()->{
                if(closed)return;index=built;
                if(!savedKey.equals(SpatialFeedSpace.ROOT)&&index.get(savedKey)!=null&&current.space.key.equals(SpatialFeedSpace.ROOT))
                    replace(new SpatialFeedSpace.State(savedKey,first,offset));
                else scheduleIdle();
            });
        });
    }
    private int dp(int n){return RootsUi.dp(activity,n);}
    private View makeCue(){
        View v=new View(activity);v.setBackground(RootsUi.rounded(activity,RootsUi.MUTED,2,0));v.setVisibility(View.GONE);
        v.setImportantForAccessibility(View.IMPORTANT_FOR_ACCESSIBILITY_NO);
        body.addView(v,new FrameLayout.LayoutParams(dp(CUE_DP),dp(2),Gravity.TOP|Gravity.CENTER_HORIZONTAL));return v;
    }
    void resume(){resumed=true;scheduleIdle();}
    void pause(){resumed=false;stopMomentum();horizontalTouch=false;((GestureBody)body).resetTouch();cancelIdle();clearDiscovery();discardIncoming();}
    void close(){closed=true;pause();current.dispose();loader.shutdownNow();explorer.shutdownNow();ui.removeCallbacksAndMessages(null);}
    void save(Bundle out){var state=current.state();out.putInt("spatial.position",state.first());out.putInt("spatial.offset",state.offset());out.putInt("spatial.kind",state.key().kind());out.putString("spatial.key",state.key().value());}
    boolean back(){
        stopMomentum();horizontalTouch=false;
        if(incoming!=null){discardIncoming();scheduleIdle();return true;}
        if(!history.isEmpty()){replace(history.removeLast().prior());return true;}
        return false;
    }
    private void menu(){
        stopMomentum();scheduleIdle();
        String[] labels={"Restart sample timeline","Roots Tree (separate live tool)","Roots Mesh","Lotuses","Expression","Inference history","Settings"};
        new AlertDialog.Builder(activity).setTitle("Roots tools").setItems(labels,(d,i)->{
            switch(i){
                case 0 -> {history.clear();replace(new SpatialFeedSpace.State(SpatialFeedSpace.ROOT,0,0));}
                case 1 -> launch(TreeActivity.class);case 2 -> launch(MeshActivity.class);case 3 -> launch(CognitiveLotusActivity.class);
                case 4 -> launch(ExpressionActivity.class);case 5 -> launch(InferenceHistoryActivity.class);case 6 -> launch(OverlayTranslationSettingsActivity.class);
            }
        }).show();
    }
    private void launch(Class<?> c){activity.startActivity(new Intent(activity,c));}
    private void updateSubtitle(){subtitle.setText(current.space.key.equals(SpatialFeedSpace.ROOT)?"Spatial timeline · fictional sample":current.space.key.value()+" · fictional sample");}
    private void replace(SpatialFeedSpace.State state){
        stopMomentum();horizontalTouch=false;discardIncoming();clearDiscovery();cancelIdle();
        SpatialFeedSpace.Space s=state.key().equals(SpatialFeedSpace.ROOT)?SpatialFeedSpace.HOME_SPACE:index==null?null:index.get(state.key());
        if(s==null)return;
        current.dispose();body.removeView(current.list);
        current=new Screen(s,state.first(),state.offset(),null);body.addView(current.list,0,new FrameLayout.LayoutParams(-1,-1));current.start();
        scrolling=false;updateSubtitle();scheduleIdle();
    }
    private void cancelIdle(){ui.removeCallbacks(cue);ui.removeCallbacks(idle);}
    private void scheduleIdle(){
        cancelIdle();if(resumed&&!closed&&!scrolling&&!gliding&&!horizontalTouch&&incoming==null&&index!=null&&anchor<0){
            idleElapsed=false;ui.postDelayed(cue,CUE_MS);ui.postDelayed(idle,IDLE_MS);
        }
    }
    private void clearDiscovery(){
        generation++;anchor=-1;ready=false;idleElapsed=false;prepared.clear();
        if(preparation!=null){preparation.cancel(true);preparation=null;}
        if(cueCell!=null){cueCell.nudge(false,false);cueCell=null;}
        for(View v:new View[]{topCue,bottomCue}){v.animate().cancel();v.setVisibility(View.GONE);}
    }
    private void onMovement(Screen screen){
        if(screen!=current||incoming!=null||gliding||horizontalTouch)return;
        clearDiscovery();if(!scrolling)scheduleIdle();
    }
    private void discover(){
        if(closed||!resumed||scrolling||gliding||horizontalTouch||incoming!=null||anchor>=0||index==null)return;
        float best=Float.MAX_VALUE;int pos=-1;
        for(int i=0;i<current.list.getChildCount();i++){
            View v=current.list.getChildAt(i);int p=current.list.getFirstVisiblePosition()+i;
            if(!(v instanceof PostCell)||current.cached(p)==null||v.getTop()<0||v.getBottom()>body.getHeight())continue;
            float d=Math.abs((v.getTop()+v.getBottom())/2f-body.getHeight()/2f);if(d<best){best=d;pos=p;}
        }
        if(pos>=0)discoverAt(pos);
    }
    private PostCell anchorCell(){
        if(anchor<0||anchor>=current.space.size())return null;
        View v=current.list.getChildAt(anchor-current.list.getFirstVisiblePosition());
        return v instanceof PostCell&&((PostCell)v).boundId==current.space.idAt(anchor)?(PostCell)v:null;
    }
    private void showCue(View bar,int y){
        bar.animate().cancel();bar.setTranslationY(y);bar.setAlpha(0f);bar.setVisibility(View.VISIBLE);bar.animate().alpha(.38f).setDuration(120).start();
    }
    private void discoverAt(int position){
        if(index==null||position<0||position>=current.space.size())return;
        clearDiscovery();anchor=position;PostCell c=anchorCell();if(c==null){anchor=-1;return;}
        cueCell=c;c.nudge(true,true);showCue(topCue,c.getTop()+dp(3));showCue(bottomCue,c.getBottom()-dp(5));
        final int ticket=generation;final var ix=index;final var key=current.space.key;final int id=current.space.idAt(position);
        final List<SpatialFeedSpace.Trail> trail=new ArrayList<>(history);
        preparation=explorer.submit(()->{
            Map<Integer,Prepared> result=new HashMap<>();var identity=SpatialSampleStore.identity(id);
            for(int a:new int[]{SOCIAL,CONTENT})for(int d:new int[]{-1,1}){
                if(Thread.currentThread().isInterrupted())return;
                var t=SpatialFeedSpace.target(ix,key,identity,a,d,trail);
                if(t==null)continue;var s=ix.get(t.state().key());if(s==null)continue;
                int page=t.state().first()/SpatialSampleStore.PAGE;
                result.put(a*10+d,new Prepared(t,s,page,s.page(page)));
            }
            ui.post(()->{if(closed||ticket!=generation||incoming!=null)return;prepared.putAll(result);preparation=null;});
        });
    }
    private void arm(){
        if(closed||!resumed||scrolling||gliding||horizontalTouch||incoming!=null)return;
        if(anchor<0)discover();idleElapsed=true;
        if(anchorCell()==null)return;ready=true;
        for(View v:new View[]{topCue,bottomCue})if(v.getVisibility()==View.VISIBLE)v.animate().alpha(.62f).setDuration(80).start();
    }
    private int zone(float y){
        if(!ready)return 0;PostCell c=anchorCell();if(c==null)return 0;
        if(y>=c.getTop()-dp(8)&&y<=c.getTop()+dp(ZONE_DP))return SOCIAL;
        if(y>=c.getBottom()-dp(ZONE_DP)&&y<=c.getBottom()+dp(8))return CONTENT;
        return 0;
    }
    private void explicitExplore(int position){
        if(index==null)return;
        cancelIdle();discoverAt(position);arm();
        new AlertDialog.Builder(activity).setItems(new String[]{"Explore community","Explore content"},(d,i)->{
            if(begin(i==0?SOCIAL:CONTENT,-1,position)){progress=body.getWidth();drawPeel();promote();scheduleIdle();}
        }).show();
    }
    private boolean begin(int a,int d,int position){
        if(index==null||body.getWidth()==0||current.space.size()==0)return false;
        int p=Math.max(0,Math.min(position,current.space.size()-1));
        Prepared pre=position==anchor?prepared.get(a*10+d):null;
        SpatialFeedSpace.Target t=pre==null?SpatialFeedSpace.target(index,current.space.key,SpatialSampleStore.identity(current.space.idAt(p)),a,d,new ArrayList<>(history)):pre.target();
        if(t==null)return false;SpatialFeedSpace.Space s=index.get(t.state().key());if(s==null||s.size()==0)return false;
        clearDiscovery();cancelIdle();axis=a;direction=d;target=t;progress=0;
        incoming=new Screen(s,t.state().first(),t.state().offset(),pre);
        // Destination is full width from the beginning, clipped without scaling or reflow.
        body.addView(incoming.list,new FrameLayout.LayoutParams(-1,-1));incoming.list.setImportantForAccessibility(View.IMPORTANT_FOR_ACCESSIBILITY_NO_HIDE_DESCENDANTS);
        incoming.list.setClipBounds(new Rect(0,0,0,body.getHeight()));
        incoming.start();edge.bringToFront();drawPeel();return true;
    }
    private void drawPeel(){
        if(incoming==null)return;int w=body.getWidth(),h=body.getHeight(),p=SpatialFeedSpace.boundary(progress,w);
        incoming.list.setClipBounds(new Rect(0,0,p,h));
        // A leftward finger exposes destination x=0 at the left edge.
        // A rightward finger also exposes destination x=0, but from the right edge.
        incoming.list.setTranslationX(direction<0?0:w-p);
        edge.setTranslationX(direction<0?p:w-p);edge.setVisibility(p>0&&p<w?View.VISIBLE:View.GONE);edge.bringToFront();
    }
    private void discardIncoming(){
        if(incoming!=null){incoming.dispose();body.removeView(incoming.list);incoming=null;}
        progress=0;target=null;if(edge!=null)edge.setVisibility(View.GONE);
    }
    private void promote(){
        if(incoming==null)return;
        if(target.returning()){if(!history.isEmpty())history.removeLast();}
        else {if(history.size()>=64)history.removeFirst();history.addLast(new SpatialFeedSpace.Trail(current.state(),axis,direction));}
        current.dispose();body.removeView(current.list);current=incoming;incoming=null;
        current.list.setTranslationX(0);current.list.setClipBounds(null);current.list.setImportantForAccessibility(View.IMPORTANT_FOR_ACCESSIBILITY_AUTO);
        progress=0;target=null;edge.setVisibility(View.GONE);scrolling=false;current.window(current.state().first(),5);updateSubtitle();
    }
    /** Apply signed pixel motion to the same reveal for both touch and fling.
     * Return false at a real graph boundary (or a pathological event) to stop momentum. */
    private boolean drag(float delta,int a,int startingPosition){
        int w=body.getWidth();if(w<=0)return false;
        if(delta==0)return true;
        float remaining=delta;int pos=startingPosition;
        for(int guard=0;guard<8&&Math.abs(remaining)>.01f;guard++){
            if(incoming==null&&!begin(a,remaining<0?-1:1,pos))return false;
            float before=progress;progress=SpatialFeedSpace.advance(progress,remaining,direction,w);
            remaining-=(progress-before)*direction;drawPeel();
            if(progress>=w){promote();pos=current.state().first();continue;}
            if(progress<=0){discardIncoming();pos=current.state().first();continue;}
            return true;
        }
        return Math.abs(remaining)<=.01f;
    }
    private boolean stopMomentum(){
        boolean was=gliding;gliding=false;
        if(body!=null)body.removeCallbacks(momentumFrame);
        // forceFinished preserves the rendered coordinate, unlike abortAnimation's jump to final X.
        momentum.forceFinished(true);return was;
    }
    private void startMomentum(int a,int velocity){
        stopMomentum();if(closed||!resumed||a==0||velocity==0){scheduleIdle();return;}
        cancelIdle();flingAxis=a;flingX=0;gliding=true;
        // A virtual unbounded horizontal coordinate drives the graph, not a single page.
        // These large coordinate bounds protect integer arithmetic only.
        momentum.fling(0,0,velocity,0,-(1<<28),1<<28,0,0);
        body.postOnAnimation(momentumFrame);
    }
    private void advanceMomentum(){
        if(!gliding||closed||!resumed)return;
        if(momentum.computeScrollOffset()){
            int x=momentum.getCurrX(),delta=x-flingX;flingX=x;
            if(delta!=0&&!drag(delta,flingAxis,current.state().first())){stopMomentum();scheduleIdle();return;}
            if(!momentum.isFinished()){body.postOnAnimation(momentumFrame);return;}
        }
        stopMomentum();scheduleIdle();
    }
    private void selectVisible(float x){
        if(incoming==null)return;
        if(SpatialFeedSpace.revealed(x,progress,body.getWidth(),direction))promote();else discardIncoming();
        scheduleIdle();
    }
    private void openPost(SpatialSampleStore.Post p){
        if(p==null)return;
        new AlertDialog.Builder(activity).setTitle(p.author()+" · "+p.topic()).setMessage(p.body()+(p.localized().isEmpty()?"":"\n\nEnglish: "+p.localized())+"\n\n"+p.community()+" · "+p.understanding()+"\nFictional sample record").setPositiveButton("Close",null).show();
    }
    /** Per-screen cache. Incoming is only a second bounded window; removed screens release references. */
    private final class Screen{
        final SpatialFeedSpace.Space space;final ListView list;final Map<Integer,List<SpatialSampleStore.Post>> pages=new HashMap<>();
        final LinkedHashSet<Integer> wanted=new LinkedHashSet<>();
        final int initial,offset;int inFlight=-1,lastFirst=-1,lastTop=Integer.MIN_VALUE;volatile boolean disposed;
        Future<?> pageRead;
        Screen(SpatialFeedSpace.Space space,int first,int offset,Prepared seed){
            this.space=space;this.initial=Math.max(0,Math.min(first,space.size()-1));this.offset=offset;
            if(seed!=null)pages.put(seed.page(),seed.posts());
            list=new ListView(activity);list.setBackgroundColor(RootsUi.BG);list.setDivider(null);list.setSelector(android.R.color.transparent);
            list.setPadding(dp(8),0,dp(8),0);list.setClipToPadding(false);list.setAdapter(new BaseAdapter(){
                @Override public int getCount(){return space.size();}
                @Override public Object getItem(int p){return cached(p);}
                @Override public long getItemId(int p){return space.idAt(p);}
                @Override public boolean hasStableIds(){return true;}
                @Override public View getView(int p,View convert,ViewGroup parent){PostCell v=convert instanceof PostCell?(PostCell)convert:new PostCell();v.bind(space.idAt(p),cached(p));return v;}
            });
            list.setOnItemClickListener((parent,view,p,id)->{if(Screen.this==current&&incoming==null)openPost(cached(p));});
            list.setOnItemLongClickListener((parent,view,p,id)->{if(Screen.this!=current||incoming!=null)return false;explicitExplore(p);return true;});
            list.setOnScrollListener(new AbsListView.OnScrollListener(){
                @Override public void onScrollStateChanged(AbsListView v,int state){
                    if(Screen.this!=current||incoming!=null||gliding||horizontalTouch)return;
                    scrolling=state!=SCROLL_STATE_IDLE;if(scrolling){cancelIdle();clearDiscovery();}else scheduleIdle();
                }
                @Override public void onScroll(AbsListView v,int first,int visible,int total){
                    if(disposed||visible==0)return;window(first,visible);
                    View child=list.getChildAt(0);int y=child==null?0:child.getTop();
                    if(first!=lastFirst||y!=lastTop){lastFirst=first;lastTop=y;onMovement(Screen.this);}
                }
            });
        }
        void start(){window(initial,5);list.setSelectionFromTop(initial,offset);}
        SpatialFeedSpace.State state(){View v=list.getChildAt(0);return new SpatialFeedSpace.State(space.key,v==null?initial:list.getFirstVisiblePosition(),v==null?offset:v.getTop());}
        void dispose(){disposed=true;if(pageRead!=null){pageRead.cancel(true);pageRead=null;loader.purge();}pages.clear();wanted.clear();}
        SpatialSampleStore.Post cached(int p){
            if(p<0||p>=space.size())return null;List<SpatialSampleStore.Post> a=pages.get(p/SpatialSampleStore.PAGE);
            return a==null?null:a.get(p%SpatialSampleStore.PAGE);
        }
        void window(int first,int visible){
            if(disposed||space.size()==0)return;
            int last=(space.size()-1)/SpatialSampleStore.PAGE,f=first/SpatialSampleStore.PAGE,l=Math.min(last,(first+Math.max(1,visible)-1)/SpatialSampleStore.PAGE);
            wanted.clear();for(int p=f;p<=l&&wanted.size()<SpatialSampleStore.CACHE_PAGES;p++)wanted.add(p);
            for(int d=1;d<=3&&wanted.size()<SpatialSampleStore.CACHE_PAGES;d++){
                if(l+d<=last)wanted.add(l+d);if(f-d>=0&&wanted.size()<SpatialSampleStore.CACHE_PAGES)wanted.add(f-d);
            }
            pages.keySet().retainAll(wanted);pump();
        }
        void pump(){
            if(closed||disposed||inFlight>=0)return;int p=-1;for(int n:wanted)if(!pages.containsKey(n)){p=n;break;}if(p<0)return;
            final int page=p;inFlight=p;
            pageRead=loader.submit(()->{if(disposed||Thread.currentThread().isInterrupted())return;var result=space.page(page);if(disposed||Thread.currentThread().isInterrupted())return;ui.post(()->{
                if(closed||disposed)return;inFlight=-1;pageRead=null;
                if(wanted.contains(page)){
                    pages.put(page,result);
                    for(int i=0;i<list.getChildCount();i++){
                        int pos=list.getFirstVisiblePosition()+i;View v=list.getChildAt(i);
                        if(pos<space.size()&&pos/SpatialSampleStore.PAGE==page&&v instanceof PostCell)((PostCell)v).bind(space.idAt(pos),cached(pos));
                    }
                    if(Screen.this==current&&anchor<0&&!scrolling&&incoming==null)scheduleIdle();
                }
                pump();
            });});
        }
    }
    private final class PostCell extends LinearLayout{
        final TextView title,meta,text,footer;
        int boundId=-1;
        PostCell(){
            super(activity);setOrientation(VERTICAL);setPadding(dp(12),dp(9),dp(12),dp(7));
            setLayoutParams(new AbsListView.LayoutParams(-1,dp(ROW_DP)));
            setBackground(RootsUi.rounded(activity,RootsUi.CARD,10,RootsUi.STROKE));
            title=RootsUi.text(activity,"",15,RootsUi.TEXT,true);title.setSingleLine(true);title.setEllipsize(TextUtils.TruncateAt.END);addView(title);
            meta=RootsUi.text(activity,"",12,RootsUi.ACCENT,false);meta.setSingleLine(true);meta.setEllipsize(TextUtils.TruncateAt.END);addView(meta);
            text=RootsUi.text(activity,"",15,RootsUi.TEXT,false);text.setMaxLines(4);text.setEllipsize(TextUtils.TruncateAt.END);text.setPadding(0,dp(5),0,dp(4));addView(text,new LinearLayout.LayoutParams(-1,0,1));
            footer=RootsUi.text(activity,"",11,RootsUi.MUTED,false);footer.setSingleLine(true);footer.setEllipsize(TextUtils.TruncateAt.END);addView(footer);
        }
        void nudge(boolean above,boolean below){
            title.animate().cancel();footer.animate().cancel();
            title.animate().translationX(above?dp(5):0).setDuration(120).start();
            footer.animate().translationX(below?dp(5):0).setDuration(120).start();
        }
        void bind(int id,SpatialSampleStore.Post p){
            if(boundId!=id){title.animate().cancel();footer.animate().cancel();title.setTranslationX(0);footer.setTranslationX(0);boundId=id;}
            if(p==null){title.setText("Loading sample…");meta.setText("");text.setText("");footer.setText("");return;}
            title.setText(p.author()+"  "+p.handle());
            meta.setText(p.community()+" · "+p.topic());
            text.setText(p.display());
            long minutes=(SpatialSampleStore.EPOCH-p.observedMs())/60000L;
            String age=minutes<60?minutes+"m":minutes<1440?minutes/60+"h":minutes/1440+"d";
            footer.setText("♡ "+p.likes()+"   ↩ "+p.replies()+"   ↻ "+p.reposts()+"   · "+p.language().toUpperCase(Locale.ROOT)+" · "+age);
        }
    }

    /** Continuous horizontal gesture with platform velocity sampling and native spline deceleration. */
    private final class GestureBody extends FrameLayout{
        float downX,downY,lastX;long downTime;int candidate,start,gestureAxis;
        boolean horizontal,forward,split,multi,interrupted;
        VelocityTracker velocity;
        final ViewConfiguration configuration=ViewConfiguration.get(activity);
        final int slop=configuration.getScaledTouchSlop();
        final int minFling=configuration.getScaledMinimumFlingVelocity(),maxFling=configuration.getScaledMaximumFlingVelocity();
        GestureBody(){super(activity);}
        private void releaseVelocity(){if(velocity!=null){velocity.recycle();velocity=null;}}
        void resetTouch(){releaseVelocity();horizontal=false;forward=false;split=false;multi=false;interrupted=false;candidate=0;}
        @Override public boolean dispatchTouchEvent(MotionEvent event){
            int action=event.getActionMasked();
            if(action==MotionEvent.ACTION_DOWN){
                boolean caught=stopMomentum();resetTouch();horizontalTouch=false;interrupted=caught;
                downX=lastX=event.getX();downY=event.getY();downTime=event.getDownTime();
                // Grabbing a glide at an exact full-screen boundary still continues the same axis.
                split=incoming!=null||caught;
                candidate=split?(caught?flingAxis:axis):zone(downY);
                start=split?current.state().first():anchor;gestureAxis=candidate;
                if(candidate!=0){velocity=VelocityTracker.obtain();velocity.addMovement(event);}
                if(split){cancelIdle();return true;}
            }else if(velocity!=null)velocity.addMovement(event);
            if(action==MotionEvent.ACTION_POINTER_DOWN){
                multi=true;candidate=0;releaseVelocity();
                if(horizontal||split)return true;
            }
            if(action==MotionEvent.ACTION_MOVE&&!horizontal&&!forward&&!multi){
                int intent=SpatialSwipePolicy.axis(event.getX()-downX,event.getY()-downY,slop);
                if(candidate!=0&&intent==SpatialSwipePolicy.HORIZONTAL&&(split||ready&&zone(downY)==candidate)){
                    // Set the guard before sending CANCEL: ListView may synchronously report IDLE.
                    horizontal=true;horizontalTouch=true;cancelIdle();
                    if(!split){MotionEvent c=MotionEvent.obtain(event);c.setAction(MotionEvent.ACTION_CANCEL);super.dispatchTouchEvent(c);c.recycle();}
                    lastX=downX+Math.copySign(slop,event.getX()-downX);
                }else if(intent==SpatialSwipePolicy.VERTICAL){
                    candidate=0;releaseVelocity();
                    if(split){
                        selectVisible(downX);forward=true;
                        MotionEvent d=MotionEvent.obtain(downTime,event.getEventTime(),MotionEvent.ACTION_DOWN,downX,downY,0);current.list.dispatchTouchEvent(d);d.recycle();
                    }
                }
            }
            if(horizontal){
                if(action==MotionEvent.ACTION_MOVE&&!multi){
                    float x=event.getX();drag(x-lastX,gestureAxis,start);lastX=x;start=current.state().first();
                }
                if(action==MotionEvent.ACTION_UP||action==MotionEvent.ACTION_CANCEL){
                    int v=0;
                    if(action==MotionEvent.ACTION_UP&&!multi&&velocity!=null){
                        velocity.computeCurrentVelocity(1000,maxFling);v=Math.round(velocity.getXVelocity());
                    }
                    releaseVelocity();horizontal=false;horizontalTouch=false;
                    if(SpatialSwipePolicy.shouldFling(v,minFling))startMomentum(gestureAxis,v);else scheduleIdle();
                }
                return true;
            }
            if(forward){
                current.list.dispatchTouchEvent(event);
                if(action==MotionEvent.ACTION_UP||action==MotionEvent.ACTION_CANCEL){forward=false;releaseVelocity();}
                return true;
            }
            if(split){
                if(action==MotionEvent.ACTION_UP||action==MotionEvent.ACTION_CANCEL){
                    // A tap on a moving peel brakes it without accidentally selecting a space.
                    if(action==MotionEvent.ACTION_UP&&!multi&&!interrupted)selectVisible(downX);
                    releaseVelocity();split=false;scheduleIdle();
                }
                return true;
            }
            if(action==MotionEvent.ACTION_UP||action==MotionEvent.ACTION_CANCEL)releaseVelocity();
            return super.dispatchTouchEvent(event);
        }
        @Override protected void onSizeChanged(int w,int h,int oldw,int oldh){
            super.onSizeChanged(w,h,oldw,oldh);
            if(oldw>0&&w!=oldw){stopMomentum();scheduleIdle();}
            if(incoming!=null&&oldw>0){progress=progress*w/oldw;drawPeel();}
        }
    }
}
