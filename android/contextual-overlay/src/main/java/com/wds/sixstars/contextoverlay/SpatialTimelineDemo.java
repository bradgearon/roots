package com.wds.sixstars.contextoverlay;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.Intent;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.view.*;
import android.widget.*;
import android.text.TextUtils;
import com.wds.sixstars.contextoverlay.tree.TreeActivity;
import java.util.*;
import java.util.concurrent.*;

/** A model-free, isolated experimental timeline. All views and cache state belong to the main thread. */
final class SpatialTimelineDemo {
    static final boolean ENABLED=true; // Branch-local experiment; retained production path stays intact.
    private static final int ROW_DP=172, LANE_DP=100, CUE_DP=26, ZONE_DP=38;
    private static final int CUE_MS=180, IDLE_MS=350, SOCIAL=1, CONTENT=2;
    private final Activity activity;
    private final Handler ui=new Handler(Looper.getMainLooper());
    private final ExecutorService loader=Executors.newSingleThreadExecutor();
    private final ThreadPoolExecutor explorer=new ThreadPoolExecutor(1,1,0L,TimeUnit.MILLISECONDS,new LinkedBlockingQueue<>());
    private final Map<Integer,List<SpatialSampleStore.Post>> pages=new HashMap<>();
    private final LinkedHashSet<Integer> wanted=new LinkedHashSet<>();
    private final ArrayDeque<Integer> history=new ArrayDeque<>();
    private ListView feed;
    private FrameLayout body;
    private LinearLayout top,bottom;
    private View topCue,bottomCue;
    private PostCell cueCell;
    private SpatialSampleStore.Neighbors prepared;
    private HorizontalScrollView activeScroll;
    private int requestedLane, pendingOffset, pendingFling;
    private boolean ready, positioned;
    private FeedAdapter adapter;
    private Future<?> discovery;
    private int inFlight=-1, generation=0, anchor=-1, lastFirst=-1, lastTop=Integer.MIN_VALUE;
    private boolean closed, resumed, scrolling, exploreShown;
    private final Runnable cue=this::discover;
    private final Runnable idle=this::armReady;

    SpatialTimelineDemo(Activity activity,Bundle saved){
        this.activity=activity;
        LinearLayout shell=RootsUi.shell(activity);
        LinearLayout header=new LinearLayout(activity);header.setGravity(Gravity.CENTER_VERTICAL);
        header.setPadding(dp(14),dp(5),dp(10),dp(3));
        LinearLayout labels=RootsUi.column(activity);
        labels.addView(RootsUi.text(activity,"Roots",25,RootsUi.TEXT,true));
        labels.addView(RootsUi.text(activity,"Spatial timeline · fictional sample",12,RootsUi.ACCENT,false));
        header.addView(labels,new LinearLayout.LayoutParams(0,-2,1));
        TextView menu=RootsUi.action(activity,"☰",this::menu);menu.setContentDescription("Roots tools");header.addView(menu,new LinearLayout.LayoutParams(dp(52),-2));
        shell.addView(header);

        body=new GestureBody();
        feed=new ListView(activity);feed.setDivider(null);feed.setSelector(android.R.color.transparent);
        feed.setPadding(dp(8),0,dp(8),0);feed.setClipToPadding(false);
        adapter=new FeedAdapter();feed.setAdapter(adapter);
        body.addView(feed,new FrameLayout.LayoutParams(-1,-1));
        top=laneContainer();bottom=laneContainer();
        body.addView(top,new FrameLayout.LayoutParams(-1,dp(LANE_DP)));
        body.addView(bottom,new FrameLayout.LayoutParams(-1,dp(LANE_DP)));
        topCue=makeCue();bottomCue=makeCue();
        shell.addView(body,new LinearLayout.LayoutParams(-1,0,1));
        shell.addView(RootsUi.navigation(activity,false));
        activity.setContentView(shell);
        feed.setOnScrollListener(new AbsListView.OnScrollListener(){
            @Override public void onScrollStateChanged(AbsListView view,int state){
                scrolling=state!=SCROLL_STATE_IDLE;
                if(scrolling){hide();cancelIdle();}else scheduleIdle();
            }
            @Override public void onScroll(AbsListView view,int first,int visible,int total){
                if(closed||visible==0)return;
                window(first,visible);
                View child=feed.getChildAt(0);int y=child==null?0:child.getTop();
                if(first!=lastFirst||y!=lastTop){
                    lastFirst=first;lastTop=y;hide();if(!scrolling)scheduleIdle();
                }
            }
        });
        feed.setOnItemClickListener((parent,view,position,id)->{if(position>=0)openPost(position);});
        feed.setOnItemLongClickListener((parent,view,position,id)->{if(position>=0){explicitExplore(position);return true;}return false;});
        int start=saved==null?0:Math.max(0,Math.min(SpatialSampleStore.COUNT-1,saved.getInt("spatial.position",0)));
        if(saved!=null){int[] trail=saved.getIntArray("spatial.history");if(trail!=null)for(int p:trail)history.addLast(p);}
        window(start,5);feed.setSelectionFromTop(start,saved==null?0:saved.getInt("spatial.offset",0));
    }
    private int dp(int n){return RootsUi.dp(activity,n);}
    private LinearLayout laneContainer(){
        LinearLayout panel=RootsUi.column(activity);panel.setBackgroundColor(RootsUi.BG);
        panel.setPadding(dp(8),dp(2),dp(8),dp(2));panel.setVisibility(View.GONE);return panel;
    }
    private View makeCue(){
        View v=new View(activity);v.setBackground(RootsUi.rounded(activity,RootsUi.MUTED,2,0));
        v.setVisibility(View.GONE);v.setImportantForAccessibility(View.IMPORTANT_FOR_ACCESSIBILITY_NO);
        body.addView(v,new FrameLayout.LayoutParams(dp(CUE_DP),dp(2),Gravity.TOP|Gravity.CENTER_HORIZONTAL));return v;
    }
    void resume(){resumed=true;scheduleIdle();}
    void pause(){resumed=false;cancelIdle();hide();}
    void close(){closed=true;pause();loader.shutdownNow();explorer.shutdownNow();ui.removeCallbacksAndMessages(null);pages.clear();}
    void save(Bundle out){out.putInt("spatial.position",feed.getFirstVisiblePosition());View v=feed.getChildAt(0);out.putInt("spatial.offset",v==null?0:v.getTop());out.putIntArray("spatial.history",history.stream().mapToInt(Integer::intValue).toArray());}
    boolean back(){
        if(!history.isEmpty()){jump(history.removeLast(),false);return true;}
        if(exploreShown){hide();return true;}return false;
    }
    private void menu(){
        String[] labels={"Restart sample timeline","Roots Tree (separate live tool)","Roots Mesh","Lotuses","Expression","Inference history","Settings"};
        new AlertDialog.Builder(activity).setTitle("Roots tools").setItems(labels,(dialog,which)->{
            switch(which){
                case 0 -> {history.clear();jump(0,false);}
                case 1 -> launch(TreeActivity.class);
                case 2 -> launch(MeshActivity.class);
                case 3 -> launch(CognitiveLotusActivity.class);
                case 4 -> launch(ExpressionActivity.class);
                case 5 -> launch(InferenceHistoryActivity.class);
                case 6 -> launch(OverlayTranslationSettingsActivity.class);
            }
        }).show();
    }
    private void launch(Class<?> target){activity.startActivity(new Intent(activity,target));}
    private SpatialSampleStore.Post cached(int id){List<SpatialSampleStore.Post> p=pages.get(id/SpatialSampleStore.PAGE);return p==null?null:p.get(id%SpatialSampleStore.PAGE);}
    private void window(int first,int visible){
        int firstPage=first/SpatialSampleStore.PAGE,lastPage=Math.min((SpatialSampleStore.COUNT-1)/SpatialSampleStore.PAGE,(first+Math.max(1,visible)-1)/SpatialSampleStore.PAGE);
        wanted.clear();
        for(int p=firstPage;p<=lastPage&&wanted.size()<SpatialSampleStore.CACHE_PAGES;p++)wanted.add(p);
        for(int distance=1;wanted.size()<SpatialSampleStore.CACHE_PAGES&&distance<=3;distance++){
            int after=lastPage+distance,before=firstPage-distance;
            if(after*SpatialSampleStore.PAGE<SpatialSampleStore.COUNT)wanted.add(after);
            if(before>=0&&wanted.size()<SpatialSampleStore.CACHE_PAGES)wanted.add(before);
        }
        pages.keySet().retainAll(wanted);pump();
    }
    private void pump(){
        if(closed||inFlight>=0)return;
        int page=-1;for(int p:wanted)if(!pages.containsKey(p)){page=p;break;}if(page<0)return;
        final int requested=page;inFlight=page;
        loader.execute(()->{
            List<SpatialSampleStore.Post> result=SpatialSampleStore.page(requested);
            ui.post(()->{
                if(closed)return;inFlight=-1;
                if(wanted.contains(requested)){pages.put(requested,result);refreshVisible(requested);if(anchor<0&&!scrolling)scheduleIdle();}
                pump();
            });
        });
    }
    private void refreshVisible(int page){
        // Bind only the actual visible recycled cells; no adapter-wide invalidation or scroll jump.
        for(int i=0;i<feed.getChildCount();i++){
            int position=feed.getFirstVisiblePosition()+i;
            View v=feed.getChildAt(i);
            if(position/SpatialSampleStore.PAGE==page&&v instanceof PostCell)((PostCell)v).bind(position,cached(position));
        }
    }
    private void cancelIdle(){ui.removeCallbacks(cue);ui.removeCallbacks(idle);}
    private void scheduleIdle(){
        cancelIdle();
        if(resumed&&!closed&&!scrolling&&anchor<0){ui.postDelayed(cue,CUE_MS);ui.postDelayed(idle,IDLE_MS);}
    }
    private void clearCue(){
        if(cueCell!=null){cueCell.nudge(false,false);cueCell=null;}
        for(View v:new View[]{topCue,bottomCue}){v.animate().cancel();v.setVisibility(View.GONE);}
    }
    private void hide(){
        if(anchor<0&&discovery==null&&!exploreShown)return;
        generation++;anchor=-1;ready=false;exploreShown=false;prepared=null;requestedLane=0;
        activeScroll=null;positioned=false;pendingOffset=0;pendingFling=0;clearCue();
        if(discovery!=null){discovery.cancel(true);discovery=null;explorer.purge();}
        top.setVisibility(View.GONE);bottom.setVisibility(View.GONE);top.removeAllViews();bottom.removeAllViews();
    }
    private void discover(){
        if(closed||!resumed||scrolling||anchor>=0)return;
        int best=-1;float distance=Float.MAX_VALUE;boolean fits=false;
        for(int i=0;i<feed.getChildCount();i++){
            View v=feed.getChildAt(i);int pos=feed.getFirstVisiblePosition()+i;
            if(cached(pos)==null||v.getTop()<0||v.getBottom()>body.getHeight())continue;
            boolean above=v.getTop()>=dp(LANE_DP),below=v.getBottom()+dp(LANE_DP)<=body.getHeight();
            if(!above&&!below)continue;
            boolean both=above&&below;
            float d=Math.abs((v.getTop()+v.getBottom())/2f-body.getHeight()/2f);
            if((both&&!fits)||(both==fits&&d<distance)){best=pos;distance=d;fits=both;}
        }
        if(best>=0)discoverAt(best);
    }
    private PostCell anchorCell(){
        if(anchor<0)return null;
        View v=feed.getChildAt(anchor-feed.getFirstVisiblePosition());
        return v instanceof PostCell&&( (PostCell)v).boundId==anchor?(PostCell)v:null;
    }
    private boolean fits(PostCell cell,int lane){
        return cell!=null&&(lane==SOCIAL?cell.getTop()>=dp(LANE_DP):cell.getBottom()+dp(LANE_DP)<=body.getHeight());
    }
    private void showCue(View bar,int y){
        bar.animate().cancel();bar.setTranslationY(y);bar.setAlpha(0f);bar.setVisibility(View.VISIBLE);
        bar.animate().alpha(.38f).setDuration(120).start();
    }
    private void discoverAt(int pos){
        if(closed||!resumed||scrolling)return;
        SpatialSampleStore.Post p=cached(pos);if(p==null)return;
        View cell=feed.getChildAt(pos-feed.getFirstVisiblePosition());if(!(cell instanceof PostCell))return;
        PostCell c=(PostCell)cell;
        boolean above=fits(c,SOCIAL),below=fits(c,CONTENT);if(!above&&!below)return;
        hide();anchor=pos;cueCell=c;int ticket=generation;
        c.nudge(above,below);
        if(above)showCue(topCue,c.getTop()+dp(3));
        if(below)showCue(bottomCue,c.getBottom()-dp(5));
        discovery=explorer.submit(()->{
            SpatialSampleStore.Neighbors result=SpatialSampleStore.neighbors(p);
            if(Thread.currentThread().isInterrupted())return;
            ui.post(()->{
                if(closed||!resumed||scrolling||ticket!=generation||anchor!=pos)return;
                discovery=null;prepared=result;
                if(requestedLane!=0)showRequestedLane();
            });
        });
    }
    private void armReady(){
        if(closed||!resumed||scrolling)return;
        if(anchor<0)discover();
        if(anchorCell()==null)return;
        ready=true;
        // No new layout or label; the same hairlines become a touch more distinct.
        for(View v:new View[]{topCue,bottomCue})if(v.getVisibility()==View.VISIBLE)v.animate().alpha(.62f).setDuration(80).start();
    }
    private int zone(float y){
        if(!ready)return 0;
        PostCell c=anchorCell();if(c==null)return 0;
        if(fits(c,SOCIAL)&&y>=c.getTop()-dp(8)&&y<=c.getTop()+dp(ZONE_DP))return SOCIAL;
        if(fits(c,CONTENT)&&y>=c.getBottom()-dp(ZONE_DP)&&y<=c.getBottom()+dp(8))return CONTENT;
        return 0;
    }
    private void explicitExplore(int pos){
        cancelIdle();hide();discoverAt(pos);armReady();
        PostCell c=anchorCell();if(c==null)return;
        ArrayList<String> labels=new ArrayList<>();ArrayList<Integer> lanes=new ArrayList<>();
        if(fits(c,SOCIAL)){labels.add("Explore community");lanes.add(SOCIAL);}
        if(fits(c,CONTENT)){labels.add("Explore content");lanes.add(CONTENT);}
        if(!lanes.isEmpty())new AlertDialog.Builder(activity).setItems(labels.toArray(new String[0]),(d,i)->openLane(lanes.get(i))).show();
    }
    private void openLane(int lane){
        if(!ready||!fits(anchorCell(),lane))return;
        if(requestedLane==lane)return;
        requestedLane=lane;pendingOffset=0;pendingFling=0;positioned=false;activeScroll=null;
        top.setVisibility(View.GONE);bottom.setVisibility(View.GONE);top.removeAllViews();bottom.removeAllViews();
        exploreShown=false;
        if(prepared!=null)showRequestedLane();
    }
    private void moveLane(int delta){
        if(positioned&&activeScroll!=null)activeScroll.scrollBy(delta,0);
        else pendingOffset=Math.max(-dp(4000),Math.min(dp(4000),pendingOffset+delta));
    }
    private void flingLane(int velocity){
        if(positioned&&activeScroll!=null)activeScroll.fling(velocity);else pendingFling=velocity;
    }
    private void showRequestedLane(){
        PostCell cell=anchorCell();int lane=requestedLane;
        if(lane==0||prepared==null||!fits(cell,lane))return;
        SpatialSampleStore.Post p=cached(anchor);if(p==null)return;
        boolean social=lane==SOCIAL;
        List<SpatialSampleStore.Match> matches=social?prepared.community():prepared.content();
        if(matches.isEmpty())return;
        LinearLayout panel=social?top:bottom;
        panel.setTranslationY(social?cell.getTop()-dp(LANE_DP):cell.getBottom());
        fillLane(panel,p,matches,social);
        panel.setVisibility(View.VISIBLE);exploreShown=true;
    }
    private void fillLane(LinearLayout panel,SpatialSampleStore.Post center,List<SpatialSampleStore.Match> matches,boolean social){
        panel.removeAllViews();
        HorizontalScrollView scroll=new HorizontalScrollView(activity);scroll.setHorizontalScrollBarEnabled(false);scroll.setFillViewport(false);
        scroll.setOverScrollMode(View.OVER_SCROLL_NEVER);
        scroll.setContentDescription(social?"Community exploration":"Content exploration");
        LinearLayout rail=new LinearLayout(activity);rail.setOrientation(LinearLayout.HORIZONTAL);
        scroll.addView(rail,new FrameLayout.LayoutParams(-2,-1));panel.addView(scroll,new LinearLayout.LayoutParams(-1,0,1));
        for(int i=matches.size()-1;i>=0;i--)if(i%2==0)addPreview(rail,matches.get(i),social);
        int centerIndex=rail.getChildCount();
        TextView marker=RootsUi.text(activity,social?center.community():center.topic(),12,RootsUi.ACCENT,true);
        marker.setGravity(Gravity.CENTER);marker.setMaxLines(3);marker.setBackground(RootsUi.rounded(activity,RootsUi.CARD,8,RootsUi.ACCENT));
        rail.addView(marker,new LinearLayout.LayoutParams(dp(100),-1));
        for(int i=1;i<matches.size();i+=2)addPreview(rail,matches.get(i),social);
        activeScroll=scroll;positioned=false;
        Runnable position=()->{
            if(activeScroll!=scroll||positioned||scroll.getWidth()==0||rail.getWidth()==0)return;
            View v=rail.getChildAt(centerIndex);
            scroll.scrollTo(Math.max(0,v.getLeft()+v.getWidth()/2-scroll.getWidth()/2+pendingOffset),0);
            positioned=true;pendingOffset=0;int velocity=pendingFling;pendingFling=0;
            if(velocity!=0)scroll.fling(velocity);
        };
        scroll.addOnLayoutChangeListener((v,l,t,r,b,ol,ot,or,ob)->position.run());
        scroll.post(position);
    }
    private void addPreview(LinearLayout rail,SpatialSampleStore.Match match,boolean social){
        SpatialSampleStore.Post p=match.post();
        LinearLayout tile=RootsUi.column(activity);tile.setPadding(dp(7),dp(4),dp(7),dp(3));
        int color=social?0xff214442:0xff20364c;tile.setBackground(RootsUi.rounded(activity,color,8,RootsUi.STROKE));
        TextView title=RootsUi.text(activity,social?p.author():p.topic(),12,RootsUi.TEXT,true);title.setSingleLine(true);title.setEllipsize(TextUtils.TruncateAt.END);tile.addView(title);
        TextView hint=RootsUi.text(activity,match.reason(),10,RootsUi.ACCENT,false);hint.setSingleLine(true);hint.setEllipsize(TextUtils.TruncateAt.END);tile.addView(hint);
        TextView text=RootsUi.text(activity,p.display(),11,RootsUi.MUTED,false);text.setMaxLines(2);text.setEllipsize(TextUtils.TruncateAt.END);tile.addView(text);
        LinearLayout.LayoutParams lp=new LinearLayout.LayoutParams(dp(140),-1);lp.setMargins(dp(3),0,dp(3),0);rail.addView(tile,lp);
        tile.setContentDescription((social?p.author():p.topic())+", "+match.reason()+", "+p.display());
        tile.setOnClickListener(v->jump(p.id(),true));
    }
    private void jump(int position,boolean remember){
        if(remember&&anchor>=0){if(history.size()>=64)history.removeFirst();history.addLast(anchor);}
        hide();window(position,5);feed.setSelectionFromTop(position,Math.max(0,(body.getHeight()-dp(ROW_DP))/2));scheduleIdle();
    }
    private void openPost(int position){
        SpatialSampleStore.Post p=cached(position);if(p==null)return;
        new AlertDialog.Builder(activity).setTitle(p.author()+" · "+p.topic()).setMessage(p.body()+(p.localized().isEmpty()?"":"\n\nEnglish: "+p.localized())+"\n\n"+p.community()+" · "+p.understanding()+"\nFictional sample record").setPositiveButton("Close",null).show();
    }
    private final class FeedAdapter extends BaseAdapter{
        @Override public int getCount(){return SpatialSampleStore.COUNT;}
        @Override public Object getItem(int pos){return cached(pos);}
        @Override public long getItemId(int pos){return pos;}
        @Override public boolean hasStableIds(){return true;}
        @Override public View getView(int pos,View convert,ViewGroup parent){PostCell v=convert instanceof PostCell?(PostCell)convert:new PostCell();v.bind(pos,cached(pos));return v;}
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
    /** A ready zone is invisible to hit testing until a horizontal gesture wins.
     * Once captured, its first drag drives the same continuous rail, including pre-layout motion. */
    private final class GestureBody extends FrameLayout{
        float downX,downY,lastX;long downTime;boolean laneStart,forward,horizontal;
        int candidate;VelocityTracker velocity;
        final int slop=ViewConfiguration.get(activity).getScaledTouchSlop();
        final int minFling=ViewConfiguration.get(activity).getScaledMinimumFlingVelocity();
        final int maxFling=ViewConfiguration.get(activity).getScaledMaximumFlingVelocity();
        GestureBody(){super(activity);}
        private boolean onLane(float y,View lane){return lane!=null&&lane.getVisibility()==View.VISIBLE&&y>=lane.getY()&&y<lane.getY()+lane.getHeight();}
        private void recycleVelocity(){if(velocity!=null){velocity.recycle();velocity=null;}}
        @Override public boolean dispatchTouchEvent(MotionEvent event){
            int action=event.getActionMasked();
            if(action==MotionEvent.ACTION_DOWN){
                recycleVelocity();downX=lastX=event.getX();downY=event.getY();downTime=event.getDownTime();forward=false;horizontal=false;
                laneStart=onLane(downY,top)||onLane(downY,bottom);candidate=laneStart?0:zone(downY);
                if(candidate!=0){velocity=VelocityTracker.obtain();velocity.addMovement(event);}
            }else if(velocity!=null)velocity.addMovement(event);
            if(action==MotionEvent.ACTION_MOVE&&!horizontal&&!forward){
                float dx=event.getX()-downX,dy=event.getY()-downY;
                int axis=SpatialSwipePolicy.axis(dx,dy,slop);
                if(candidate!=0&&axis==SpatialSwipePolicy.HORIZONTAL&&ready&&zone(downY)==candidate){
                    MotionEvent cancel=MotionEvent.obtain(event);cancel.setAction(MotionEvent.ACTION_CANCEL);super.dispatchTouchEvent(cancel);cancel.recycle();
                    horizontal=true;openLane(candidate);lastX=downX;
                }else if(axis==SpatialSwipePolicy.VERTICAL){
                    candidate=0;recycleVelocity();
                    if(laneStart){
                        MotionEvent cancel=MotionEvent.obtain(event);cancel.setAction(MotionEvent.ACTION_CANCEL);super.dispatchTouchEvent(cancel);cancel.recycle();
                        hide();forward=true;
                        MotionEvent start=MotionEvent.obtain(downTime,event.getEventTime(),MotionEvent.ACTION_DOWN,downX,downY,0);feed.dispatchTouchEvent(start);start.recycle();
                    }
                }
            }
            if(horizontal){
                if(action==MotionEvent.ACTION_MOVE){float x=event.getX();int delta=Math.round(lastX-x);if(delta!=0){moveLane(delta);lastX-=delta;}}
                if(action==MotionEvent.ACTION_UP||action==MotionEvent.ACTION_CANCEL||action==MotionEvent.ACTION_POINTER_DOWN){
                    if(action==MotionEvent.ACTION_UP&&velocity!=null){velocity.computeCurrentVelocity(1000,maxFling);int v=Math.round(-velocity.getXVelocity());if(Math.abs(v)>=minFling)flingLane(v);}
                    recycleVelocity();candidate=0;
                    // Continue consuming a canceled multi-touch stream until its terminal event.
                    if(action!=MotionEvent.ACTION_POINTER_DOWN)horizontal=false;
                }
                return true;
            }
            if(forward){feed.dispatchTouchEvent(event);if(action==MotionEvent.ACTION_UP||action==MotionEvent.ACTION_CANCEL){forward=false;laneStart=false;}return true;}
            if(action==MotionEvent.ACTION_UP||action==MotionEvent.ACTION_CANCEL||action==MotionEvent.ACTION_POINTER_DOWN){candidate=0;recycleVelocity();}
            return super.dispatchTouchEvent(event);
        }
    }
}
