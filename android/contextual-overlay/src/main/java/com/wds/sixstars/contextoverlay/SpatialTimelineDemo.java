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
    private static final int ROW_DP=172, LANE_DP=100, IDLE_MS=850;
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
    private TextView status;
    private FeedAdapter adapter;
    private Future<?> discovery;
    private int inFlight=-1, generation=0, anchor=-1, lastFirst=-1, lastTop=Integer.MIN_VALUE;
    private boolean closed, resumed, scrolling, exploreShown;
    private final Runnable idle=this::discover;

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
        status=RootsUi.text(activity,"Scroll vertically · pause to explore sideways",12,RootsUi.MUTED,false);
        status.setPadding(dp(14),0,dp(14),dp(5));shell.addView(status);

        body=new GestureBody();
        feed=new ListView(activity);feed.setDivider(null);feed.setSelector(android.R.color.transparent);
        feed.setPadding(dp(8),0,dp(8),0);feed.setClipToPadding(false);
        adapter=new FeedAdapter();feed.setAdapter(adapter);
        body.addView(feed,new FrameLayout.LayoutParams(-1,-1));
        top=laneContainer();bottom=laneContainer();
        body.addView(top,new FrameLayout.LayoutParams(-1,dp(LANE_DP)));
        body.addView(bottom,new FrameLayout.LayoutParams(-1,dp(LANE_DP)));
        shell.addView(body,new LinearLayout.LayoutParams(-1,0,1));
        shell.addView(RootsUi.navigation(activity,false));
        activity.setContentView(shell);
        feed.setOnScrollListener(new AbsListView.OnScrollListener(){
            @Override public void onScrollStateChanged(AbsListView view,int state){
                scrolling=state!=SCROLL_STATE_IDLE;
                if(scrolling){hide();ui.removeCallbacks(idle);}else scheduleIdle();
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
        feed.setOnItemLongClickListener((parent,view,position,id)->{if(position>=0){hide();discoverAt(position);return true;}return false;});
        int start=saved==null?0:Math.max(0,Math.min(SpatialSampleStore.COUNT-1,saved.getInt("spatial.position",0)));
        if(saved!=null){int[] trail=saved.getIntArray("spatial.history");if(trail!=null)for(int p:trail)history.addLast(p);}
        window(start,5);feed.setSelectionFromTop(start,saved==null?0:saved.getInt("spatial.offset",0));
    }
    private int dp(int n){return RootsUi.dp(activity,n);}
    private LinearLayout laneContainer(){
        LinearLayout panel=RootsUi.column(activity);panel.setBackgroundColor(RootsUi.BG);
        panel.setPadding(dp(8),dp(2),dp(8),dp(2));panel.setVisibility(View.GONE);return panel;
    }
    void resume(){resumed=true;scheduleIdle();}
    void pause(){resumed=false;ui.removeCallbacks(idle);hide();}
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
    private void scheduleIdle(){ui.removeCallbacks(idle);if(resumed&&!closed&&!scrolling)ui.postDelayed(idle,IDLE_MS);}
    private void hide(){
        if(anchor<0&&discovery==null&&!exploreShown)return;
        generation++;anchor=-1;exploreShown=false;
        if(discovery!=null){discovery.cancel(true);discovery=null;explorer.purge();}
        top.setVisibility(View.GONE);bottom.setVisibility(View.GONE);top.removeAllViews();bottom.removeAllViews();
        status.setText("Scroll vertically · pause to explore sideways");
    }
    private void discover(){
        if(closed||!resumed||scrolling||exploreShown)return;
        int best=-1;float distance=Float.MAX_VALUE;boolean fits=false;
        for(int i=0;i<feed.getChildCount();i++){
            View v=feed.getChildAt(i);int pos=feed.getFirstVisiblePosition()+i;
            if(cached(pos)==null||v.getTop()<0||v.getBottom()>body.getHeight())continue;
            boolean both=v.getTop()>=dp(LANE_DP)&&v.getBottom()+dp(LANE_DP)<=body.getHeight();
            float d=Math.abs((v.getTop()+v.getBottom())/2f-body.getHeight()/2f);
            if((both&&!fits)||(both==fits&&d<distance)){best=pos;distance=d;fits=both;}
        }
        if(best>=0)discoverAt(best);
    }
    private void discoverAt(int pos){
        if(closed||!resumed||scrolling)return;
        SpatialSampleStore.Post p=cached(pos);if(p==null)return;
        View cell=feed.getChildAt(pos-feed.getFirstVisiblePosition());if(cell==null)return;
        if(cell.getTop()<dp(LANE_DP)&&cell.getBottom()+dp(LANE_DP)>body.getHeight())return;
        hide();anchor=pos;int ticket=generation;
        discovery=explorer.submit(()->{
            SpatialSampleStore.Neighbors result=SpatialSampleStore.neighbors(p);
            if(Thread.currentThread().isInterrupted())return;
            ui.post(()->{if(closed||!resumed||scrolling||ticket!=generation||anchor!=pos)return;showLanes(pos,p,result);});
        });
    }
    private void showLanes(int pos,SpatialSampleStore.Post p,SpatialSampleStore.Neighbors result){
        View cell=feed.getChildAt(pos-feed.getFirstVisiblePosition());if(cell==null)return;
        int height=dp(LANE_DP);
        if(cell.getTop()>=height&&!result.community().isEmpty()){
            top.setTranslationY(cell.getTop()-height);fillLane(top,"COMMUNITY",p,result.community(),true);top.setVisibility(View.VISIBLE);
        }
        if(cell.getBottom()+height<=body.getHeight()&&!result.content().isEmpty()){
            bottom.setTranslationY(cell.getBottom());fillLane(bottom,"CONTENT",p,result.content(),false);bottom.setVisibility(View.VISIBLE);
        }
        exploreShown=top.getVisibility()==View.VISIBLE||bottom.getVisibility()==View.VISIBLE;
        status.setText(exploreShown?"Explore left or right · tap a preview to travel":"Scroll vertically · pause to explore sideways");
    }
    private void fillLane(LinearLayout panel,String label,SpatialSampleStore.Post center,List<SpatialSampleStore.Match> matches,boolean social){
        panel.removeAllViews();panel.addView(RootsUi.text(activity,label+"  ↔",11,RootsUi.ACCENT,true));
        HorizontalScrollView scroll=new HorizontalScrollView(activity);scroll.setHorizontalScrollBarEnabled(false);scroll.setFillViewport(false);
        scroll.setOverScrollMode(View.OVER_SCROLL_NEVER);
        LinearLayout rail=new LinearLayout(activity);rail.setOrientation(LinearLayout.HORIZONTAL);
        scroll.addView(rail,new FrameLayout.LayoutParams(-2,-1));panel.addView(scroll,new LinearLayout.LayoutParams(-1,0,1));
        // Strongest neighbors are closest to the center on both sides; no forced snapping.
        for(int i=matches.size()-1;i>=0;i--)if(i%2==0)addPreview(rail,matches.get(i),social);
        int centerIndex=rail.getChildCount();
        TextView marker=RootsUi.text(activity,social?center.community():center.topic(),12,RootsUi.ACCENT,true);
        marker.setGravity(Gravity.CENTER);marker.setMaxLines(3);marker.setBackground(RootsUi.rounded(activity,RootsUi.CARD,8,RootsUi.ACCENT));
        rail.addView(marker,new LinearLayout.LayoutParams(dp(100),-1));
        for(int i=1;i<matches.size();i+=2)addPreview(rail,matches.get(i),social);
        scroll.post(()->{if(scroll.getParent()!=panel||panel.getVisibility()!=View.VISIBLE)return;View v=rail.getChildAt(centerIndex);scroll.scrollTo(Math.max(0,v.getLeft()+v.getWidth()/2-scroll.getWidth()/2),0);});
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
        PostCell(){
            super(activity);setOrientation(VERTICAL);setPadding(dp(12),dp(9),dp(12),dp(7));
            setLayoutParams(new AbsListView.LayoutParams(-1,dp(ROW_DP)));
            setBackground(RootsUi.rounded(activity,RootsUi.CARD,10,RootsUi.STROKE));
            title=RootsUi.text(activity,"",15,RootsUi.TEXT,true);title.setSingleLine(true);title.setEllipsize(TextUtils.TruncateAt.END);addView(title);
            meta=RootsUi.text(activity,"",12,RootsUi.ACCENT,false);meta.setSingleLine(true);meta.setEllipsize(TextUtils.TruncateAt.END);addView(meta);
            text=RootsUi.text(activity,"",15,RootsUi.TEXT,false);text.setMaxLines(4);text.setEllipsize(TextUtils.TruncateAt.END);text.setPadding(0,dp(5),0,dp(4));addView(text,new LinearLayout.LayoutParams(-1,0,1));
            footer=RootsUi.text(activity,"",11,RootsUi.MUTED,false);footer.setSingleLine(true);footer.setEllipsize(TextUtils.TruncateAt.END);addView(footer);
        }
        void bind(int id,SpatialSampleStore.Post p){
            if(p==null){title.setText("Loading sample…");meta.setText("");text.setText("");footer.setText("");return;}
            title.setText(p.author()+"  "+p.handle());
            meta.setText(p.community()+" · "+p.topic());
            text.setText(p.display());
            long minutes=(SpatialSampleStore.EPOCH-p.observedMs())/60000L;
            String age=minutes<60?minutes+"m":minutes<1440?minutes/60+"h":minutes/1440+"d";
            footer.setText("♡ "+p.likes()+"   ↩ "+p.replies()+"   ↻ "+p.reposts()+"   · "+p.language().toUpperCase(Locale.ROOT)+" · "+age);
        }
    }
    /** Lanes are overlays: a vertical drag originating on one returns to the feed. */
    private final class GestureBody extends FrameLayout{
        float downX,downY;long downTime;boolean laneStart,forward;
        final int slop=ViewConfiguration.get(activity).getScaledTouchSlop();
        GestureBody(){super(activity);}
        private boolean onLane(float y,View lane){return lane!=null&&lane.getVisibility()==View.VISIBLE&&y>=lane.getY()&&y<lane.getY()+lane.getHeight();}
        @Override public boolean dispatchTouchEvent(android.view.MotionEvent event){
            int action=event.getActionMasked();
            if(action==MotionEvent.ACTION_DOWN){downX=event.getX();downY=event.getY();downTime=event.getDownTime();forward=false;laneStart=onLane(downY,top)||onLane(downY,bottom);}
            if(laneStart&&!forward&&action==MotionEvent.ACTION_MOVE&&Math.abs(event.getY()-downY)>slop&&Math.abs(event.getY()-downY)>1.4f*Math.abs(event.getX()-downX)){
                MotionEvent cancel=MotionEvent.obtain(event);cancel.setAction(MotionEvent.ACTION_CANCEL);super.dispatchTouchEvent(cancel);cancel.recycle();
                hide();forward=true;
                MotionEvent start=MotionEvent.obtain(downTime,event.getEventTime(),MotionEvent.ACTION_DOWN,downX,downY,0);feed.dispatchTouchEvent(start);start.recycle();
            }
            if(forward){feed.dispatchTouchEvent(event);if(action==MotionEvent.ACTION_UP||action==MotionEvent.ACTION_CANCEL){forward=false;laneStart=false;}return true;}
            return super.dispatchTouchEvent(event);
        }
    }
}
