package com.wds.sixstars.contextoverlay;

import android.app.AlertDialog;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.Context;
import android.graphics.Color;
import android.view.KeyEvent;
import android.view.MotionEvent;
import android.view.View;
import android.view.ViewGroup;
import android.widget.AbsListView;
import android.widget.BaseAdapter;
import android.widget.ListView;
import android.widget.ScrollView;
import android.widget.TextView;
import java.util.ArrayList;
import java.util.List;

/**
 * Append-only transcript using the platform's recycled ListView rows,
 * native fling physics and transcript mode. Network batches are staged
 * while a gesture/fling is active, so a poll never interrupts momentum.
 */
final class LotusTranscriptListView extends ListView {
    private final LotusLogFollow follow=new LotusLogFollow();
    private final ArrayList<String> entries=new ArrayList<>(),pending=new ArrayList<>();
    private final int nearEnd;
    private final LogAdapter logAdapter=new LogAdapter();
    private final Runnable publishFrame=this::publish;
    private boolean publishing,layingOut,resetting,jumpPending,explicitJump,keyNavigation;
    private int observedFirst=-1,observedTop;
    private AlertDialog entryDialog;

    LotusTranscriptListView(Context context){
        super(context);
        nearEnd=dp(40);
        setDivider(null);
        setDividerHeight(0);
        setCacheColorHint(Color.TRANSPARENT);
        setVerticalScrollBarEnabled(true);
        setTranscriptMode(TRANSCRIPT_MODE_DISABLED);
        setAdapter(logAdapter);
        setOnScrollListener(new AbsListView.OnScrollListener(){
            @Override public void onScrollStateChanged(AbsListView view,int state){
                if(resetting)return;
                boolean wasMoving=follow.scrolling();
                follow.scroll(state!=SCROLL_STATE_IDLE);
                if(state==SCROLL_STATE_IDLE){
                    if(wasMoving&&!publishing&&!explicitJump&&getChildCount()>0)follow.userViewport(atTail());
                    schedulePublish();
                }
            }
            @Override public void onScroll(AbsListView view,int first,int visible,int count){
                if(!publishing&&!layingOut&&!resetting&&getChildCount()>0){
                    int top=getChildAt(0).getTop();
                    if(!explicitJump&&(first!=observedFirst||top!=observedTop))follow.userViewport(atTail());
                }
                rememberViewport();
            }
        });
        setOnItemLongClickListener((parent,row,position,id)->{
            showEntry(entries.get(position));return true;
        });
    }

    private int dp(int value){return Math.round(value*getResources().getDisplayMetrics().density);}

    /** Reset only when selecting a different journal, never during polling. */
    void resetTranscript(String initial){
        removeCallbacks(publishFrame);
        resetting=true;
        try{
            if(entryDialog!=null)entryDialog.dismiss();
            follow.reset();
            pending.clear();entries.clear();
            if(initial!=null&&!initial.isEmpty())entries.add(initial);
            jumpPending=!entries.isEmpty();explicitJump=false;
            publishing=true;
            keyNavigation=false;
            setTranscriptMode(TRANSCRIPT_MODE_DISABLED);
            // Replacing the adapter on a new journal also cancels the previous
            // journal's native scrolling and clears its recycled positions.
            setAdapter(logAdapter);
            observedFirst=-1;
        }finally{resetting=false;}
        schedulePublish();
    }

    void appendEntries(List<String> batch){
        if(batch.isEmpty())return;
        pending.addAll(batch);
        schedulePublish();
    }

    void jumpToLatest(){
        follow.latest();explicitJump=true;jumpPending=true;schedulePublish();
    }

    private void schedulePublish(){
        removeCallbacks(publishFrame);
        if(isAttachedToWindow())postOnAnimation(publishFrame);
    }

    private boolean atTail(){
        int count=logAdapter.getCount(),visible=getChildCount();
        if(count==0)return true;
        return visible>0&&getLastVisiblePosition()==count-1&&
            getChildAt(visible-1).getBottom()<=getHeight()-getListPaddingBottom()+nearEnd;
    }

    private void rememberViewport(){
        observedFirst=getChildCount()==0?-1:getFirstVisiblePosition();
        observedTop=getChildCount()==0?0:getChildAt(0).getTop();
    }

    private void publish(){
        if(!follow.canPublish()||publishing||getHeight()==0)return;
        if(pending.isEmpty()&&!jumpPending)return;
        boolean atEnd=explicitJump||follow.follows();
        if(pending.isEmpty()&&(!atEnd||atTail())){jumpPending=false;explicitJump=false;return;}
        int first=getFirstVisiblePosition();
        int top=getChildCount()==0?0:getChildAt(0).getTop()-getListPaddingTop();
        boolean preserve=!atEnd&&getChildCount()>0;
        publishing=true;
        // Use native transcript mode to lay out the newest row from the
        // bottom, even when that row is taller than the visible viewport.
        setTranscriptMode(atEnd?TRANSCRIPT_MODE_ALWAYS_SCROLL:TRANSCRIPT_MODE_DISABLED);
        entries.addAll(pending);pending.clear();jumpPending=false;explicitJump=false;
        logAdapter.notifyDataSetChanged();
        if(preserve)setSelectionFromTop(first,top);
        requestLayout();
    }

    @Override public boolean dispatchTouchEvent(MotionEvent event){
        int action=event.getActionMasked();
        if(action==MotionEvent.ACTION_DOWN){
            follow.touch(true);
            explicitJump=false;
            removeCallbacks(publishFrame);
            // Never force a tail layout once a reader has touched the list.
            setTranscriptMode(TRANSCRIPT_MODE_DISABLED);
        }
        boolean handled=false;
        try{handled=super.dispatchTouchEvent(event);return handled;}
        finally{
            if(action==MotionEvent.ACTION_UP||action==MotionEvent.ACTION_CANCEL||
                    action==MotionEvent.ACTION_DOWN&&!handled){
                follow.touch(false);
                schedulePublish();
            }
        }
    }

    @Override public boolean onKeyDown(int keyCode,KeyEvent event){
        if(keyCode==KeyEvent.KEYCODE_DPAD_UP||keyCode==KeyEvent.KEYCODE_DPAD_DOWN||
            keyCode==KeyEvent.KEYCODE_PAGE_UP||keyCode==KeyEvent.KEYCODE_PAGE_DOWN||
            keyCode==KeyEvent.KEYCODE_MOVE_HOME||keyCode==KeyEvent.KEYCODE_MOVE_END){
            keyNavigation=true;
        }
        boolean handled=super.onKeyDown(keyCode,event);
        if(!handled)keyNavigation=false;
        else if(keyNavigation&&!isLayoutRequested()){
            keyNavigation=false;
            if(getChildCount()>0)follow.userViewport(atTail());
        }
        return handled;
    }

    @Override protected void onSizeChanged(int w,int h,int oldW,int oldH){
        super.onSizeChanged(w,h,oldW,oldH);
        if(h!=oldH&&follow!=null&&follow.follows()){
            jumpPending=true;schedulePublish();
        }
    }

    @Override protected void onLayout(boolean changed,int l,int t,int r,int b){
        layingOut=true;
        try{super.onLayout(changed,l,t,r,b);}
        finally{layingOut=false;}
        publishing=false;
        setTranscriptMode(TRANSCRIPT_MODE_DISABLED);
        rememberViewport();
        if(keyNavigation){
            keyNavigation=false;
            if(getChildCount()>0)follow.userViewport(atTail());
        }
        if(!pending.isEmpty()||jumpPending)schedulePublish();
    }

    @Override protected void onAttachedToWindow(){
        super.onAttachedToWindow();
        schedulePublish();
    }

    @Override protected void onDetachedFromWindow(){
        removeCallbacks(publishFrame);
        follow.touch(false);follow.scroll(false);
        super.onDetachedFromWindow();
    }

    private void showEntry(String text){
        // Selection belongs in a static detail view, not in the live list's
        // touch dispatcher. Long-press also offers a whole-entry copy action.
        follow.read(true);
        TextView detail=new TextView(getContext());
        detail.setText(text);detail.setTextSize(15);detail.setTextIsSelectable(true);
        detail.setPadding(dp(16),dp(12),dp(16),dp(12));
        ScrollView contents=new ScrollView(getContext());contents.addView(detail);
        AlertDialog dialog=new AlertDialog.Builder(getContext())
            .setTitle("Log entry").setView(contents)
            .setNegativeButton("Close",null)
            .setPositiveButton("Copy",(d,w)->{
                ClipboardManager clipboard=(ClipboardManager)getContext().getSystemService(Context.CLIPBOARD_SERVICE);
                if(clipboard!=null)clipboard.setPrimaryClip(ClipData.newPlainText("Lotus log entry",text));
            }).create();
        entryDialog=dialog;
        dialog.setOnDismissListener(d->{
            if(entryDialog==dialog)entryDialog=null;
            follow.read(false);schedulePublish();
        });
        dialog.show();
    }

    private final class LogAdapter extends BaseAdapter {
        @Override public int getCount(){return entries.size();}
        @Override public String getItem(int position){return entries.get(position);}
        @Override public long getItemId(int position){return position;}
        @Override public boolean hasStableIds(){return true;}
        @Override public View getView(int position,View convertView,ViewGroup parent){
            TextView row;
            if(convertView instanceof TextView text)row=text;
            else{
                row=new TextView(getContext());
                row.setTextSize(15);row.setTextColor(RootsUi.TEXT);
                row.setPadding(dp(2),dp(8),dp(4),dp(8));
                row.setLayoutParams(new AbsListView.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,ViewGroup.LayoutParams.WRAP_CONTENT));
                // No inner selectable or scrolling text widget: the native
                // list alone handles dragging and flinging.
                row.setTextIsSelectable(false);
            }
            row.setText(getItem(position));
            return row;
        }
    }
}
