package com.wds.sixstars.contextoverlay;

import android.content.Context;
import android.view.MotionEvent;
import android.widget.ScrollView;
import android.widget.TextView;

/**
 * Native ScrollView owns gestures, velocity tracking, flings, overscroll,
 * keyboard and accessibility scrolling. This subclass only manages the
 * live log's sticky tail; it never drives or intercepts a user's fling.
 */
final class LotusTranscriptScrollView extends ScrollView {
    private final LotusTailFollow tail=new LotusTailFollow();
    private final int nearBottom;
    private boolean applyingTail,layingOut;
    private TextView transcript;
    // Native fling frames keep rescheduling this callback. This is not
    // scrolling physics or a timeout that re-enables a detached reader.
    private final Runnable settle=()->{tail.motionSettled();scheduleFollow();};
    private final Runnable followFrame=this::followIfIdle;

    LotusTranscriptScrollView(Context context){
        super(context);
        nearBottom=Math.round(36*getResources().getDisplayMetrics().density);
        setFillViewport(true);
        setVerticalScrollBarEnabled(true);
        setSmoothScrollingEnabled(true);
    }

    void setTranscript(TextView text){transcript=text;}

    void resetTranscript(){
        removeCallbacks(settle);
        removeCallbacks(followFrame);
        applyingTail=true;
        try{
            super.fling(0);
            scrollTo(0,0);
        }finally{applyingTail=false;}
        tail.reset();
        requestLayout();
    }

    /** Called after append; the old follow intent survives the new height. */
    void contentChanged(){
        tail.contentChanged();
        requestLayout();
        scheduleFollow();
    }

    void selectionChanged(){scheduleFollow();}

    private void scheduleFollow(){
        removeCallbacks(followFrame);
        postOnAnimation(followFrame);
    }

    private int bottom(){
        if(getChildCount()==0)return 0;
        android.view.View child=getChildAt(0);
        int margin=0;
        if(child.getLayoutParams() instanceof android.view.ViewGroup.MarginLayoutParams p)margin=p.bottomMargin;
        return Math.max(0,child.getBottom()+margin+getPaddingBottom()-getHeight());
    }

    private void followIfIdle(){
        if(getChildCount()==0||isLayoutRequested()||!tail.shouldFollow(transcript!=null&&transcript.hasSelection()))return;
        applyingTail=true;
        try{
            // Unlike fullScroll(FOCUS_DOWN), scrollTo does not move focus
            // away from the instruction composer or text selection.
            scrollTo(0,bottom());
            tail.followed();
        }finally{applyingTail=false;}
    }

    private void scheduleSettled(){
        removeCallbacks(settle);
        postDelayed(settle,120);
    }

    @Override public boolean dispatchTouchEvent(MotionEvent event){
        int action=event.getActionMasked();
        if(action==MotionEvent.ACTION_DOWN){
            removeCallbacks(settle);
            tail.touchStarted();
        }
        boolean handled=false;
        try{handled=super.dispatchTouchEvent(event);return handled;}
        finally{
            if(action==MotionEvent.ACTION_UP||action==MotionEvent.ACTION_CANCEL||action==MotionEvent.ACTION_DOWN&&!handled){
                tail.touchEnded();
                scheduleSettled();
            }
        }
    }

    @Override public void fling(int velocityY){
        tail.motionStarted();
        super.fling(velocityY);
        scheduleSettled();
    }

    @Override protected void onScrollChanged(int x,int y,int oldX,int oldY){
        super.onScrollChanged(x,y,oldX,oldY);
        if(y!=oldY&&!applyingTail&&!layingOut){
            // Includes drag, fling, wheel, keyboard and accessibility scrolls.
            tail.scrolled(bottom()-y<=nearBottom);
            scheduleSettled();
        }
    }

    @Override protected void onSizeChanged(int w,int h,int oldW,int oldH){
        super.onSizeChanged(w,h,oldW,oldH);
        tail.contentChanged();
    }

    @Override protected void onLayout(boolean changed,int l,int t,int r,int b){
        layingOut=true;
        try{super.onLayout(changed,l,t,r,b);}
        finally{layingOut=false;}
        // Child height is now current. Do not measure tail proximity using
        // the new height to decide whether the reader was following before.
        scheduleFollow();
    }

    @Override protected void onDetachedFromWindow(){
        removeCallbacks(settle);
        removeCallbacks(followFrame);
        tail.touchEnded();tail.motionSettled();
        super.onDetachedFromWindow();
    }
}
