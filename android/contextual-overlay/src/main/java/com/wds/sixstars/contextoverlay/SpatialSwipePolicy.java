package com.wds.sixstars.contextoverlay;

/** Direction lock for the initial touch slop. Diagonals remain undecided until an axis wins. */
final class SpatialSwipePolicy {
    static final int UNDECIDED=0,HORIZONTAL=1,VERTICAL=2;
    static int axis(float dx,float dy,int slop){
        float x=Math.abs(dx),y=Math.abs(dy);
        if(x>slop&&x>1.4f*y)return HORIZONTAL;
        if(y>slop&&y>1.4f*x)return VERTICAL;
        return UNDECIDED;
    }
    static boolean shouldFling(int velocity,int minimum){return minimum>0&&Math.abs((long)velocity)>=minimum;}
}
