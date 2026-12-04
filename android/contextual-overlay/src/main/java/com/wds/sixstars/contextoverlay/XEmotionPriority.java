package com.wds.sixstars.contextoverlay;

/** Nearest upcoming exposed edge first, based on the last measured gesture. */
final class XEmotionPriority {
    private XEmotionPriority(){}
    static boolean nearViewport(int top,int bottom,int height,int margin){
        return bottom>top&&bottom> -margin&&top<height+margin;
    }
    static int compare(int top,int bottom,int order,int otherTop,int otherBottom,int otherOrder,int height,int direction){
        boolean visible=bottom>0&&top<height, otherVisible=otherBottom>0&&otherTop<height;
        if(visible!=otherVisible)return visible?-1:1;
        if(before(top,bottom,order,otherTop,otherBottom,otherOrder,direction))return -1;
        if(before(otherTop,otherBottom,otherOrder,top,bottom,order,direction))return 1;
        return 0;
    }
    static boolean before(int top,int bottom,int order,int otherTop,int otherBottom,int otherOrder,int direction){
        // A downward gesture means later posts enter from the bottom.
        if(direction>=0&&bottom!=otherBottom)return bottom>otherBottom;
        if(direction<0&&top!=otherTop)return top<otherTop;
        return order<otherOrder;
    }
}
