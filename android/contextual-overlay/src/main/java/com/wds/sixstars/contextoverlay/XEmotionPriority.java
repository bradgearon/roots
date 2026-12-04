package com.wds.sixstars.contextoverlay;

/** Nearest upcoming exposed edge first, based on the last measured gesture. */
final class XEmotionPriority {
    private XEmotionPriority(){}
    static boolean before(int top,int bottom,int order,int otherTop,int otherBottom,int otherOrder,int direction){
        // A downward gesture means later posts enter from the bottom.
        if(direction>=0&&bottom!=otherBottom)return bottom>otherBottom;
        if(direction<0&&top!=otherTop)return top<otherTop;
        return order<otherOrder;
    }
}
