package com.wds.sixstars.contextoverlay;

/** Pure geometry shared by the overlay and JVM tests. A genuine gutter
 * is preferred, but lack of gutter space must never hide the operation. */
final class XTweetExpressionPlacement {
    record Box(int left,int top,int right,int bottom) {
        int width(){return right-left;}
        int height(){return bottom-top;}
        boolean overlaps(Box other){
            return other!=null&&left<other.right&&right>other.left&&top<other.bottom&&bottom>other.top;
        }
        boolean contains(Box other){
            return other.left>=left&&other.top>=top&&other.right<=right&&other.bottom<=bottom;
        }
    }
    private static int clamp(int value,int lo,int hi){return Math.max(lo,Math.min(hi,value));}
    static Box choose(Box body,Box card,Box avatar,Box viewport,int size,int gap){
        return choose(body,card,avatar,viewport,size,gap,java.util.List.of());
    }
    private static boolean free(Box candidate,Box viewport,Box avatar,java.util.List<Box> occupied){
        if(!viewport.contains(candidate)||candidate.overlaps(avatar))return false;
        for(Box other:occupied)if(candidate.overlaps(other))return false;
        return true;
    }
    static Box choose(Box body,Box card,Box avatar,Box viewport,int size,int gap,java.util.List<Box> occupied){
        if(body==null||viewport==null||!body.overlaps(viewport)||size<=0||
                viewport.width()<size||viewport.height()<size)return null;
        int y=clamp(body.bottom-size,viewport.top,viewport.bottom-size);
        Box right=new Box(body.right+gap,y,body.right+gap+size,y+size);
        if(free(right,viewport,avatar,occupied))return right;
        Box left=new Box(body.left-gap-size,y,body.left-gap,y+size);
        if(free(left,viewport,avatar,occupied))return left;
        // Use a free strip just below the body if it fits inside its card.
        int x=clamp(body.right-size,viewport.left,viewport.right-size);
        Box below=new Box(x,body.bottom+gap,x+size,body.bottom+gap+size);
        if(card!=null&&card.contains(below)&&free(below,viewport,avatar,occupied))return below;
        // Full-width, clipped or single-line posts still receive an action.
        // Only the small action itself consumes touches, never the full body.
        Box corner=new Box(x,y,x+size,y+size);
        if(free(corner,viewport,avatar,occupied))return corner;
        // Adjacent short/edge-clipped posts may prefer the same corner.
        // Keep both actions distinct, sliding inward along that row first.
        for(int dx=size+gap;dx<=viewport.width();dx+=size+gap){
            for(int candidateX:new int[]{x-dx,x+dx}){
                Box candidate=new Box(candidateX,y,candidateX+size,y+size);
                if(free(candidate,viewport,avatar,occupied))return candidate;
            }
        }
        // Extremely dense layouts are bounded by the actual screen. Preserve
        // an action rather than silently discarding the data operation.
        return corner;
    }
}
