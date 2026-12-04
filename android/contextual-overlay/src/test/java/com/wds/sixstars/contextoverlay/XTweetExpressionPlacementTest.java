package com.wds.sixstars.contextoverlay;
import org.junit.Test;
import static org.junit.Assert.*;

public class XTweetExpressionPlacementTest {
    private static XTweetExpressionPlacement.Box box(int l,int t,int r,int b){
        return new XTweetExpressionPlacement.Box(l,t,r,b);
    }
    @Test public void fullWidthOneLineStillHasAction(){
        var viewport=box(0,24,400,800);
        var placed=XTweetExpressionPlacement.choose(box(4,100,396,114),box(0,90,400,114),null,viewport,32,2);
        assertNotNull(placed);assertTrue(viewport.contains(placed));
        assertEquals(32,placed.width());assertEquals(32,placed.height());
    }
    @Test public void clippedBottomStillHasAction(){
        var viewport=box(0,24,400,800);
        var placed=XTweetExpressionPlacement.choose(box(80,780,405,960),box(0,760,400,960),
            box(0,760,75,810),viewport,32,2);
        assertNotNull(placed);assertTrue(viewport.contains(placed));
    }
    @Test public void prefersActualGutter(){
        var placed=XTweetExpressionPlacement.choose(box(80,100,340,180),box(0,80,400,220),
            box(5,80,70,140),box(0,24,400,800),32,2);
        assertEquals(box(342,148,374,180),placed);
    }
    @Test public void repeatedCornerDoesNotHideSecondAction(){
        var viewport=box(0,24,400,800);
        var body=box(4,100,396,114);
        var first=XTweetExpressionPlacement.choose(body,body,null,viewport,32,2);
        var second=XTweetExpressionPlacement.choose(body,body,null,viewport,32,2,java.util.List.of(first));
        assertNotNull(second);assertFalse(first.overlaps(second));
    }
    @Test public void offscreenDoesNotReceiveAction(){
        assertNull(XTweetExpressionPlacement.choose(box(10,900,390,980),null,null,box(0,24,400,800),32,2));
    }
}
