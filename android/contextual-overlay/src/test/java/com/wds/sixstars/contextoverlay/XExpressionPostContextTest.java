package com.wds.sixstars.contextoverlay;
import java.util.List;
import java.util.Set;
import org.junit.Test;
import static org.junit.Assert.*;

public class XExpressionPostContextTest {
    private static XTimelineCardRecords.Node n(int order,String path,String id,String text,
                                                boolean card,boolean header,boolean body){
        return new XTimelineCardRecords.Node(order,path,id,"android.widget.TextView",text,"",
            card,header,body,false,true,List.of(),"en");
    }
    @Test public void genericChatRowsNeverBecomeTweets(){
        var nodes=List.of(n(1,"0","conversation_list","",false,false,false),
            n(2,"0/0","row","Hello, I miss you.",false,false,false),
            n(3,"0/1","row","A second conversation",false,false,false));
        assertTrue(XExpressionPostContext.bodyOrders(nodes,Set.of(),-1,false,false).isEmpty());
        assertTrue(XExpressionPostContext.bodyOrders(nodes,Set.of(),2,false,false).isEmpty());
        assertTrue(XExpressionPostContext.privateRole("com.twitter.android:id/conversation_list"));
        assertTrue(XExpressionPostContext.privateRole("com.twitter.android:id/dm_thread"));
        assertTrue(XExpressionPostContext.privateRole("com.twitter.android:id/chat_list"));
        assertFalse(XExpressionPostContext.privateRole("com.twitter.android:id/dm_tab"));
        assertFalse(XExpressionPostContext.privateRole("com.twitter.android:id/tweet_detail"));
    }
    @Test public void privateScreenOverridesTweetPreview(){
        var nodes=List.of(n(1,"0","tweet_text","A real tweet preview",false,false,true));
        assertEquals(Set.of(1),XExpressionPostContext.bodyOrders(nodes,Set.of(),-1,false,false));
        assertTrue(XExpressionPostContext.bodyOrders(nodes,Set.of(),-1,true,true).isEmpty());
    }
    @Test public void selectedMessagesTabButNotOrdinaryNavigation(){
        assertFalse(XExpressionPostContext.privateChrome("dm_tab","","Messages",false,true,700,750,800));
        assertTrue(XExpressionPostContext.privateChrome("dm_tab","","Messages",true,true,700,750,800));
        assertTrue(XExpressionPostContext.privateChrome("toolbar_title","Chat","",false,false,25,60,800));
        assertFalse(XExpressionPostContext.privateChrome("tweet_text","Messages","",false,false,25,60,800));
        assertFalse(XExpressionPostContext.unambiguousPostHeading("Conversation"));
        assertTrue(XExpressionPostContext.unambiguousPostHeading("Post"));
    }
    @Test public void structuralTimelineCardsAreValidWithoutExplicitBodyId(){
        var nodes=List.of(n(1,"0","tweet_container","",false,false,false),
            n(2,"0/0","timeline_post","Alice @alice",false,true,false),
            n(3,"0/1","text","The ocean carries the light.",false,false,false));
        assertEquals(Set.of(3),XExpressionPostContext.bodyOrders(nodes,Set.of(),-1,false,false));
    }
    @Test public void verifiedPostDetailAndReplyAndPollExclusion(){
        var nodes=List.of(n(1,"0","text","The opened post",false,false,false),
            n(2,"0/1","tweet_text","A reply",false,false,true),
            n(3,"0/2","tweet_text","Poll option",false,false,true));
        assertEquals(Set.of(1,2),XExpressionPostContext.bodyOrders(nodes,Set.of(3),1,true,false));
        assertEquals(Set.of(2),XExpressionPostContext.bodyOrders(nodes,Set.of(3),1,false,false));
    }
}
