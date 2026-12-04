package com.wds.sixstars.contextoverlay;

import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;

/** Expression operates on proven post bodies, not generic text in X.
 * A private screen veto wins over all positive body evidence, including
 * a tweet preview shared inside a direct-message thread. */
final class XExpressionPostContext {
    private XExpressionPostContext(){}
    private static String role(String id){
        if(id==null)return "";
        return id.substring(id.lastIndexOf('/')+1).toLowerCase(Locale.ROOT).replace('-','_');
    }
    static boolean privateRole(String id){
        String s=role(id);
        // The Messages destination is also present on Home. Its mere
        // existence, badge, unread count or navigation icon is not a veto.
        if(s.contains("tab")||s.contains("navigation")||s.contains("nav_")||
            s.contains("badge")||s.contains("unread_count")||s.endsWith("_icon")||
            s.contains("button")||s.contains("send_via")||s.contains("share_via"))return false;
        return s.startsWith("dm_thread")||s.startsWith("dm_conversation")||s.startsWith("dm_list")||
            s.startsWith("dm_inbox")||s.startsWith("dm_composer")||s.startsWith("dm_message")||
            s.startsWith("dm_screen")||s.startsWith("dmconversation")||
            s.contains("direct_message")||s.contains("private_message")||
            s.contains("message_thread")||s.contains("message_composer")||
            s.contains("message_list")||s.contains("message_row")||
            s.contains("message_bubble")||s.contains("message_text")||
            s.contains("messages_list")||s.contains("messages_screen")||
            s.contains("conversation_list")||s.contains("conversation_row")||
            s.equals("inbox")||s.startsWith("inbox_")||
            s.startsWith("chat_list")||s.startsWith("chat_thread")||s.startsWith("chat_message")||
            s.startsWith("chat_composer")||s.startsWith("chat_screen")||s.startsWith("chat_container")||s.startsWith("chatlist")||
            s.startsWith("chatthread")||s.startsWith("chatmessage")||
            s.contains("messaging_screen")||s.contains("messaging_container");
    }
    private static boolean privateLabel(String label){
        if(label==null)return false;
        return Set.of("messages","message requests","direct messages","chat","chats","inbox",
            "new message","new chat","メッセージ","チャット","ダイレクトメッセージ",
            "mensajes","mensagens","messagerie","nachrichten","رسائل","消息","私信","메시지")
            .contains(label.strip().toLowerCase(Locale.ROOT));
    }
    static boolean privateChrome(String id,String text,String description,boolean selected,
                                  boolean clickable,int top,int bottom,int screenHeight){
        String s=role(id);
        if(!privateLabel(text)&&!privateLabel(description))return false;
        if(selected&&(s.contains("tab")||s.contains("nav")||top>=screenHeight*3/4))return true;
        if(PostTextHeuristics.isPostTextId(s))return false;
        // Never use an arbitrary tweet's prose as a screen title.
        return screenHeight>0&&top>=0&&top<screenHeight/5&&bottom>top&&
            bottom-top<=screenHeight/8&&(s.contains("toolbar")||s.contains("title")||
            s.contains("heading")||s.contains("header")&&!clickable);
    }
    static boolean explicitContainer(String id){
        return PostTextHeuristics.isPostContainerId(id)&&!role(id).contains("timeline_item");
    }
    static boolean detailRole(String id){
        return XPostDetailContextService.isDetailContainerId(id)||
            XPostDetailContextService.isReplyContextId(id);
    }
    static boolean unambiguousPostHeading(String value){
        if(value==null)return false;
        return Set.of("post","post details","tweet","ポスト","投稿","スレッド")
            .contains(value.trim().toLowerCase(Locale.ROOT));
    }
    /** Select from the original structural snapshot, before translation
     * scoring, avatar association or generic recycler/list-item heuristics. */
    static Set<Integer> bodyOrders(List<XTimelineCardRecords.Node> nodes,
                                   Set<Integer> polls,int opened,boolean verifiedDetail,boolean privateScene){
        if(privateScene||nodes.stream().anyMatch(n->privateRole(n.id())))return Set.of();
        // Explicit legacy tweet containers supplement the Compose cards.
        List<XTimelineCardRecords.Node> cards=new java.util.ArrayList<>(nodes.size());
        for(var n:nodes){
            if(n.card()||!explicitContainer(n.id()))cards.add(n);
            else cards.add(new XTimelineCardRecords.Node(n.order(),n.path(),n.id(),n.className(),n.text(),
                n.description(),true,n.header(),n.bodyRole(),n.bodySpan(),n.primary(),n.links(),n.language()));
        }
        var joined=XTimelineCardRecords.assemble(cards);
        Set<Integer> structural=new HashSet<>();
        for(var n:joined.primaryBodies().values())structural.add(n.order());
        for(var n:joined.quotedBodies().values())structural.add(n.order());
        Set<Integer> out=new HashSet<>();
        for(var n:nodes){
            if(polls.contains(n.order()))continue;
            boolean explicit=n.primary()&&n.bodyRole()&&PostTextHeuristics.isPostTextId(n.id());
            boolean detail=verifiedDetail&&n.order()==opened&&n.primary();
            if(!explicit&&!structural.contains(n.order())&&!detail)continue;
            String text=n.text().isBlank()?n.description():n.text();
            if(text.isBlank()||text.length()>4000||privateRole(n.id()))continue;
            // A real body ID can legitimately contain a one-word post
            // ("Like", "Home", etc.). Structural body selection already
            // excludes headers/controls. Do not apply translation scoring.
            out.add(n.order());
        }
        return out;
    }
}
