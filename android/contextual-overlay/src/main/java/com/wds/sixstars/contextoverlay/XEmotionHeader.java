package com.wds.sixstars.contextoverlay;

import android.graphics.Rect;
import java.util.List;
import java.util.Map;
import java.util.Locale;

/** Measured header/time geometry, never estimated from a guessed tweet ID. */
final class XEmotionHeader {
    final Rect bounds;
    final String timestamp;
    final boolean replacesTime;
    XEmotionHeader(Rect bounds,String timestamp,boolean replacesTime){
        this.bounds=new Rect(bounds);this.timestamp=timestamp;this.replacesTime=replacesTime;
    }
    static boolean privateRole(String id){
        String s=id==null?"":id.toLowerCase(Locale.ROOT);
        return s.contains("direct_message")||s.contains("dm_")||s.contains("message_thread")||s.contains("message_composer")||
            s.contains("protected_account")||s.contains("private_message");
    }
    private static boolean timeNode(XTimelineCardRecords.Node n){
        String value=n.text().trim(),id=n.id().toLowerCase(Locale.ROOT);
        if(value.isEmpty()||value.length()>32||value.contains("@")||value.contains("\n"))return false;
        boolean explicit=id.contains("timestamp")||id.contains("tweet_time")||id.contains("post_time")||id.contains("created_at");
        return explicit||value.matches("(?i)(?:[·•]\\s*)?(?:\\d+\\s*[smhdwy]|\\d{1,2}\\s+[\\p{L}]{3,12}(?:\\s+\\d{2,4})?|[\\p{L}]{3,12}\\s+\\d{1,2}(?:,?\\s+\\d{2,4})?)");
    }
    static void attach(List<TextCandidate> candidates,List<XTimelineCardRecords.Node> nodes,
            XTimelineCardRecords.Result joined,Map<Integer,Rect> boxes,java.util.Set<Integer> clickable,
            int width,int height,float density){
        if(nodes.stream().anyMatch(n->privateRole(n.id())))return;
        for(TextCandidate c:candidates){
            if(c.authorName||c.pollOption||c.fromDescription||c.text.isEmpty()||c.text.length()>1100)continue;
            String card=joined.cardByOrder().get(c.order);
            if(card==null)continue;
            XTimelineCardRecords.Node body=joined.primaryBodies().get(card);
            if(body==null||body.order()!=c.order||!body.primary())continue;
            XTimelineCardRecords.Node header=null;
            for(var n:nodes)if(n.header()&&n.primary()&&n.path().startsWith(card+"/")&&
                    n.path().substring(card.length()+1).indexOf('/')<0){
                if(header!=null){header=null;break;}header=n;
            }
            // A verified primary body in an actual conversation card remains
            // eligible when a newer X release does not expose a header ID.
            if(header==null&&!body.bodyRole())continue;
            c.emotionEligible=true;
            Rect time=null;String timestamp="";XTimelineCardRecords.Node timeOwner=null;
            for(var n:nodes){
                if(!n.primary()||!XTimelineCardRecords.under(n.path(),header==null?card:header.path())||!timeNode(n))continue;
                if(header==null&&!n.id().toLowerCase(Locale.ROOT).matches(".*(?:timestamp|tweet_time|post_time|created_at).*"))continue;
                Rect box=boxes.get(n.order());
                if(box==null||box.width()<=0||box.height()<=0||box.bottom>c.bounds.top+dp(2,density))continue;
                if(time!=null&&!time.equals(box)){time=null;timeOwner=null;break;}
                time=new Rect(box);timestamp=n.text().trim();timeOwner=n;
            }
            if(time!=null&&timeOwner!=null&&time.top>=dp(24,density)&&time.bottom<=height&&time.left>=c.bounds.left&&time.right<=width){
                // Extend only into observed blank header space, not author
                // text, menus, another card or the post body.
                int right=Math.max(time.right,Math.min(width-dp(38,density),c.postBounds.right-dp(38,density)));
                Rect headerBox=header==null?null:boxes.get(header.order());
                if(headerBox!=null&&headerBox.right>=time.right)right=Math.min(right,headerBox.right);
                boolean overlap=false;
                for(var n:nodes){
                    if(n.order()==timeOwner.order()||XTimelineCardRecords.under(timeOwner.path(),n.path()))continue;
                    Rect other=boxes.get(n.order());
                    if(other==null||other.bottom<=time.top||other.top>=time.bottom)continue;
                    if(n.text().trim().isEmpty()&&n.description().trim().isEmpty()&&!clickable.contains(n.order()))continue;
                    if(other.left>=time.right)right=Math.min(right,other.left-dp(2,density));
                    else if(other.right>time.left&&other.left<time.right){overlap=true;break;}
                }
                if(!overlap&&right>=time.right&&right-time.left>=dp(20,density)){
                    c.emotionHeader=new XEmotionHeader(new Rect(time.left,time.top,right,time.bottom),timestamp,true);
                    continue;
                }
            }
            // If X merges or hides the timestamp, use measured unused avatar
            // gutter below the enlarged name button. Never cover body text.
            if(c.avatarBounds.isEmpty())continue;
            int left=Math.max(0,c.postBounds.left+dp(2,density));
            int right=c.bounds.left-dp(3,density);
            int top=Math.max(c.bounds.top,c.avatarBounds.bottom+dp(52,density));
            int bottom=Math.min(height,c.bounds.bottom);
            if(right-left>=dp(34,density)&&bottom-top>=dp(44,density)&&top>=dp(24,density))
                c.emotionHeader=new XEmotionHeader(new Rect(left,top,right,top+dp(44,density)),timestamp,false);
        }
    }
    private static int dp(int v,float density){return Math.max(1,Math.round(v*density));}
}
