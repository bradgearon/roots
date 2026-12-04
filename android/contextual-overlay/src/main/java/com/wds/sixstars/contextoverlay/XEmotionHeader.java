package com.wds.sixstars.contextoverlay;

import android.graphics.Rect;
import java.util.List;
import java.util.Map;
import java.util.Locale;

/** Measured header/time geometry, never estimated from a guessed tweet ID. */
final class XEmotionHeader {
    final Rect bounds;
    final Rect alternateBounds;
    final String timestamp;
    final boolean replacesTime;
    XEmotionHeader(Rect bounds,String timestamp,boolean replacesTime){
        this(bounds,null,timestamp,replacesTime);
    }
    XEmotionHeader(Rect bounds,Rect alternateBounds,String timestamp,boolean replacesTime){
        this.bounds=new Rect(bounds);this.alternateBounds=alternateBounds==null?null:new Rect(alternateBounds);
        this.timestamp=timestamp;this.replacesTime=replacesTime;
    }
    static boolean privateRole(String id){
        String s=id==null?"":id.toLowerCase(Locale.ROOT);
        return s.contains("direct_message")||s.contains("dm_")||s.contains("message_thread")||s.contains("message_composer")||
            s.contains("protected_account")||s.contains("private_message");
    }
    private static boolean explicitTimeRole(String id){
        String s=id.toLowerCase(Locale.ROOT);
        return s.contains("timestamp")||s.contains("tweet_time")||s.contains("post_time")||
            s.contains("status_time")||s.contains("created_at");
    }
    private static String timestamp(XTimelineCardRecords.Node n){
        String value=n.text().trim();
        // Some X versions expose the relative timestamp only as a content
        // description. Require a standalone time label, not a merged author.
        if(value.isEmpty())value=n.description().trim();
        if(value.isEmpty()||value.length()>32||value.contains("@")||value.contains("\n"))return "";
        boolean compact=value.matches("(?i)(?:[·•]\\s*)?(?:\\d+\\s*[smhdwy]|\\d{1,2}\\s+[\\p{L}]{3,12}(?:\\s+\\d{2,4})?|[\\p{L}]{3,12}\\s+\\d{1,2}(?:,?\\s+\\d{2,4})?)");
        boolean relative=value.matches("(?i)\\d+\\s+(?:second|minute|hour|day|week|month|year)s?\\s+ago");
        return compact||explicitTimeRole(n.id())&&(!n.text().isBlank()||relative)?value:"";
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
                if(!n.primary()||!XTimelineCardRecords.under(n.path(),header==null?card:header.path()))continue;
                String label=timestamp(n);
                if(label.isEmpty())continue;
                if(header==null&&!explicitTimeRole(n.id()))continue;
                Rect box=boxes.get(n.order());
                if(box==null||box.width()<=0||box.height()<=0||box.bottom>c.bounds.top+dp(2,density))continue;
                if(time!=null&&!time.equals(box)){time=null;timeOwner=null;break;}
                time=new Rect(box);timestamp=label;timeOwner=n;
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
            // Merged/missing timestamp: use the measured CARD, not the body
            // rectangle (which can end before the avatar on a one-line post).
            // Publish both safe alternatives; the renderer knows whether the
            // clipped-name control actually exists in the current frame.
            Rect cardBox=null;
            for(var n:nodes)if(n.card()&&n.path().equals(card)){
                Rect measured=boxes.get(n.order());
                if(measured!=null&&!measured.isEmpty()){cardBox=measured;break;}
            }
            if(cardBox==null||!cardBox.contains(c.bounds)||c.avatarBounds.isEmpty())continue;
            Rect gutter=safeGutter(c,card,cardBox,nodes,boxes,clickable,width,height,density,false);
            Rect alternate=safeGutter(c,card,cardBox,nodes,boxes,clickable,width,height,density,true);
            if(gutter!=null)c.emotionHeader=new XEmotionHeader(gutter,alternate,timestamp,false);
            else if(alternate!=null)c.emotionHeader=new XEmotionHeader(alternate,timestamp,false);
        }
    }
    private static Rect safeGutter(TextCandidate c,String card,Rect cardBox,
            List<XTimelineCardRecords.Node> nodes,Map<Integer,Rect> boxes,java.util.Set<Integer> clickable,
            int width,int height,float density,boolean reserveName){
        var p=AutoDetailsPlacementService.locateEmotionGutter(c.bounds.left,cardBox.left,
            cardBox.top,cardBox.bottom,c.avatarBounds.left,c.avatarBounds.top,c.avatarBounds.right,
            c.avatarBounds.bottom,width,height,density,reserveName);
        if(p==null)return null;
        Rect gutter=new Rect(p.x,p.y,p.x+p.width,p.y+p.height);
        // Enclosing conversation ancestors are not obstructions; their
        // independently measured descendants and neighboring cards are.
        for(var n:nodes){
            if(XTimelineCardRecords.under(card,n.path()))continue;
            Rect other=boxes.get(n.order());
            if(other==null||!Rect.intersects(gutter,other))continue;
            if(!n.text().isBlank()||!n.description().isBlank()||clickable.contains(n.order()))return null;
        }
        return gutter;
    }
    private static int dp(int v,float density){return Math.max(1,Math.round(v*density));}
}
