package com.wds.sixstars.contextoverlay;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/** Poll choices are independent display occurrences, never post bodies.
 * Only actual visible accessibility labels are eligible. A generic Compose
 * button needs corroboration from a sibling choice group and a poll footer. */
final class XPollOptionReader {
    private XPollOptionReader() {}
    record Option(XPostDetailContextService.Surface label,
                  XPostDetailContextService.Surface control, String text) {}

    private static String role(String id) {
        String r=id==null?"":id.toLowerCase(Locale.ROOT);
        return r.substring(r.lastIndexOf('/')+1).replace("_","").replace("-","");
    }
    private static boolean pollRole(String id) {
        String r=role(id);
        return (r.contains("poll")||r.contains("voteoption")||r.contains("votechoice"))
            && !r.contains("count")&&!r.contains("time")&&!r.contains("footer")
            && !r.contains("status")&&!r.contains("total")&&!r.contains("duration");
    }
    private static boolean optionRole(String id) {
        String r=role(id);
        return r.contains("polloption")||r.contains("pollchoice")||r.contains("pollanswer")
            ||r.contains("voteoption")||r.contains("votechoice");
    }
    private static boolean button(XPostDetailContextService.Surface s) {
        String c=s.node().className().toLowerCase(Locale.ROOT);
        return s.clickable()||c.endsWith(".button")||c.endsWith(".radiobutton")||c.endsWith(".checkbox");
    }
    static boolean footer(String value) {
        String s=value.trim().toLowerCase(Locale.ROOT);
        return s.matches("(?s).*\\b\\d[\\d,.]*\\s+votes?\\b.*")
            ||s.matches("(?s).*\\d[\\d,.]*\\s*票(?:[\\s·•・].*|$)")
            ||s.matches("(?s).*\\d[\\d,.]*\\s*votes?\\s*[·•].*");
    }
    private static boolean label(String value) {
        String s=value.trim();
        return !s.isEmpty()&&s.length()<=300&&PostLanguage.letters(s)>0&&!footer(s)
            &&!s.matches("(?i)^(?:poll|vote|votes|投票|投票する|results|view results|show results|"
                +"message|follow|following|reply|repost|like|share|bookmark|post options|"
                +"show translation|show original|discover more|explain this post with grok)$")
            &&!s.matches("(?i)^\\d[\\d,.]*\\s*(?:%|votes?|票)?$")
            &&!XAuthorNameHeuristics.looksLikeHandle(s)
            &&!XAuthorNameHeuristics.looksCompositeHeader(s);
    }
    private static String parent(String path) {
        int slash=path.lastIndexOf('/');
        return slash<0?"":path.substring(0,slash);
    }
    private static boolean within(String path,String ancestor) {
        return XTimelineCardRecords.under(path,ancestor);
    }
    private static boolean sameScope(XPostDetailContextService.Surface a,XPostDetailContextService.Surface b) {
        return a.cardOwner().equals(b.cardOwner());
    }
    private static boolean choiceBox(XPostDetailContextService.Surface s,int width,int height) {
        return s.top()>=0&&s.bottom()<=height&&s.width()>=width/3
            &&s.height()>=8&&s.height()<=Math.max(80,width/6);
    }
    private static boolean better(Option a,Option b) {
        // A child's actual text is more precise than its merged button description.
        if(a.label().fromDescription()!=b.label().fromDescription())return !a.label().fromDescription();
        return a.label().node().path().length()>b.label().node().path().length();
    }
    static List<Option> select(List<XPostDetailContextService.Surface> visible,
            int width,int height,boolean detail,int headingBottom) {
        List<Option> result=new ArrayList<>();
        Map<String,Option> explicit=new LinkedHashMap<>(),generic=new LinkedHashMap<>();
        for(var s:visible) {
            var n=s.node();
            String value=TextFingerprint.normalized(s.value());
            if(!n.primary()||!label(value)||s.width()<8||s.height()<8
                ||s.top()<0||s.bottom()>height||s.right()<=0||s.left()>=width
                ||(s.cardOwner().isEmpty()&&(!detail||s.top()<headingBottom)))continue;
            boolean inPoll=false,explicitOption=false;
            XPostDetailContextService.Surface control=null;
            for(var a:visible) {
                if(!sameScope(s,a)||!within(n.path(),a.node().path())||a.node().card())continue;
                if(pollRole(a.node().id()))inPoll=true;
                if(optionRole(a.node().id()))explicitOption=true;
                if((button(a)||optionRole(a.node().id()))&&choiceBox(a,width,height)
                    &&(control==null||a.node().path().length()>control.node().path().length()))control=a;
            }
            // Do not treat the description of an entire poll as a choice.
            if(pollRole(n.id())&&!optionRole(n.id())&&control==null)continue;
            boolean descendantLabel=false;
            for(var a:visible)if(a!=s&&sameScope(s,a)&&within(a.node().path(),n.path())
                &&!a.node().path().equals(n.path())&&label(a.value())){descendantLabel=true;break;}
            if(descendantLabel&&!explicitOption)continue;
            if(inPoll&&(explicitOption||control!=null||!s.fromDescription())) {
                var box=control==null?s:control;
                Option o=new Option(s,box,value);
                String key=box.node().path();
                Option old=explicit.get(key);
                if(old==null||better(o,old))explicit.put(key,o);
            } else if(control!=null) {
                Option o=new Option(s,control,value);
                String key=control.node().path();
                Option old=generic.get(key);
                if(old==null||better(o,old))generic.put(key,o);
            }
        }
        result.addAll(explicit.values());
        Map<String,List<Option>> groups=new LinkedHashMap<>();
        for(var o:generic.values()) {
            var c=o.control();
            groups.computeIfAbsent(c.cardOwner()+"|"+parent(c.node().path()),k->new ArrayList<>()).add(o);
        }
        for(var group:groups.values()) {
            if(group.size()<2||group.size()>4)continue;
            group.sort(Comparator.comparingInt(o->o.control().top()));
            var first=group.get(0).control();
            var last=group.get(group.size()-1).control();
            boolean aligned=true;
            for(int i=1;i<group.size();i++) {
                var c=group.get(i).control();var prev=group.get(i-1).control();
                if(Math.abs(c.left()-first.left())>width/24||Math.abs(c.right()-first.right())>width/24
                    ||Math.abs(c.height()-first.height())>Math.max(8,first.height()/3)
                    ||c.top()<prev.bottom()||c.top()-prev.bottom()>first.height()) {aligned=false;break;}
            }
            if(!aligned)continue;
            boolean hasFooter=false;
            for(var s:visible)if(sameScope(first,s)&&footer(s.value())
                &&s.top()>=last.bottom()&&s.top()-last.bottom()<width/3){hasFooter=true;break;}
            if(hasFooter)result.addAll(group);
        }
        result.sort(Comparator.comparingInt(o->o.control().top()));
        // A merged button and its explicit child can refer to the same row.
        List<Option> unique=new ArrayList<>();
        for(var o:result) {
            boolean duplicate=false;
            for(var prior:unique)if(sameScope(o.control(),prior.control())
                &&o.text().equals(prior.text())&&
                (within(o.control().node().path(),prior.control().node().path())
                    ||within(prior.control().node().path(),o.control().node().path()))){duplicate=true;break;}
            if(!duplicate)unique.add(o);
        }
        return List.copyOf(unique);
    }
}
