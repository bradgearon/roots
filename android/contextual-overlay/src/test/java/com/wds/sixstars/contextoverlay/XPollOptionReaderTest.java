package com.wds.sixstars.contextoverlay;

import java.util.ArrayList;
import java.util.List;
import org.junit.Test;
import static org.junit.Assert.*;

public class XPollOptionReaderTest {
    private static XPostDetailContextService.Surface surface(int order,String path,String id,String text,
            String description,String cls,boolean clickable,int left,int top,int right,int bottom,String owner){
        var node=new XTimelineCardRecords.Node(order,path,id,cls,text,description,false,false,
            false,false,true,List.of(),"");
        return new XPostDetailContextService.Surface(node,left,top,right,bottom,owner,clickable);
    }
    private static List<XPostDetailContextService.Surface> poll(String owner,boolean semantic,boolean footer){
        var nodes=new ArrayList<XPostDetailContextService.Surface>();
        String root=owner.isEmpty()?"0/1":owner+"/5";
        if(semantic)nodes.add(surface(1,root,"poll","","","android.view.View",false,100,400,980,840,owner));
        String[] labels={"散歩","ぬりえ","読書","お茶"};
        for(int i=0;i<labels.length;i++){
            int top=420+i*90;
            nodes.add(surface(2+i*2,root+"/"+i,semantic?"poll_option":"","",
                "","android.view.View",true,100,top,980,top+80,owner));
            nodes.add(surface(3+i*2,root+"/"+i+"/0","",labels[i],"","android.widget.TextView",false,
                480,top+20,600,top+60,owner));
        }
        if(footer)nodes.add(surface(20,root+"/4","","2 votes • 23 hours 37 minutes left","",
            "android.widget.TextView",false,100,800,800,850,owner));
        return nodes;
    }
    @Test public void semanticChoicesAreIndependentAndInOrder(){
        var found=XPollOptionReader.select(poll("0/2",true,false),1080,2400,false,0);
        assertEquals(List.of("散歩","ぬりえ","読書","お茶"),found.stream().map(XPollOptionReader.Option::text).toList());
        assertEquals(4,found.stream().map(o->o.control().node().path()).distinct().count());
    }
    @Test public void genericComposeChoicesRequirePollFooter(){
        assertTrue(XPollOptionReader.select(poll("0/2",false,false),1080,2400,false,0).isEmpty());
        var found=XPollOptionReader.select(poll("0/2",false,true),1080,2400,false,0);
        assertEquals(4,found.size());
    }
    @Test public void detailPollDoesNotRequireTimelineCard(){
        assertEquals(4,XPollOptionReader.select(poll("",false,true),1080,2400,true,140).size());
        assertTrue(XPollOptionReader.select(poll("",false,true),1080,2400,false,0).isEmpty());
    }
    @Test public void neverInventChoicesWhenAccessibilityDoesNotExposeLabels(){
        var nodes=new ArrayList<>(poll("",true,true));
        nodes.removeIf(s->s.node().className().endsWith("TextView")&&!XPollOptionReader.footer(s.value()));
        assertTrue(XPollOptionReader.select(nodes,1080,2400,true,140).isEmpty());
    }
}
