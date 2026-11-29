package com.wds.sixstars.contextoverlay;

import android.app.*;
import android.widget.Toast;
import com.wds.sixstars.contextoverlay.tree.NativeTree;
import com.wds.sixstars.contextoverlay.tree.TreeRuntime;
import java.util.*;
import java.util.concurrent.*;

/** Explicit public projection of existing Tree records. Never publishes private
 * understanding, prompts, author/contact metadata or raw screen observations.
 * The user must confirm that selected source posts are public and redistributable:
 * possession of an X status URL is not proof of public visibility. */
final class PublicTreePublishing {
    private static final ExecutorService WORK=Executors.newSingleThreadExecutor(r->{Thread t=new Thread(r,"RootsPublicProjection");t.setDaemon(true);return t;});
    private PublicTreePublishing(){}
    static boolean structuredOriginal(NativeTree.Master record){
        if(record==null||!record.key().startsWith("local:x:"))return false;
        for(NativeTree.Fragment member:record.members())if("record.x.body".equals(member.source()))return true;
        return false;
    }
    static MeshItem project(NativeTree.Master record)throws Exception{
        if(!record.key().startsWith("local:x:"))return null;
        String link=XPostLink.forRecord(record);
        if(link.isEmpty())return null;
        for(NativeTree.Fragment member:record.members()){
            if(!"record.x.body".equals(member.source()))continue;
            String body=member.body(),language=member.language();
            if(body==null||body.trim().isEmpty()||body.length()>3000)return null;
            if(language==null||!language.matches("[a-z]{2,3}"))language="und";
            return MeshItem.create(language,"Public X post",body,link);
        }
        return null;
    }
    static void confirmOne(Activity activity,NativeTree.Master record,Runnable changed){
        try{
            MeshItem item=project(record);
            if(item==null){toast(activity,activity.getString(R.string.roots_ui_only_an_original_x_post_with));return;}
            new AlertDialog.Builder(activity).setTitle(activity.getString(R.string.roots_ui_publish_original_public_post_2))
                .setMessage(activity.getString(R.string.roots_ui_publish_original_confirmation, item.text(), item.link()))
                .setNegativeButton(R.string.roots_ui_cancel,null).setPositiveButton(R.string.roots_ui_publish,(d,w)->publish(activity,Collections.singletonList(item),changed)).show();
        }catch(Exception failure){toast(activity,activity.getString(R.string.roots_ui_record_is_not_eligible_for_public));}
    }
    static void choose(Activity activity,Runnable changed){
        if(!NativeTree.available()){toast(activity,activity.getString(R.string.roots_ui_native_tree_unavailable_2));return;}
        WORK.execute(()->{
            try{
                TreeRuntime tree=TreeRuntime.get(activity);List<MeshItem> items=new ArrayList<>();
                Set<String> seen=new HashSet<>();
                for(NativeTree.Master record:tree.allRecords("",200)){
                    MeshItem item=project(record);if(item!=null&&seen.add(item.id()))items.add(item);
                    if(items.size()>=60)break;
                }
                activity.runOnUiThread(()->{
                    if(activity.isDestroyed())return;
                    if(items.isEmpty()){toast(activity,activity.getString(R.string.roots_ui_no_recent_original_posts_with_exact));return;}
                    String[] labels=new String[items.size()];boolean[] chosen=new boolean[items.size()];
                    for(int i=0;i<items.size();i++){
                        MeshItem item=items.get(i);String body=item.text().replace('\n',' ');
                        labels[i]=(body.length()>160?body.substring(0,160)+"…":body)+"\n"+item.link();
                    }
                    new AlertDialog.Builder(activity).setTitle(activity.getString(R.string.roots_ui_select_public_records_to_publish))
                        .setMultiChoiceItems(labels,chosen,(d,i,on)->chosen[i]=on)
                        .setNegativeButton(R.string.roots_ui_cancel,null).setPositiveButton(R.string.roots_ui_review_selection,(d,w)->{
                            List<MeshItem> selected=new ArrayList<>();for(int i=0;i<items.size();i++)if(chosen[i])selected.add(items.get(i));
                            if(selected.isEmpty()){toast(activity,activity.getString(R.string.roots_ui_no_records_selected));return;}
                            new AlertDialog.Builder(activity).setTitle(activity.getString(R.string.roots_ui_publish_records_title, selected.size()))
                                .setMessage(activity.getString(R.string.roots_ui_confirm_all_selected_original_posts_are))
                                .setNegativeButton(R.string.roots_ui_cancel,null).setPositiveButton(R.string.roots_ui_publish,(confirm,which)->publish(activity,selected,changed)).show();
                        }).show();
                });
            }catch(Exception|LinkageError error){activity.runOnUiThread(()->toast(activity,activity.getString(R.string.roots_ui_could_not_load_recent_tree_records)));}
        });
    }
    private static void publish(Activity activity,List<MeshItem> selected,Runnable changed){
        TreeRuntime tree=TreeRuntime.get(activity);long epoch=tree.captureEpoch();
        WORK.execute(()->{
            int done=0;
            try{for(MeshItem item:selected){item.store(tree,epoch);done++;}}
            catch(Exception|LinkageError failure){/* Report partial completion, never claim all published. */}
            int count=done;MeshPeer.get(activity).invalidateEncounterPublicationCount();EncounterService.refreshDiscovery();
            activity.runOnUiThread(()->{if(!activity.isDestroyed()){changed.run();toast(activity,activity.getString(R.string.roots_ui_publish_records_result, count, selected.size()));}});
        });
    }
    private static void toast(Activity activity,String text){if(!activity.isDestroyed())Toast.makeText(activity,text,Toast.LENGTH_LONG).show();}
}
