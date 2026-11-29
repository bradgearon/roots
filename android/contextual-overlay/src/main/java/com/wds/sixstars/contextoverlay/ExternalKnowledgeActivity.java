package com.wds.sixstars.contextoverlay;

import android.app.*;
import android.os.Bundle;
import android.widget.*;
import com.wds.sixstars.contextoverlay.tree.TreeRuntime;
import java.util.*;
import java.util.concurrent.*;

/** External receipt history; records normally already live in the main Tree. */
public final class ExternalKnowledgeActivity extends Activity {
    private final ExecutorService work=Executors.newSingleThreadExecutor();
    private LinearLayout items;
    private TextView status;
    @Override protected void onCreate(Bundle saved){
        super.onCreate(saved);
        LinearLayout shell=RootsUi.shell(this);
        shell.addView(RootsUi.header(this,getString(R.string.roots_ui_external),getString(R.string.roots_ui_external_sub)));
        ScrollView scroll=new ScrollView(this);items=RootsUi.column(this);
        items.setPadding(RootsUi.dp(this,16),0,RootsUi.dp(this,16),0);scroll.addView(items);
        status=RootsUi.text(this,getString(R.string.roots_ui_loading_public_knowledge),13,RootsUi.MUTED,false);shell.addView(status);
        shell.addView(RootsUi.action(this,getString(R.string.roots_ui_refresh),this::load));
        shell.addView(scroll,new LinearLayout.LayoutParams(-1,0,1));
        shell.addView(RootsUi.action(this,getString(R.string.roots_ui_encounters),this::finish));setContentView(shell);ExternalTreeImport.schedule(this);load();
    }
    private void load(){
        if(work.isShutdown())return;
        work.execute(()->{
            try{
                List<ExternalKnowledgeStore.Publication> rows=ExternalKnowledgeStore.get(this).recent(100);
                runOnUiThread(()->{if(!isDestroyed())render(rows);});
            }catch(Exception failure){runOnUiThread(()->status.setText(getString(R.string.roots_ui_could_not_read_external_publications)));}
        });
    }
    private void render(List<ExternalKnowledgeStore.Publication> rows){
        items.removeAllViews();status.setText(getString(R.string.roots_ui_1_s_recent_receipts_automatically_retained, rows.size()));
        for(var row:rows){
            MeshItem item=row.item();
            LinearLayout card=RootsUi.card(this,items);
            card.addView(RootsUi.text(this,item.topic(),16,RootsUi.TEXT,true));
            TextView body=RootsUi.text(this,item.text(),14,RootsUi.TEXT,false);body.setTextIsSelectable(true);card.addView(body);
            card.addView(RootsUi.text(this,getString(R.string.roots_ui_source_peer_1_s_2_s, row.peer().substring(0,12), item.id().substring(0,12), item.language()),12,RootsUi.MUTED,false));
            if(!item.link().isEmpty())card.addView(RootsUi.text(this,item.link(),12,RootsUi.MUTED,false));
            card.addView(RootsUi.text(this,row.promoted() ? getString(R.string.roots_ui_retained_in_main_tree) : getString(R.string.roots_ui_pending_tree_retention),13,RootsUi.ACCENT,false));
            if(!row.promoted())card.addView(RootsUi.action(this,getString(R.string.roots_ui_retry_tree_retention),()->confirm(item)));
        }
    }
    private void confirm(MeshItem item){
        new AlertDialog.Builder(this).setTitle(getString(R.string.roots_ui_bring_public_knowledge_into_your_tree))
            .setMessage(getString(R.string.roots_ui_copies_the_selected_publication_with_its))
            .setNegativeButton(R.string.roots_ui_cancel,null).setPositiveButton(R.string.roots_ui_bring_inside,(d,w)->{
                TreeRuntime tree=TreeRuntime.get(this);long epoch=tree.captureEpoch();
                if(work.isShutdown())return;
                work.execute(()->{try{
                    ExternalKnowledgeStore.get(this).promote(item.id(),tree,epoch);
                    runOnUiThread(()->{if(!isDestroyed()){Toast.makeText(this,getString(R.string.roots_ui_imported_into_your_tree),Toast.LENGTH_SHORT).show();load();}});
                }catch(Exception|LinkageError e){runOnUiThread(()->status.setText(getString(R.string.roots_ui_import_failed_no_private_access_granted)));}});
            }).show();
    }
    @Override protected void onDestroy(){work.shutdownNow();super.onDestroy();}
}
