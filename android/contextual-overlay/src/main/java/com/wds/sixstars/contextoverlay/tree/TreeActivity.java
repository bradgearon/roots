package com.wds.sixstars.contextoverlay.tree;

import android.app.Activity;
import android.app.AlertDialog;
import android.os.Bundle;
import android.widget.AbsListView;
import android.widget.Button;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ListView;
import android.widget.TextView;
import com.wds.sixstars.contextoverlay.OverlayPreferences;
import com.wds.sixstars.contextoverlay.OverlayDiagnostics;
import com.wds.sixstars.contextoverlay.RootsUi;
import com.wds.sixstars.contextoverlay.R;
import com.wds.sixstars.contextoverlay.KnowledgeRecordAdapter;
import com.wds.sixstars.contextoverlay.KnowledgeRecordActions;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/** Native-backed local Tree viewer. Search and writes never run on the UI thread. */
public final class TreeActivity extends Activity {
    private final ExecutorService reader=Executors.newSingleThreadExecutor();
    private TreeRuntime runtime;
    private TextView status,branchLabel;
    private EditText search;
    private KnowledgeRecordAdapter adapter;
    private final ArrayList<NativeTree.Master> rows=new ArrayList<>();
    private TextView summary;
    private boolean rawMode;
    private long generation, before, branch;
    private String term="";
    private boolean loading,ended,closed,refreshOnResume;
    @Override protected void onCreate(Bundle saved){
        super.onCreate(saved);
        LinearLayout shell=RootsUi.shell(this);
        shell.addView(RootsUi.header(this,getString(R.string.roots_ui_tree),getString(R.string.roots_ui_tree_sub)));
        LinearLayout layout=RootsUi.column(this);
        int inset=RootsUi.dp(this,16);
        layout.setPadding(inset,0,inset,inset);
        shell.addView(layout,new LinearLayout.LayoutParams(-1,0,1));
        shell.addView(RootsUi.action(this,getString(R.string.roots_ui_back),this::finish));
        if(!NativeTree.available()){
            LinearLayout card=RootsUi.card(this,layout);
            card.addView(RootsUi.text(this,getString(R.string.roots_ui_tree_unavailable),19,RootsUi.TEXT,true));
            TextView missing=RootsUi.text(this,
                getString(R.string.roots_ui_1_s_build_roots_with_the, NativeTree.unavailableReason()),15,RootsUi.MUTED,false);
            missing.setPadding(0,inset,0,inset);card.addView(missing);
            TextView command=RootsUi.text(this,
                getString(R.string.roots_ui_build_android_cmd_app_installdebug_prootsenabletree),
                13,RootsUi.TEXT,false);
            command.setTextIsSelectable(true);card.addView(command);
            card.addView(RootsUi.text(this,getString(R.string.roots_ui_replace_g_sdk_sqlite_with_your),13,RootsUi.MUTED,false));
            android.widget.ScrollView scroll=new android.widget.ScrollView(this);
            shell.removeView(layout);scroll.addView(layout);
            shell.addView(scroll,1,new LinearLayout.LayoutParams(-1,0,1));
            setContentView(shell);return;
        }
        runtime=TreeRuntime.get(this);
        summary=RootsUi.text(this,getString(R.string.roots_ui_local_knowledge),13,RootsUi.ACCENT,true);layout.addView(summary);
        status=new TextView(this);
        // Keep diagnostic details out of the scrollable record area.
        LinearLayout tools=new LinearLayout(this);
        tools.addView(button(getString(R.string.roots_ui_diagnostics),()->{
            refreshStatus();
            TextView details=RootsUi.text(this,getString(R.string.roots_ui_1_s_accessibility_2_s, runtime.status(), OverlayDiagnostics.summary(this)),13,RootsUi.TEXT,false);
            int p=RootsUi.dp(this,16);details.setPadding(p,p,p,p);
            android.widget.ScrollView scroll=new android.widget.ScrollView(this);scroll.addView(details);
            new AlertDialog.Builder(this).setTitle(getString(R.string.roots_ui_tree_diagnostics)).setView(scroll)
                .setNeutralButton(R.string.roots_ui_compile_gguf,(dialog,w)->{runtime.requestSnapshot();refreshStatus();})
                .setPositiveButton(R.string.roots_ui_close,null).show();
        }),new LinearLayout.LayoutParams(0,-2,1));
        tools.addView(button(getString(R.string.roots_ui_capture),()->{
            if(runtime.enabled())runtime.setEnabled(false);else consent();
            refreshStatus();
        }),new LinearLayout.LayoutParams(0,-2,1));
        layout.addView(tools);
        search=new EditText(this);search.setSingleLine(true);search.setHint(getString(R.string.roots_ui_search));layout.addView(search);
        layout.addView(button(getString(R.string.roots_ui_search_refresh_feed),this::reset));
        branchLabel=new TextView(this);branchLabel.setText(getString(R.string.roots_ui_branch_all_records));layout.addView(branchLabel);
        Button mode=button(getString(R.string.roots_ui_view_grouped_records),()->{rawMode=!rawMode;reset();});
        mode.setOnClickListener(v->{rawMode=!rawMode;mode.setText(rawMode ? getString(R.string.roots_ui_view_all_raw_fragments) : getString(R.string.roots_ui_view_grouped_records));reset();});
        layout.addView(mode);
        LinearLayout controls=new LinearLayout(this);
        controls.addView(button(getString(R.string.roots_ui_branches),this::chooseBranch),new LinearLayout.LayoutParams(0,-2,1));
        controls.addView(button(getString(R.string.roots_ui_agent),this::createAgent),new LinearLayout.LayoutParams(0,-2,1));
        controls.addView(button(getString(R.string.roots_ui_remove),this::removeAgent),new LinearLayout.LayoutParams(0,-2,1));
        layout.addView(controls);
        ListView list=new ListView(this);
        adapter=new KnowledgeRecordAdapter(this,rows);
        list.setDivider(null);list.setSelector(android.R.color.transparent);
        list.setAdapter(adapter);layout.addView(list,new LinearLayout.LayoutParams(-1,0,1));
        list.setOnItemClickListener((parent,view,position,id)->{
            if(position<rows.size())KnowledgeRecordActions.open(this,rows.get(position),()->{reset();refreshStatus();});
        });
        list.setOnItemLongClickListener((parent,view,position,id)->{
            if(position>=rows.size())return false;
            KnowledgeRecordActions.options(this,rows.get(position),()->{reset();refreshStatus();});return true;
        });
        list.setOnScrollListener(new AbsListView.OnScrollListener(){
            @Override public void onScrollStateChanged(AbsListView v,int state){}
            @Override public void onScroll(AbsListView v,int first,int visible,int total){
                if(total>0&&visible>0&&first+visible>=total-4)load();
            }
        });
        layout.addView(button(getString(R.string.roots_ui_clear_local_tree_and_snapshots),this::clear));
        setContentView(shell);refreshStatus();reset();
    }
    private Button button(String label,Runnable action){Button b=new Button(this);b.setText(label);b.setAllCaps(false);b.setTextColor(RootsUi.TEXT);b.setBackgroundTintList(android.content.res.ColorStateList.valueOf(0xFF164B50));b.setOnClickListener(v->action.run());return b;}
    private void refreshStatus(){
        if(runtime==null||closed)return;
        status.setText(runtime.status());
        summary.setText(getString(R.string.roots_ui_capture_1_s_2_s_items, (runtime.enabled()?"on":"off"), rows.size()));
        reader.execute(()->{
            try{long n=runtime.count();runOnUiThread(()->{if(!closed){status.setText(getString(R.string.roots_ui_1_s_total_stored_fragments_2, runtime.status(), n));summary.setText(getString(R.string.roots_ui_1_s_stored_fragments_capture_2, n, (runtime.enabled()?"on":"off"), rows.size()));}});}
            catch(Exception e){runOnUiThread(()->{if(!closed)status.setText(getString(R.string.roots_ui_1_s_tree_unavailable_2_s, runtime.status(), e.getMessage()));});}
        });
    }
    private void consent(){
        if(!new OverlayPreferences(this).enabled()){
            new AlertDialog.Builder(this).setMessage(getString(R.string.roots_ui_first_enable_the_roots_x_accessibility)).setPositiveButton(android.R.string.ok,null).show();return;
        }
        new AlertDialog.Builder(this).setTitle(getString(R.string.roots_ui_retain_all_visible_x_text_locally))
            .setMessage(getString(R.string.roots_ui_roots_will_retain_accessible_text_displayed))
            .setNegativeButton(R.string.roots_ui_later,null).setPositiveButton(R.string.roots_ui_capture_on,(d,w)->{runtime.setEnabled(true);refreshStatus();}).show();
    }
    private void reset(){
        if(closed||adapter==null)return;
        generation++;before=0;ended=false;loading=false;term=search.getText().toString();
        rows.clear();adapter.notifyDataSetChanged();load();
    }
    private void load(){
        if(closed||loading||ended||adapter==null)return;
        loading=true;long g=generation,b=before,a=branch;String q=term;boolean raw=rawMode;
        reader.execute(()->{
            try{
                List<NativeTree.Master> page;
                if(raw){
                    page=new ArrayList<>();
                    for(NativeTree.Fragment f:runtime.query(q,a,b,30))
                        page.add(new NativeTree.Master(f.sequence(),"",java.util.Collections.singletonList(f)));
                }else page=runtime.records(q,a,b,30);
                runOnUiThread(()->{
                    if(closed||g!=generation)return;
                    rows.addAll(page);
                    if(!page.isEmpty())before=page.get(page.size()-1).sequence();
                    ended=page.size()<30;loading=false;adapter.notifyDataSetChanged();
                    if(rows.isEmpty())summary.setText(raw ? getString(R.string.roots_ui_no_matching_fragments) : getString(R.string.roots_ui_no_grouped_records_yet_browse_x));
                    else summary.setText(getString(R.string.roots_ui_1_s_loaded_capture_2_s, rows.size()+(raw?" fragments":" records"), (runtime.enabled()?"on":"off")));
                });
            }catch(Exception e){runOnUiThread(()->{if(!closed&&g==generation){loading=false;ended=true;status.setText(getString(R.string.roots_ui_query_failed_1_s, e.getMessage()));summary.setText(getString(R.string.roots_ui_query_failed_1_s, e.getMessage()));}});}
        });
    }
    private void chooseBranch(){
        reader.execute(()->{
            try{List<NativeTree.Agent> list=runtime.agents();runOnUiThread(()->{
                if(closed)return;
                String[] names=new String[list.size()+1];names[0]="All knowledge";
                for(int i=0;i<list.size();i++)names[i+1]=list.get(i).name()+" ("+list.get(i).term()+")";
                new AlertDialog.Builder(this).setTitle(getString(R.string.roots_ui_choose_branch)).setItems(names,(d,w)->{
                    branch=w==0?0:list.get(w-1).id();branchLabel.setText(getString(R.string.roots_ui_branch_1_s, names[w]));reset();
                }).show();
            });}catch(Exception e){runOnUiThread(()->{if(!closed)status.setText(getString(R.string.roots_ui_branches_unavailable_1_s, e.getMessage()));});}
        });
    }
    private void createAgent(){
        LinearLayout form=new LinearLayout(this);form.setOrientation(LinearLayout.VERTICAL);
        EditText name=new EditText(this);name.setHint(getString(R.string.roots_ui_branch_name));form.addView(name);
        EditText match=new EditText(this);match.setHint(getString(R.string.roots_ui_literal_interest_phrase));form.addView(match);
        new AlertDialog.Builder(this).setTitle(getString(R.string.roots_ui_create_local_branch_agent)).setView(form)
            .setMessage(getString(R.string.roots_ui_initial_agents_backfill_and_collect_matching))
            .setNegativeButton(R.string.roots_ui_cancel,null).setPositiveButton(R.string.roots_ui_create,(d,w)->runtime.createAgent(name.getText().toString().trim(),match.getText().toString().trim(),error->runOnUiThread(()->{if(!closed){if(error==null){refreshStatus();chooseBranch();}else status.setText(error);}}))).show();
    }
    private void removeAgent(){
        if(branch==0)return;long id=branch;
        new AlertDialog.Builder(this).setMessage(getString(R.string.roots_ui_remove_this_agent_and_its_branch))
            .setNegativeButton(R.string.roots_ui_cancel,null).setPositiveButton(R.string.roots_ui_remove,(d,w)->runtime.removeAgent(id,error->runOnUiThread(()->{if(!closed){if(error==null){branch=0;branchLabel.setText(getString(R.string.roots_ui_branch_all_records));reset();refreshStatus();}else status.setText(error);}}))).show();
    }
    private void clear(){
        new AlertDialog.Builder(this).setTitle(getString(R.string.roots_ui_clear_local_tree)).setMessage(getString(R.string.roots_ui_stops_capture_and_logically_deletes_all))
            .setNegativeButton(R.string.roots_ui_cancel,null).setPositiveButton(R.string.roots_ui_clear,(d,w)->{
                generation++;ended=true;loading=false;rows.clear();adapter.notifyDataSetChanged();
                runtime.clear(error->runOnUiThread(()->{if(!closed){branch=0;branchLabel.setText(getString(R.string.roots_ui_branch_all_records));reset();refreshStatus();if(error!=null)status.setText(error);}}));
            }).show();
    }
    @Override protected void onPause(){refreshOnResume=true;super.onPause();}
    @Override protected void onResume(){
        super.onResume();
        if(runtime!=null){
            refreshStatus();
            if(refreshOnResume)reset();
        }
        refreshOnResume=false;
    }
    @Override protected void onDestroy(){closed=true;generation++;reader.shutdownNow();super.onDestroy();}
}
