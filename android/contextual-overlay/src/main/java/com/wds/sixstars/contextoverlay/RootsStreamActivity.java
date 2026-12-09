package com.wds.sixstars.contextoverlay;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.Intent;
import android.os.Bundle;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.view.inputmethod.EditorInfo;
import android.widget.BaseAdapter;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ListView;
import android.widget.TextView;
import com.wds.sixstars.contextoverlay.tree.NativeTree;
import com.wds.sixstars.contextoverlay.tree.TreeActivity;
import com.wds.sixstars.contextoverlay.tree.TreeRuntime;
import java.text.DateFormat;
import java.util.ArrayList;
import java.util.Date;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/** First screen: actual retained local observations, never synthetic social data. */
public final class RootsStreamActivity extends Activity {
    private SpatialTimelineDemo spatialDemo;
    private final ExecutorService reader=Executors.newSingleThreadExecutor();
    private final ArrayList<NativeTree.Master> rows=new ArrayList<>();
    private final ArrayList<KnowledgeRank.Ranked> ranked=new ArrayList<>();
    private final java.util.Map<String,KnowledgeRank.Ranked> rankByKey=new java.util.HashMap<>();
    private TreeRuntime runtime;
    private TextView status,empty,more,capture,axonSubscriptions,axonPreview;
    private EditText search;
    private ListView feed;
    private KnowledgeRecordAdapter adapter;
    private long generation;
    private String term="";
    private boolean loading,ended,closed,resumed;
    private long shownWave=-1;
    private final Runnable waveListener=()->runOnUiThread(()->{
        if(closed||!resumed||runtime==null)return;
        long revision=runtime.coordination().revision();
        if(revision==shownWave)return;
        // Avoid jumping the list while the user is reading or a search is in progress.
        if(!loading&&rows.isEmpty())reset();
        else status.setText(getString(R.string.roots_ui_coordination_changed_tap_rank_refresh));
    });
    private final android.os.Handler externalHandler=new android.os.Handler(android.os.Looper.getMainLooper());
    private final Runnable refreshExternal=new Runnable(){
        @Override public void run(){
            if(closed||!resumed||runtime==null)return;
            if(loading){externalHandler.postDelayed(this,500);return;}
            if(feed.getFirstVisiblePosition()<=0)reset();
            else status.setText(getString(R.string.roots_ui_new_external_knowledge_retained_tap_rank));
        }
    };
    private final Runnable externalListener=()->runOnUiThread(()->{
        if(closed||!resumed)return;
        externalHandler.removeCallbacks(refreshExternal);
        externalHandler.postDelayed(refreshExternal,500);
    });
    private final Runnable subscriptionObserver=()->runOnUiThread(()->{if(resumed&&!closed)refreshSubscriptions();});
    private void refreshSubscriptions(){
        if(axonSubscriptions==null)return;
        AxonRegistry.Snapshot registry=AxonRegistry.load(this);
        axonSubscriptions.setText(registry.summary(this)+"  ›");
        List<String> labels=new ArrayList<>();
        for(var entry:registry.entries())if(!entry.blocked()&&labels.size()<3)labels.add(AxonRegistry.display(this,entry));
        if(registry.count()>labels.size())labels.add(getString(R.string.roots_ui_more_count, registry.count()-labels.size()));
        axonPreview.setText(String.join("\n",labels));
        axonPreview.setVisibility(labels.isEmpty()?View.GONE:View.VISIBLE);
    }
    private static final int PAGE=30;

    @Override protected void onCreate(Bundle saved){
        super.onCreate(saved);
        // Experimental build: do not initialize or read the retained Tree in sample mode.
        if(SpatialTimelineDemo.ENABLED){spatialDemo=new SpatialTimelineDemo(this,saved);return;}
        LinearLayout shell=RootsUi.shell(this);
        shell.addView(RootsUi.header(this,"Roots",getString(R.string.roots_ui_stream_sub)));
        LinearLayout tools=RootsUi.column(this);
        tools.setPadding(dp(16),0,dp(16),dp(8));
        shell.addView(tools);
        status=RootsUi.text(this,getString(R.string.roots_ui_local_knowledge),14,RootsUi.ACCENT,true);
        tools.addView(status);

        search=new EditText(this);search.setSingleLine(true);search.setTextSize(15);
        search.setTextColor(RootsUi.TEXT);search.setHintTextColor(RootsUi.MUTED);
        search.setHint(getString(R.string.roots_ui_search));search.setImeOptions(EditorInfo.IME_ACTION_SEARCH);
        search.setBackground(RootsUi.rounded(this,RootsUi.CARD,10,RootsUi.STROKE));
        search.setPadding(dp(12),dp(8),dp(12),dp(8));search.setMinHeight(dp(48));
        tools.addView(search);
        search.setOnEditorActionListener((v,action,event)->{
            if(action==EditorInfo.IME_ACTION_SEARCH){reset();return true;}return false;
        });
        LinearLayout actions=new LinearLayout(this);actions.setPadding(0,dp(8),0,0);
        actions.addView(RootsUi.action(this,getString(R.string.roots_ui_rank),this::reset),new LinearLayout.LayoutParams(0,-2,1));
        TextView tree=RootsUi.action(this,getString(R.string.roots_ui_tree),()->startActivity(new Intent(this,TreeActivity.class)));
        LinearLayout.LayoutParams tp=new LinearLayout.LayoutParams(0,-2,1);tp.leftMargin=dp(8);actions.addView(tree,tp);
        tools.addView(actions);
        LinearLayout network=new LinearLayout(this);network.setPadding(0,dp(6),0,0);
        network.addView(RootsUi.action(this,"Roots Mesh",()->startActivity(new Intent(this,MeshActivity.class))),new LinearLayout.LayoutParams(0,-2,1));
        LinearLayout.LayoutParams historyParams=new LinearLayout.LayoutParams(0,-2,1);historyParams.leftMargin=dp(8);
        network.addView(RootsUi.action(this,getString(R.string.roots_ui_inference),()->startActivity(new Intent(this,InferenceHistoryActivity.class))),historyParams);
        tools.addView(network);
        tools.addView(RootsUi.action(this,"Lotuses",()->startActivity(new Intent(this,CognitiveLotusActivity.class))));
        tools.addView(RootsUi.action(this,"Expression",()->startActivity(new Intent(this,ExpressionActivity.class))));
        axonSubscriptions=RootsUi.action(this,getString(R.string.roots_ui_axons),()->startActivity(new Intent(this,MeshActivity.class)));tools.addView(axonSubscriptions);
        axonPreview=RootsUi.text(this,"",12,RootsUi.MUTED,false);axonPreview.setMaxLines(4);tools.addView(axonPreview);
        axonPreview.setOnClickListener(v->startActivity(new Intent(this,MeshActivity.class)));
        capture=RootsUi.action(this,getString(R.string.roots_ui_capture_on),this::toggleCapture);tools.addView(capture);
        feed=new ListView(this);feed.setDivider(null);feed.setClipToPadding(false);
        feed.setPadding(dp(16),dp(4),dp(16),dp(8));feed.setSelector(android.R.color.transparent);
        adapter=new KnowledgeRecordAdapter(this,rows,rankByKey);
        // Footer before setAdapter, to keep the explicit pagination control.
        more=RootsUi.action(this,getString(R.string.roots_ui_more),this::load);feed.addFooterView(more,null,false);
        feed.setAdapter(adapter);
        feed.setOnItemClickListener((parent,view,position,id)->{if(position<rows.size())KnowledgeRecordActions.open(this,rows.get(position),this::reset);});
        feed.setOnItemLongClickListener((parent,view,position,id)->{if(position>=rows.size())return false;KnowledgeRecordActions.options(this,rows.get(position),this::reset);return true;});
        empty=RootsUi.text(this,getString(R.string.roots_ui_empty),16,RootsUi.MUTED,false);
        empty.setPadding(dp(20),dp(16),dp(20),dp(16));empty.setGravity(Gravity.CENTER);
        android.widget.FrameLayout body=new android.widget.FrameLayout(this);
        body.addView(feed,new android.widget.FrameLayout.LayoutParams(-1,-1));
        body.addView(empty,new android.widget.FrameLayout.LayoutParams(-1,-1));
        showEmpty(true);
        shell.addView(body,new LinearLayout.LayoutParams(-1,0,1));
        shell.addView(RootsUi.navigation(this,false));
        setContentView(shell);
        if(NativeTree.available())runtime=TreeRuntime.get(this);
        else {
            status.setText(getString(R.string.roots_ui_native_tree_unavailable));
            empty.setText(getString(R.string.roots_ui_1_s_build_roots_with_tree, NativeTree.unavailableReason()));
            capture.setText(getString(R.string.roots_ui_settings));capture.setOnClickListener(v->startActivity(new Intent(this,OverlayTranslationSettingsActivity.class)));
            more.setVisibility(View.GONE);
        }
    }

    @Override protected void onResume(){super.onResume();if(spatialDemo!=null){spatialDemo.resume();return;}EncounterSettings.foreground(this);resumed=true;EncounterBindings.get(this).addListener(subscriptionObserver);refreshSubscriptions();MeshServingService.restore(this);if(runtime!=null){runtime.addWaveListener(waveListener);ExternalTreeImport.addListener(externalListener);ExternalTreeImport.schedule(this);reset();}}
    @Override public void onRequestPermissionsResult(int request,String[] permissions,int[] results){
        super.onRequestPermissionsResult(request,permissions,results);if(spatialDemo!=null)return;EncounterSettings.permissionResult(this,request);
    }
    @Override protected void onPause(){if(spatialDemo!=null){spatialDemo.pause();super.onPause();return;}resumed=false;EncounterBindings.get(this).removeListener(subscriptionObserver);ExternalTreeImport.removeListener(externalListener);externalHandler.removeCallbacks(refreshExternal);if(runtime!=null)runtime.removeWaveListener(waveListener);super.onPause();}
    @Override protected void onDestroy(){if(spatialDemo!=null)spatialDemo.close();closed=true;generation++;reader.shutdownNow();super.onDestroy();}
    @Override protected void onSaveInstanceState(Bundle out){if(spatialDemo!=null)spatialDemo.save(out);super.onSaveInstanceState(out);}
    @Override public void onBackPressed(){if(spatialDemo!=null&&spatialDemo.back())return;super.onBackPressed();}
    private int dp(int n){return RootsUi.dp(this,n);}
    private void toggleCapture(){
        if(runtime==null)return;
        if(runtime.enabled()){runtime.setEnabled(false);reset();return;}
        if(!new OverlayPreferences(this).enabled()){
            new AlertDialog.Builder(this).setTitle(getString(R.string.roots_ui_accessibility_consent_required))
                .setMessage(getString(R.string.roots_ui_first_enable_x_text_processing_in))
                .setNegativeButton(R.string.roots_ui_cancel,null).setPositiveButton(R.string.roots_ui_settings,(d,w)->startActivity(new Intent(this,OverlayTranslationSettingsActivity.class))).show();
            return;
        }
        new AlertDialog.Builder(this).setTitle(getString(R.string.roots_ui_retain_all_visible_x_text_locally))
            .setMessage(getString(R.string.roots_ui_roots_will_retain_accessible_text_displayed))
            .setNegativeButton(R.string.roots_ui_later,null).setPositiveButton(R.string.roots_ui_capture_on,(d,w)->{runtime.setEnabled(true);reset();}).show();
    }
    private void reset(){
        if(runtime==null||closed)return;
        generation++;loading=false;ended=false;rows.clear();ranked.clear();rankByKey.clear();
        term=search.getText().toString().trim();
        adapter.notifyDataSetChanged();
        showEmpty(true);
        more.setEnabled(true);
        empty.setText(getString(R.string.roots_ui_reading_local_knowledge));
        capture.setText(runtime.enabled()?getString(R.string.roots_ui_capture_pause):getString(R.string.roots_ui_capture_on));
        load();
    }
    private void showEmpty(boolean value){
        feed.setVisibility(value?View.GONE:View.VISIBLE);
        empty.setVisibility(value?View.VISIBLE:View.GONE);
    }
    private void showNext(){
        int end=Math.min(ranked.size(),rows.size()+PAGE);
        while(rows.size()<end)rows.add(ranked.get(rows.size()).record());
        ended=rows.size()>=ranked.size();adapter.notifyDataSetChanged();showEmpty(rows.isEmpty());
        more.setText(ended ? getString(R.string.roots_ui_all_matching_knowledge_shown) : getString(R.string.roots_ui_more));
        more.setEnabled(!ended);
    }
    private void load(){
        if(runtime==null||closed||loading||ended)return;
        if(!ranked.isEmpty()){showNext();return;}
        loading=true;more.setText(getString(R.string.roots_ui_ranking));long g=generation;String q=term;
        String language=new OverlayPreferences(this).targetLanguage();
        reader.execute(()->{
            try{
                long count=runtime.count();
                List<NativeTree.Master> records=runtime.allRecords(q,10000);
                var field=runtime.coordination();
                MeshPeer mesh=MeshPeer.get(this);
                List<KnowledgeRank.Ranked> result=KnowledgeRank.rank(records,runtime.agents(),language,System.currentTimeMillis(),mesh::replicas,mesh::demand,field,android.os.SystemClock.elapsedRealtime());
                runOnUiThread(()->{
                    if(closed||generation!=g)return;
                    ranked.addAll(result);
                    for(KnowledgeRank.Ranked rank:result)rankByKey.put(rank.record().key(),rank);
                    loading=false;showNext();
                    shownWave=field.revision();
                    status.setText(getString(R.string.roots_ui_1_s_knowledge_records_2_s, result.size(), count, getString(runtime.enabled()?R.string.roots_ui_capture_active:R.string.roots_ui_capture_inactive), (field.revision()<0?getString(R.string.roots_ui_coordination_waiting):getString(R.string.roots_ui_wave_summary, field.weights().size(), field.edges(), field.revision())), (runtime.coordination().revision()!=shownWave?" · "+getString(R.string.roots_ui_wave_refresh):"")));
                    empty.setText(count==0 ? getString(R.string.roots_ui_your_tree_is_empty_receive_knowledge) : getString(R.string.roots_ui_no_grouped_records_match_search_another));
                });
            }catch(Exception|LinkageError error){runOnUiThread(()->{
                if(closed||generation!=g)return;
                loading=false;more.setText(getString(R.string.roots_ui_retry));more.setEnabled(true);
                status.setText(getString(R.string.roots_ui_could_not_rank_the_local_tree));
                empty.setText(getString(R.string.roots_ui_local_knowledge_unavailable_check_tree_of));
            });}
        });
    }
}
