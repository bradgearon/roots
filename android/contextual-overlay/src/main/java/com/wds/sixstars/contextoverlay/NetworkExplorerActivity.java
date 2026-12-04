package com.wds.sixstars.contextoverlay;

import android.app.*;
import android.os.Bundle;
import android.content.Intent;
import android.widget.*;
import android.text.InputFilter;
import java.util.*;
import java.util.concurrent.*;

/** Public directory browse/search. Nearby bound Axons and internet-discovered
 * directory cards are shown separately until their identities and exchange
 * protocol are unified. No search hit is represented as a binding. */
public final class NetworkExplorerActivity extends Activity {
    private final ExecutorService work=Executors.newSingleThreadExecutor();
    private EditText query;
    private TextView status,policy,searchButton;
    private LinearLayout nearby,remote,publicSamples;
    private boolean busy,closed,initialBrowse,visible,presenceLoading;
    private final android.os.Handler presenceUi=new android.os.Handler(android.os.Looper.getMainLooper());
    private String presenceFingerprint="";
    private final Runnable presenceRefresh=new Runnable(){public void run(){
        if(!visible||closed)return;
        AxonDeviceService.refreshPresence(NetworkExplorerActivity.this);
        if(!presenceLoading&&!busy&&!work.isShutdown()){
            presenceLoading=true;
            work.execute(()->{
                try{
                    var snapshot=EncounterBindings.get(NetworkExplorerActivity.this).snapshot();
                    String state=snapshot.peers().stream().map(p->p.binding().peer()+":"+AxonPresence.label(p.binding().peer(),p.blocked())+":"+p.received()+":"+p.label()).collect(java.util.stream.Collectors.joining("|"));
                    var footprints=BinaryFootprintStore.get(NetworkExplorerActivity.this).snapshot();
                    runOnUiThread(()->{presenceLoading=false;if(visible&&!closed&&!state.equals(presenceFingerprint)){presenceFingerprint=state;renderNearby(snapshot,footprints);}});
                }catch(Exception e){runOnUiThread(()->presenceLoading=false);}
            });
        }
        presenceUi.postDelayed(this,2000);
    }};
    @Override protected void onCreate(Bundle saved){
        super.onCreate(saved);
        LinearLayout shell=RootsUi.shell(this);shell.addView(RootsUi.header(this,getString(R.string.roots_ui_network),getString(R.string.roots_ui_network_sub)));
        ScrollView scroll=new ScrollView(this);LinearLayout content=RootsUi.column(this);
        content.setPadding(RootsUi.dp(this,16),0,RootsUi.dp(this,16),0);scroll.addView(content);shell.addView(scroll,new LinearLayout.LayoutParams(-1,0,1));
        LinearLayout controls=RootsUi.card(this,content);
        policy=RootsUi.text(this,"",14,RootsUi.ACCENT,true);controls.addView(policy);
        controls.addView(RootsUi.text(this,getString(R.string.roots_ui_browse_signed_public_node_cards_or),13,RootsUi.MUTED,false));
        query=new EditText(this);query.setSingleLine(true);query.setHint(getString(R.string.roots_ui_music_neuroscience_engineering));query.setFilters(new InputFilter[]{new InputFilter.LengthFilter(48)});controls.addView(query);
        searchButton=RootsUi.action(this,getString(R.string.roots_ui_search_browse_network),this::search);controls.addView(searchButton);
        controls.addView(RootsUi.action(this,getString(R.string.roots_ui_external_bootstrap_settings),this::configure));
        CheckBox relay=new CheckBox(this);relay.setText("Allow public directory relay (signed public Axon samples expire after 15 minutes)");
        var footprintStore=BinaryFootprintStore.get(this);relay.setChecked(footprintStore.relayEnabled());
        relay.setOnCheckedChangeListener((button,checked)->footprintStore.setRelayEnabled(checked));controls.addView(relay);
        controls.addView(RootsUi.action(this,getString(R.string.roots_ui_manage_nearby_connections),()->startActivity(new Intent(this,EncounterActivity.class))));
        status=RootsUi.text(this,getString(R.string.roots_ui_no_search_yet),13,RootsUi.MUTED,false);controls.addView(status);
        LinearLayout local=RootsUi.card(this,content);local.addView(RootsUi.text(this,getString(R.string.roots_ui_nearby_bound_axons),18,RootsUi.TEXT,true));
        nearby=RootsUi.column(this);local.addView(nearby);
        LinearLayout samples=RootsUi.card(this,content);samples.addView(RootsUi.text(this,"Replicated public Axon samples (not connections)",18,RootsUi.TEXT,true));
        publicSamples=RootsUi.column(this);samples.addView(publicSamples);
        LinearLayout internet=RootsUi.card(this,content);internet.addView(RootsUi.text(this,getString(R.string.roots_ui_internet_directory),18,RootsUi.TEXT,true));
        internet.addView(RootsUi.text(this,getString(R.string.roots_ui_a_valid_signature_proves_a_card),13,RootsUi.MUTED,false));
        remote=RootsUi.column(this);internet.addView(remote);
        shell.addView(RootsUi.action(this,getString(R.string.roots_ui_roots_mesh),this::finish));
        RootsUi.styleInputs(this,shell);setContentView(shell);
        if(!ExternalDirectory.seeds(this).isEmpty())initialBrowse=true;
        else status.setText(getString(R.string.roots_ui_configure_an_external_bootstrap_node_to));
    }
    @Override protected void onResume(){
        super.onResume();
        policy.setText(EncounterSettings.enabled(this) ? getString(R.string.roots_ui_nearby_automatic_binding_enabled) : getString(R.string.roots_ui_nearby_automatic_binding_off));
        visible=true;presenceFingerprint="initial";presenceUi.removeCallbacks(presenceRefresh);presenceUi.post(presenceRefresh);
        if(initialBrowse){initialBrowse=false;search();}
    }
    @Override protected void onPause(){visible=false;presenceUi.removeCallbacks(presenceRefresh);super.onPause();}
    private void configure(){
        EditText field=new EditText(this);field.setText(ExternalDirectory.seeds(this));field.setHint("/ip4/…/tcp/8240/p2p/…");field.setMinLines(3);
        field.setFilters(new InputFilter[]{new InputFilter.LengthFilter(4096)});
        AlertDialog dialog=new AlertDialog.Builder(this).setTitle(getString(R.string.roots_ui_external_bootstrap_nodes)).setMessage(getString(R.string.roots_ui_enter_one_public_external_mesh_multiaddress)).setView(field)
            .setNegativeButton(R.string.roots_ui_cancel,null).setPositiveButton(R.string.roots_ui_save,null).create();
        dialog.setOnShowListener(v->dialog.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener(button->{
            try{ExternalDirectory.saveSeeds(this,field.getText().toString());dialog.dismiss();status.setText(getString(R.string.roots_ui_external_bootstrap_settings_saved));}
            catch(IllegalArgumentException failure){field.setError(failure.getMessage());}
        }));dialog.show();
    }
    private void renderNearby(EncounterBindings.Snapshot snapshot,List<BinaryPublicFootprint.Card> footprints){
        nearby.removeAllViews();publicSamples.removeAllViews();
        Set<String> bound=new HashSet<>();for(var peer:snapshot.peers())bound.add(peer.binding().peer());
        for(var card:footprints)if(!bound.contains(card.owner())){
            LinearLayout row=RootsUi.card(this,publicSamples);TextView ref=RootsUi.text(this,card.owner(),12,RootsUi.MUTED,false);ref.setTextIsSelectable(true);row.addView(ref);
            row.addView(RootsUi.text(this,"Owner-signed directory sample · "+card.links().size()+" public references",13,RootsUi.MUTED,false));
        }
        if(snapshot.peers().isEmpty())nearby.addView(RootsUi.text(this,getString(R.string.roots_ui_no_saved_nearby_bindings_yet),13,RootsUi.MUTED,false));
        for(var peer:snapshot.peers()){
            String id=peer.binding().peer();
            LinearLayout row=RootsUi.card(this,nearby);
            row.addView(RootsUi.text(this,peer.label().isEmpty() ? getString(R.string.roots_ui_axon_1_s, id.substring(0,12)) : peer.label(),15,RootsUi.TEXT,true));
            row.addView(RootsUi.text(this,getString(R.string.roots_ui_1_s_2_s_received, AxonPresence.label(id,peer.blocked()), peer.received()),13,RootsUi.MUTED,false));
            if(!peer.blocked())for(var card:footprints)if(card.owner().equals(id)){
                row.addView(RootsUi.text(this,"Signed public Axon sample (not online status)",13,RootsUi.MUTED,false));
                for(String link:card.links())if(!EncounterBindings.get(this).blocked(link)){
                    TextView ref=RootsUi.text(this,link,12,RootsUi.MUTED,false);ref.setTextIsSelectable(true);row.addView(ref);
                }
            }
        }
    }
    private void search(){
        if(busy||closed)return;String term=query.getText().toString();
        busy=true;searchButton.setEnabled(false);status.setText(getString(R.string.roots_ui_searching_external_routing_nodes));
        work.execute(()->{
            try{
                ExternalDirectory.Result result=ExternalDirectory.search(this,term);
                runOnUiThread(()->{if(!closed){render(result);finishSearch();}});
            }catch(Exception|LinkageError failure){
                runOnUiThread(()->{if(!closed){status.setText(failure.getMessage()==null ? getString(R.string.roots_ui_external_directory_unavailable) : failure.getMessage());finishSearch();}});
            }
        });
    }
    private void finishSearch(){busy=false;searchButton.setEnabled(true);}
    private void render(ExternalDirectory.Result result){
        remote.removeAllViews();
        status.setText(getString(R.string.roots_ui_1_s_verified_directory_cards_2, result.cards().size(), (" · "+(result.partial()?getString(R.string.roots_ui_directory_partial):getString(R.string.roots_ui_directory_complete)))));
        if(result.cards().isEmpty())remote.addView(RootsUi.text(this,getString(R.string.roots_ui_no_matching_verified_cards_returned_this),13,RootsUi.MUTED,false));
        for(var card:result.cards()){
            LinearLayout row=RootsUi.card(this,remote);
            row.addView(RootsUi.text(this,card.name(),16,RootsUi.TEXT,true));
            TextView id=RootsUi.text(this,card.peer(),12,RootsUi.MUTED,false);id.setTextIsSelectable(true);row.addView(id);
            row.addView(RootsUi.text(this,getString(R.string.roots_ui_topics_1_s, String.join(" · ",card.topics())),13,RootsUi.TEXT,false));
            row.addView(RootsUi.text(this,getString(R.string.roots_ui_signature_verified_discovered_directory_only),13,RootsUi.ACCENT,true));
        }
    }
    @Override protected void onDestroy(){closed=true;presenceUi.removeCallbacks(presenceRefresh);work.shutdownNow();super.onDestroy();}
}
