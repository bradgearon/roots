package com.wds.sixstars.contextoverlay;

import android.app.Activity;
import android.app.AlertDialog;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.text.InputFilter;
import android.widget.ArrayAdapter;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.Spinner;
import android.widget.TextView;
import java.util.ArrayList;
import java.util.List;
import java.util.UUID;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import org.json.JSONArray;
import org.json.JSONObject;

/** Mobile controller. Grants and original-repository application stay on desktop. */
public final class DevelopmentLotusActivity extends Activity {
    private final Handler main=new Handler(Looper.getMainLooper());
    private final ExecutorService io=Executors.newSingleThreadExecutor();
    private DevelopmentLotusClient client;
    private Spinner peers,grants,runs;
    private EditText objective;
    private TextView status,details;
    private boolean closed,busy,active;
    private String selectedPeer="",selectedRun="",uncertainRun="",uncertainGrant="",uncertainPeer="",uncertainObjective="";
    private record Entry(String id,String label,boolean implement){@Override public String toString(){return label;}}
    private interface Work {JSONObject run()throws Exception;}
    private interface Done {void accept(JSONObject value)throws Exception;}
    private final Runnable tick=this::poll;
    @Override protected void onCreate(Bundle saved){
        super.onCreate(saved);client=new DevelopmentLotusClient(this);
        LinearLayout shell=RootsUi.shell(this);
        shell.addView(RootsUi.header(this,"Development Lotuses","Desktop workspace grants · private Axons"));
        ScrollView scroll=new ScrollView(this);LinearLayout body=RootsUi.column(this);
        body.setPadding(RootsUi.dp(this,12),0,RootsUi.dp(this,12),RootsUi.dp(this,12));
        body.addView(RootsUi.text(this,"Primary device",14,RootsUi.TEXT,true));
        peers=new Spinner(this);body.addView(peers);
        body.addView(RootsUi.action(this,"Load workspace grants and runs",this::refresh));
        body.addView(RootsUi.text(this,"Workspace grant",14,RootsUi.TEXT,true));
        grants=new Spinner(this);body.addView(grants);
        objective=new EditText(this);objective.setHint("Software development assignment");
        objective.setMinLines(3);objective.setMaxLines(6);objective.setFilters(new InputFilter[]{new InputFilter.LengthFilter(4000)});
        body.addView(objective);body.addView(RootsUi.action(this,"Start development",this::start));
        body.addView(RootsUi.text(this,"Retained runs",14,RootsUi.TEXT,true));runs=new Spinner(this);body.addView(runs);
        body.addView(RootsUi.action(this,"Open selected run",this::open));
        LinearLayout actions=new LinearLayout(this);
        actions.addView(RootsUi.action(this,"Resume",()->control("resume")),new LinearLayout.LayoutParams(0,-2,1));
        actions.addView(RootsUi.action(this,"Cancel",()->control("cancel")),new LinearLayout.LayoutParams(0,-2,1));
        body.addView(actions);
        status=RootsUi.text(this,"Create a grant for this phone in the desktop Development window first.",13,RootsUi.MUTED,false);
        body.addView(status);
        details=RootsUi.text(this,"No run selected.",15,RootsUi.TEXT,false);details.setTextIsSelectable(true);body.addView(details);
        body.addView(RootsUi.text(this,"Review and apply changes on the desktop. No source paths or original write permissions are sent to this phone.",13,RootsUi.MUTED,false));
        scroll.addView(body);shell.addView(scroll,new LinearLayout.LayoutParams(-1,0,1));
        RootsUi.styleInputs(this,shell);setContentView(shell);
        if(saved!=null){
            selectedPeer=saved.getString("peer","");selectedRun=saved.getString("run","");
            uncertainRun=saved.getString("uncertainRun","");uncertainGrant=saved.getString("uncertainGrant","");
            uncertainPeer=saved.getString("uncertainPeer","");uncertainObjective=saved.getString("uncertainObjective","");
            objective.setText(saved.getString("objective",""));
        }else{
            selectedPeer=getPreferences(MODE_PRIVATE).getString("peer","");
            selectedRun=getPreferences(MODE_PRIVATE).getString("run","");
            uncertainRun=getPreferences(MODE_PRIVATE).getString("uncertainRun","");
            uncertainGrant=getPreferences(MODE_PRIVATE).getString("uncertainGrant","");
            uncertainPeer=getPreferences(MODE_PRIVATE).getString("uncertainPeer","");
            uncertainObjective=getPreferences(MODE_PRIVATE).getString("uncertainObjective","");
            if(!uncertainRun.isEmpty())objective.setText(uncertainObjective);
        }
        loadPeers();
    }
    private void persist(){
        getPreferences(MODE_PRIVATE).edit().putString("peer",selectedPeer).putString("run",selectedRun)
            .putString("uncertainRun",uncertainRun).putString("uncertainGrant",uncertainGrant)
            .putString("uncertainPeer",uncertainPeer).putString("uncertainObjective",uncertainObjective).apply();
    }
    @Override protected void onSaveInstanceState(Bundle b){
        super.onSaveInstanceState(b);b.putString("peer",selectedPeer);b.putString("run",selectedRun);
        b.putString("uncertainRun",uncertainRun);b.putString("uncertainGrant",uncertainGrant);b.putString("uncertainPeer",uncertainPeer);
        b.putString("uncertainObjective",uncertainObjective);b.putString("objective",objective.getText().toString());
    }
    @Override protected void onResume(){super.onResume();active=true;schedule(500);}
    @Override protected void onPause(){active=false;main.removeCallbacks(tick);super.onPause();}
    @Override protected void onDestroy(){closed=true;active=false;main.removeCallbacks(tick);io.shutdownNow();super.onDestroy();}
    private void schedule(long ms){main.removeCallbacks(tick);if(active&&!closed)main.postDelayed(tick,ms);}
    private void setEntries(Spinner spinner,List<Entry> entries,String selected){
        ArrayAdapter<Entry> a=new ArrayAdapter<>(this,android.R.layout.simple_spinner_item,entries);
        a.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item);spinner.setAdapter(a);
        for(int i=0;i<entries.size();i++)if(entries.get(i).id().equals(selected)){spinner.setSelection(i);break;}
    }
    private Entry entry(Spinner s){return s.getSelectedItem() instanceof Entry e?e:null;}
    private void loadPeers(){
        List<Entry> list=new ArrayList<>();
        for(var p:client.peers())list.add(new Entry(p.pin(),p.label(),false));
        setEntries(peers,list,selectedPeer);
    }
    private void request(String label,Work work,Done done){
        if(closed||busy)return;busy=true;status.setText(label);main.removeCallbacks(tick);
        io.execute(()->{
            try{JSONObject result=work.run();main.post(()->{
                if(closed)return;busy=false;
                try{done.accept(result);}catch(Exception e){status.setText("Invalid response: "+e.getClass().getSimpleName());}
                schedule(2000);
            });}catch(Exception e){main.post(()->{
                if(closed)return;busy=false;status.setText("Request unavailable. Check the desktop grant, pairing and compute permissions; retry the same request.");schedule(5000);
            });}
        });
    }
    private void refresh(){
        Entry p=entry(peers);if(p==null){loadPeers();p=entry(peers);}
        if(p==null){status.setText("Bind a desktop Axon first.");return;}
        String pin=p.id();if(!pin.equals(selectedPeer)){selectedRun="";selectedPeer=pin;persist();}
        request("Loading desktop grants…",()->client.catalog(pin),r->{
            List<Entry> gs=new ArrayList<>(),js=new ArrayList<>();
            JSONArray g=r.getJSONArray("grants"),j=r.getJSONArray("runs");
            for(int i=0;i<g.length();i++){JSONObject x=g.getJSONObject(i);gs.add(new Entry(x.getString("id"),
                x.getString("label")+(x.getBoolean("implement")?" · implementation":" · design only"),x.getBoolean("implement")));}
            for(int i=0;i<j.length();i++){JSONObject x=j.getJSONObject(i);js.add(new Entry(x.getString("run"),
                x.getString("status")+" · "+x.getString("run").substring(0,8),false));}
            setEntries(grants,gs,uncertainGrant);setEntries(runs,js,selectedRun);
            status.setText(gs.isEmpty()?"No grant available. Create one on the desktop for your phone identity.":"Select a workspace or retained run.");
        });
    }
    private void start(){
        Entry g=entry(grants);if(g==null||selectedPeer.isEmpty()){status.setText("Load and select a workspace grant.");return;}
        String text=objective.getText().toString().trim();
        if(text.isEmpty()){status.setText("Enter an assignment.");return;}
        if(!uncertainRun.isEmpty()&&(!uncertainGrant.equals(g.id())||!uncertainPeer.equals(selectedPeer)||!uncertainObjective.equals(text))){
            status.setText("An earlier start is unresolved. Restore its grant, peer and objective before retrying.");return;
        }
        String pin=selectedPeer,grant=g.id();
        new AlertDialog.Builder(this).setTitle("Start development").setMessage("Execute on the selected desktop using its existing grant? Changes are staged; original apply requires desktop approval.")
            .setNegativeButton("Cancel",null).setPositiveButton("Start",(d,w)->{
                if(uncertainRun.isEmpty()){uncertainRun=UUID.randomUUID().toString();uncertainGrant=grant;uncertainPeer=pin;uncertainObjective=text;persist();}
                String run=uncertainRun;
                request("Starting…",()->client.start(pin,grant,run,text),r->{
                    uncertainRun="";uncertainGrant="";uncertainPeer="";uncertainObjective="";
                    selectedRun=run;selectedPeer=pin;persist();show(r);
                });
            }).show();
    }
    private void open(){
        Entry j=entry(runs);if(j==null)return;selectedRun=j.id();persist();poll();
    }
    private void control(String op){
        if(selectedRun.isEmpty()||selectedPeer.isEmpty())return;
        String run=selectedRun,pin=selectedPeer;
        new AlertDialog.Builder(this).setTitle(op.equals("cancel")?"Cancel run":"Resume run").setMessage("Use the original desktop workspace grant?")
            .setNegativeButton("Back",null).setPositiveButton("Confirm",(d,w)->request("Sending…",()->client.job(pin,op,run),this::show)).show();
    }
    private void poll(){
        if(!active||closed||busy||selectedRun.isEmpty()||selectedPeer.isEmpty())return;
        String run=selectedRun,pin=selectedPeer;
        request("Checking run…",()->client.job(pin,"status",run),r->{if(run.equals(selectedRun)&&pin.equals(selectedPeer))show(r);});
    }
    private void show(JSONObject r)throws Exception{
        String state=r.getString("status");status.setText("Development · "+state);
        StringBuilder b=new StringBuilder("Run ").append(r.getString("run")).append("\n\n");
        JSONArray all=r.getJSONArray("operations"),done=r.getJSONArray("completed");
        List<String> completed=new ArrayList<>();for(int i=0;i<done.length();i++)completed.add(done.getString(i));
        for(int i=0;i<all.length();i++){String s=all.getString(i);b.append(completed.contains(s)?"✓ ":"○ ").append(s.replace('_',' ')).append('\n');}
        b.append("\nStage: ").append(r.optString("stage","")).append("\nChanged files: ").append(r.getInt("changes"))
            .append("\n").append(r.optString("detail",""));
        details.setText(b.toString());
    }
}
