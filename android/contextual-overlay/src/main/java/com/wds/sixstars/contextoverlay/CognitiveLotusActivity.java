package com.wds.sixstars.contextoverlay;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.Context;
import android.content.Intent;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.text.InputFilter;
import android.text.InputType;
import android.view.View;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.Spinner;
import android.widget.TextView;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import org.json.JSONArray;
import org.json.JSONObject;

/** Create and follow a durable Lotus using the existing private Mesh. */
public final class CognitiveLotusActivity extends Activity {
    private final Handler main=new Handler(Looper.getMainLooper());
    private final ExecutorService io=Executors.newSingleThreadExecutor();
    private CognitiveLotusClient client;
    private TextView status,heading,transcript,addressLabel;
    private EditText composer;
    private ScrollView scroll;
    private boolean active,closed,busy,polling;
    private String address="",pendingId="",pendingText="",pendingAddress="";
    private String createId="",createPrimary="",createTitle="",createObjective="",createWorker="",createModel="",createKnowledge="";
    private ArrayList<String> createParticipants=new ArrayList<>(),joinNodes=new ArrayList<>();
    private String joinAddress="",joinId="";
    private record CreateOptions(JSONObject catalog,List<Host> hosts){}
    private record AddOptions(JSONObject view,JSONObject catalog,List<Host> hosts){}
    private int cursor;
    private final Runnable tick=this::poll;
    private record Host(String pin,String label){}
    private record Worker(String pin,String label){@Override public String toString(){return label;}}
    private record ModelChoice(String id,String label,String block){@Override public String toString(){return label;}}
    private record Entry(String address,String label){}
    private interface Work<T>{T run()throws Exception;}
    private interface Done<T>{void accept(T result)throws Exception;}
    @Override protected void onCreate(Bundle saved){
        super.onCreate(saved);client=new CognitiveLotusClient(this);
        LinearLayout shell=RootsUi.shell(this);
        if(android.os.Build.VERSION.SDK_INT>=30)shell.setOnApplyWindowInsetsListener((v,insets)->{
            android.graphics.Insets bars=insets.getInsets(android.view.WindowInsets.Type.systemBars()|android.view.WindowInsets.Type.displayCutout());
            android.graphics.Insets ime=insets.getInsets(android.view.WindowInsets.Type.ime());
            v.setPadding(bars.left,bars.top,bars.right,Math.max(bars.bottom,ime.bottom));return insets;
        });
        shell.addView(RootsUi.header(this,"Lotuses","Persistent objectives · live work · private Axons"));
        LinearLayout body=RootsUi.column(this);body.setPadding(dp(12),0,dp(12),dp(8));
        LinearLayout row=new LinearLayout(this);
        action(row,"New Lotus",this::createDialog);action(row,"Browse",this::browse);action(row,"Join / open",this::openDialog);
        body.addView(row);
        status=RootsUi.text(this,"Choose a bound primary device.",13,RootsUi.MUTED,false);body.addView(status);
        heading=RootsUi.text(this,"No Lotus selected",16,RootsUi.TEXT,true);heading.setTextIsSelectable(true);body.addView(heading);
        LinearLayout addressRow=new LinearLayout(this);addressRow.setGravity(android.view.Gravity.CENTER_VERTICAL);
        addressLabel=RootsUi.text(this,"Lotus address",12,RootsUi.MUTED,false);addressLabel.setTextIsSelectable(true);
        addressRow.addView(addressLabel,new LinearLayout.LayoutParams(0,-2,3));
        TextView share=RootsUi.action(this,"Share",this::shareAddress);addressRow.addView(share,new LinearLayout.LayoutParams(0,-2,1));body.addView(addressRow);
        LinearLayout buttons=new LinearLayout(this);
        action(buttons,"Copy address",this::copyAddress);action(buttons,"Add Axons",this::addAxons);action(buttons,"Manage joins",this::manageJoins);body.addView(buttons);
        scroll=new ScrollView(this);scroll.setFillViewport(true);
        transcript=RootsUi.text(this,"Create a Lotus or open a shared address.",15,RootsUi.TEXT,false);
        transcript.setTextIsSelectable(true);transcript.setPadding(0,dp(10),0,dp(12));scroll.addView(transcript);
        body.addView(scroll,new LinearLayout.LayoutParams(-1,0,1));
        composer=edit("Additional instruction…",6000,3);body.addView(composer);
        body.addView(RootsUi.action(this,"Send instruction",this::send));
        shell.addView(body,new LinearLayout.LayoutParams(-1,0,1));RootsUi.styleInputs(this,shell);setContentView(shell);
        if(saved!=null){
            pendingId=saved.getString("pendingId","");pendingText=saved.getString("pendingText","");pendingAddress=saved.getString("pendingAddress","");
            createId=saved.getString("createId","");createPrimary=saved.getString("createPrimary","");createTitle=saved.getString("createTitle","");
            createObjective=saved.getString("createObjective","");createWorker=saved.getString("createWorker","");
            createModel=saved.getString("createModel","");createKnowledge=saved.getString("createKnowledge","");
            ArrayList<String> cp=saved.getStringArrayList("createParticipants");if(cp!=null)createParticipants=cp;
            joinAddress=saved.getString("joinAddress","");joinId=saved.getString("joinId","");
            ArrayList<String> jn=saved.getStringArrayList("joinNodes");if(jn!=null)joinNodes=jn;
        }
        String restore=saved==null?getPreferences(MODE_PRIVATE).getString("lastAddress",""):saved.getString("address","");
        if(!restore.isEmpty())try{select(restore);}catch(IllegalArgumentException ignored){}
        if(saved!=null&&!saved.getString("joinAddress","").isEmpty()){joinAddress=saved.getString("joinAddress","");joinId=saved.getString("joinId","");joinNodes=saved.getStringArrayList("joinNodes");if(joinNodes==null)joinNodes=new ArrayList<>();}
    }
    @Override protected void onSaveInstanceState(Bundle state){
        super.onSaveInstanceState(state);state.putString("address",address);state.putString("pendingId",pendingId);
        state.putString("pendingText",pendingText);state.putString("pendingAddress",pendingAddress);
        state.putString("createId",createId);state.putString("createPrimary",createPrimary);state.putString("createTitle",createTitle);
        state.putString("createObjective",createObjective);state.putString("createWorker",createWorker);state.putStringArrayList("createParticipants",createParticipants);
        state.putString("createModel",createModel);state.putString("createKnowledge",createKnowledge);
        state.putString("joinAddress",joinAddress);state.putString("joinId",joinId);state.putStringArrayList("joinNodes",joinNodes);
    }
    @Override protected void onResume(){super.onResume();active=true;schedule(0);}
    @Override protected void onPause(){active=false;main.removeCallbacks(tick);super.onPause();}
    @Override protected void onDestroy(){closed=true;active=false;main.removeCallbacks(tick);io.shutdownNow();super.onDestroy();}
    private int dp(int n){return RootsUi.dp(this,n);}
    private void action(LinearLayout row,String label,Runnable run){
        TextView v=RootsUi.action(this,label,run);LinearLayout.LayoutParams lp=new LinearLayout.LayoutParams(0,-2,1);
        lp.rightMargin=dp(4);row.addView(v,lp);
    }
    private EditText edit(String hint,int max,int lines){
        EditText e=new EditText(this);e.setHint(hint);e.setFilters(new InputFilter[]{new InputFilter.LengthFilter(max)});
        e.setInputType(InputType.TYPE_CLASS_TEXT|(lines>1?InputType.TYPE_TEXT_FLAG_MULTI_LINE:0));e.setMinLines(lines);e.setMaxLines(Math.max(lines,5));return e;
    }
    private void schedule(long delay){main.removeCallbacks(tick);if(active&&!closed)main.postDelayed(tick,delay);}
    private <T> void request(String label,Work<T> work,Done<T> done){
        if(closed||busy){if(!closed)status.setText("A Lotus request is already in progress.");return;}
        busy=true;main.removeCallbacks(tick);status.setText(label);
        io.execute(()->{
            try{
                T result=work.run();
                main.post(()->{if(closed)return;busy=false;
                    try{done.accept(result);}catch(Exception error){foregroundFailure(error);}
                    finally{if(!busy)schedule(1000);}
                });
            }catch(Exception error){
                main.post(()->{if(closed)return;busy=false;foregroundFailure(error);schedule(5000);});
            }
        });
    }
    private void failure(Exception error){
        String message=error.getMessage();status.setText(message==null?"Lotus connection failed ("+error.getClass().getSimpleName()+")":message);
    }
    private String explain(Exception error){
        if(error instanceof MeshConnectionDiagnostics.Failure f){
            String next=f.check.nextStep();
            return f.getMessage()+(next==null||next.isBlank()?"":"\n\n"+next);
        }
        String message=error.getMessage();
        return message==null?"Lotus connection failed ("+error.getClass().getSimpleName()+")":message;
    }
    private void foregroundFailure(Exception error){
        String message=explain(error);status.setText(message);
        if(!closed&&!isFinishing()&&active)new AlertDialog.Builder(this)
            .setTitle("Lotus request could not complete").setMessage(message).setPositiveButton("OK",null).show();
    }
    private String executionNotice(JSONObject state){
        String code=state.optString("executionBlock","");
        if(code.isEmpty()||"null".equals(code))return "";
        return explain(MeshConnectionDiagnostics.protocolFailure(code));
    }
    private List<Host> hosts()throws Exception{
        List<Host> out=new ArrayList<>();
        for(CognitiveLotusClient.BoundAxon p:client.peers())out.add(new Host(p.pin(),p.label()));
        return out;
    }
    private void chooseHost(String title,Done<Host> selected){
        request("Finding your bound Axons…",this::hosts,hosts->{
            if(hosts.isEmpty())throw new IllegalArgumentException("No unblocked Axons are bound in Roots. Turn on nearby exchange or bind a device in Roots Mesh.");
            String[] labels=hosts.stream().map(Host::label).toArray(String[]::new);
            new AlertDialog.Builder(this).setTitle(title).setItems(labels,(d,i)->{
                try{selected.accept(hosts.get(i));}catch(Exception e){foregroundFailure(e);}
            }).setNegativeButton("Cancel",null).show();
            status.setText("Select the primary device.");
        });
    }
    private void createDialog(){
        chooseHost("Select Lotus leader",host->request("Checking leader intelligence and bound Axons…",()->new CreateOptions(client.catalog(host.pin(),0),hosts()),options->{
            JSONObject catalog=options.catalog();
            if(!catalog.optBoolean("canCreate"))throw new IllegalArgumentException(
                "This leader does not allow creation from the phone yet. Update and restart its Roots host and ensure its existing Axon binding is active.");
            LinearLayout panel=RootsUi.column(this);panel.setPadding(dp(18),dp(8),dp(18),dp(8));
            TextView info=RootsUi.text(this,"Primary: "+host.label(),13,RootsUi.MUTED,false);panel.addView(info);
            JSONArray modelRows=catalog.optJSONArray("models");
            List<ModelChoice> choices=new ArrayList<>();
            if(modelRows!=null)for(int i=0;i<modelRows.length();i++){
                JSONObject m=modelRows.getJSONObject(i);String id=m.getString("id");
                if(!List.of("six-stars-gemma","native-kv").contains(id))continue;
                choices.add(new ModelChoice(id,m.getString("label")+(m.optBoolean("configured")?"":" · not configured"),executionNotice(m)));
            }
            if(choices.isEmpty())throw new IllegalArgumentException("Update and restart the Roots host to advertise Lotus intelligence.");
            panel.addView(RootsUi.text(this,"Intelligence · from leader Axon",13,RootsUi.TEXT,true));
            Spinner model=new Spinner(this);
            android.widget.ArrayAdapter<ModelChoice> modelAdapter=new android.widget.ArrayAdapter<>(this,android.R.layout.simple_spinner_item,choices);
            modelAdapter.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item);model.setAdapter(modelAdapter);panel.addView(model);
            TextView availability=RootsUi.text(this,"",13,RootsUi.MUTED,false);panel.addView(availability);
            EditText title=edit("Title",160,1),objective=edit("Persistent objective",6000,4),knowledge=edit("Optional short knowledge topic",80,1);panel.addView(title);panel.addView(objective);panel.addView(knowledge);
            panel.addView(RootsUi.text(this,"Knowledge topic is looked up locally and on up to three selected private members.",12,RootsUi.MUTED,false));
            List<Worker> workers=new ArrayList<>();workers.add(new Worker("","Leader intelligence service"));
            java.util.Set<String> leaderPeers=new java.util.HashSet<>(),computePeers=new java.util.HashSet<>();
            JSONArray peers=catalog.getJSONArray("workers");
            for(int i=0;i<peers.length();i++){JSONObject p=peers.getJSONObject(i);String pin=p.getString("pin");
                if(MeshNetworkAccess.validHex(pin)){leaderPeers.add(pin);if(p.optBoolean("canWork",true))computePeers.add(pin);}}
            List<Host> eligible=new ArrayList<>();
            for(Host h:options.hosts())if(!h.pin().equals(host.pin())&&leaderPeers.contains(h.pin())){
                eligible.add(h);if(computePeers.contains(h.pin()))workers.add(new Worker(h.pin(),h.label()));
            }
            panel.addView(RootsUi.text(this,"Add bound Axons as participants",13,RootsUi.TEXT,true));
            ArrayList<android.widget.CheckBox> checks=new ArrayList<>();
            for(Host h:eligible){android.widget.CheckBox c=new android.widget.CheckBox(this);c.setText(h.label());c.setTag(h.pin());
                c.setChecked(host.pin().equals(createPrimary)&&createParticipants.contains(h.pin()));checks.add(c);panel.addView(c);}
            if(eligible.isEmpty())panel.addView(RootsUi.text(this,"No additional Axons are bound on this leader yet. Your phone is included automatically.",12,RootsUi.MUTED,false));
            for(Host h:options.hosts())if(!h.pin().equals(host.pin())&&!leaderPeers.contains(h.pin())){
                panel.addView(RootsUi.text(this,h.label()+" · not bound on the leader",12,RootsUi.MUTED,false));
            }
            panel.addView(RootsUi.text(this,"Intelligence worker (optional)",13,RootsUi.TEXT,true));
            Spinner worker=new Spinner(this);android.widget.ArrayAdapter<Worker> adapter=new android.widget.ArrayAdapter<>(this,android.R.layout.simple_spinner_item,workers);
            adapter.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item);worker.setAdapter(adapter);panel.addView(worker);
            if(host.pin().equals(createPrimary)&&!createId.isEmpty()){
                title.setText(createTitle);objective.setText(createObjective);knowledge.setText(createKnowledge);
                for(int i=0;i<choices.size();i++)if(choices.get(i).id().equals(createModel))model.setSelection(i);
                for(int i=0;i<workers.size();i++)if(workers.get(i).pin().equals(createWorker))worker.setSelection(i);
            }
            model.setOnItemSelectedListener(new android.widget.AdapterView.OnItemSelectedListener(){
                @Override public void onNothingSelected(android.widget.AdapterView<?> parent){}
                @Override public void onItemSelected(android.widget.AdapterView<?> parent,View view,int position,long id){
                    ModelChoice choice=choices.get(position);boolean nativeModel="native-kv".equals(choice.id());
                    worker.setEnabled(nativeModel);knowledge.setEnabled(!nativeModel);
                    if(!nativeModel)worker.setSelection(0);
                    availability.setText(choice.block().isEmpty()?"Provider checked by the leader at execution.":"You can create now. Execution will wait.\n"+choice.block());
                }
            });
            panel.addView(RootsUi.text(this,"Participants may read and submit instructions. Separate native workers require their own compute authorization.",12,RootsUi.MUTED,false));
            RootsUi.styleInputs(this,panel);
            ScrollView form=new ScrollView(this);form.addView(panel);
            AlertDialog dialog=new AlertDialog.Builder(this).setTitle("Create Lotus").setView(form)
                .setPositiveButton("Create",null).setNegativeButton("Cancel",null).create();
            dialog.setOnShowListener(d->dialog.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener(v->{
                String name=title.getText().toString().trim(),goal=objective.getText().toString().trim();
                String modelId=((ModelChoice)model.getSelectedItem()).id();
                String w="native-kv".equals(modelId)?((Worker)worker.getSelectedItem()).pin():"";
                String topic="six-stars-gemma".equals(modelId)?knowledge.getText().toString().trim():"";
                if(name.isEmpty()||goal.isEmpty()){objective.setError("Title and objective are required.");return;}
                if(busy)return;
                ArrayList<String> selected=new ArrayList<>();for(android.widget.CheckBox c:checks)if(c.isChecked())selected.add((String)c.getTag());
                java.util.Collections.sort(selected);
                if(createId.isEmpty()||!host.pin().equals(createPrimary)||!name.equals(createTitle)||!goal.equals(createObjective)||!w.equals(createWorker)||!modelId.equals(createModel)||!topic.equals(createKnowledge)||!selected.equals(createParticipants)){
                    createId=CognitiveLotusClient.id();createPrimary=host.pin();createTitle=name;createObjective=goal;createWorker=w;createModel=modelId;createKnowledge=topic;createParticipants=new ArrayList<>(selected);
                }
                String id=createId;
                request("Creating Lotus on primary…",()->client.create(host.pin(),id,name,goal,w.isEmpty()?null:w,selected,modelId,topic.isEmpty()?null:topic),result->{
                    createId="";dialog.dismiss();select(result.getJSONObject("info").getString("address"));
                    String notice=executionNotice(result);status.setText(notice.isEmpty()?"Lotus created.":"Lotus created. "+notice);
                });
            }));
            dialog.show();status.setText("Select intelligence and create on the bound leader.");
        }));
    }
    private List<Entry> catalog(String pin)throws Exception{
        List<Entry> entries=new ArrayList<>();int after=0;
        for(int page=0;page<12;page++){
            JSONObject r=client.catalog(pin,after);JSONArray items=r.getJSONArray("items");
            for(int i=0;i<items.length();i++){JSONObject item=items.getJSONObject(i);String a=item.getString("address");
                if(!pin.equals(CognitiveLotusClient.primary(a)))throw new IllegalArgumentException("Catalog address mismatch.");
                entries.add(new Entry(a,item.getString("title")+" · "+item.getString("status")));}
            if(r.isNull("next"))break;
            int next=r.getInt("next");if(next<=after||next>256)throw new IllegalArgumentException("Invalid catalog cursor.");after=next;
        }
        return entries;
    }
    private void browse(){
        chooseHost("Browse a primary",host->request("Loading Lotuses…",()->catalog(host.pin()),entries->{
            if(entries.isEmpty()){status.setText("No accessible Lotuses on this primary.");return;}
            String[] labels=entries.stream().map(Entry::label).toArray(String[]::new);
            new AlertDialog.Builder(this).setTitle("Lotuses").setItems(labels,(d,i)->select(entries.get(i).address())).setNegativeButton("Cancel",null).show();
            status.setText("Select a Lotus.");
        }));
    }
    private void openDialog(){
        EditText input=edit("root://id/…/lotus/…",160,2);RootsUi.styleInputs(this,input);
        AlertDialog dialog=new AlertDialog.Builder(this).setTitle("Join or open Lotus").setView(input)
            .setPositiveButton("Continue",null).setNegativeButton("Cancel",null).create();
        dialog.setOnShowListener(d->dialog.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener(v->{
            try{
                String a=input.getText().toString().trim();CognitiveLotusClient.primary(a);
                if(busy)return;
                dialog.dismiss();chooseJoinNodes(a);
            }catch(Exception e){input.setError(e.getMessage());}
        }));dialog.show();
    }
    private void chooseJoinNodes(String a){
        String primary=CognitiveLotusClient.primary(a);
        request("Finding your bound Axons…",this::hosts,hosts->{
            if(hosts.stream().noneMatch(h->h.pin().equals(primary)))
                throw new IllegalArgumentException("The Lotus leader is not in your bound Axons. The address alone is not a credential.");
            List<Host> candidates=new ArrayList<>();for(Host h:hosts)if(!h.pin().equals(primary))candidates.add(h);
            String[] labels=candidates.stream().map(Host::label).toArray(String[]::new);
            boolean[] checked=new boolean[labels.length];
            new AlertDialog.Builder(this).setTitle("Join as your phone; optionally request other bound Axons")
                .setMultiChoiceItems(labels,checked,(d,i,v)->checked[i]=v)
                .setPositiveButton("Request access",(d,w)->{
                    ArrayList<String> selected=new ArrayList<>();for(int i=0;i<checked.length;i++)if(checked[i])selected.add(candidates.get(i).pin());
                    java.util.Collections.sort(selected);
                    joinAddress=a;joinId=CognitiveLotusClient.id();joinNodes=selected;schedule(0);
                }).setNegativeButton("Cancel",null).show();
            status.setText("Select additional participants, or join with just this phone.");
        });
    }
    private void addAxons(){
        if(address.isEmpty()){status.setText("Create or open a Lotus first.");return;}
        String a=address,leader=CognitiveLotusClient.primary(a);
        request("Loading bound Axons for this Lotus…",()->new AddOptions(client.open(a,0),client.catalog(leader,0),hosts()),options->{
            JSONObject info=options.view().getJSONObject("summary").getJSONObject("info");
            java.util.Set<String> members=new java.util.HashSet<>(),bound=new java.util.HashSet<>();
            JSONArray existing=info.getJSONArray("members"),available=options.catalog().getJSONArray("workers");
            for(int i=0;i<existing.length();i++)members.add(existing.getString(i));
            for(int i=0;i<available.length();i++)bound.add(available.getJSONObject(i).getString("pin"));
            List<Host> candidates=new ArrayList<>();
            for(Host h:options.hosts())if(bound.contains(h.pin())&&!members.contains(h.pin()))candidates.add(h);
            if(candidates.isEmpty()){
                new AlertDialog.Builder(this).setTitle("Lotus Axons").setMessage("No additional Axons are currently bound on both your phone and the leader. Current members: "+members.size()+".")
                    .setPositiveButton("OK",null).show();return;
            }
            boolean manager=options.view().optJSONArray("joinRequests")!=null;
            String[] labels=candidates.stream().map(Host::label).toArray(String[]::new);
            boolean[] selected=new boolean[labels.length];
            new AlertDialog.Builder(this).setTitle("Add Axons to this Lotus")
                .setMultiChoiceItems(labels,selected,(d,i,v)->selected[i]=v)
                .setPositiveButton(manager?"Add selected":"Request addition",(d,w)->{
                    List<String> pins=new ArrayList<>();for(int i=0;i<selected.length;i++)if(selected[i])pins.add(candidates.get(i).pin());
                    if(pins.isEmpty())return;
                    new AlertDialog.Builder(this).setTitle("Share this Lotus with selected Axons?")
                        .setMessage("Approved participants can read the objective and journal and submit instructions. This does not grant their GPU or native compute.")
                        .setPositiveButton("Continue",(confirm,button)->request("Adding Axons…",()->{
                            JSONObject receipt=client.join(a,CognitiveLotusClient.id(),pins);
                            if(manager&&"Pending".equals(receipt.getString("status")))
                                receipt=client.decide(a,receipt.getString("requestId"),true);
                            return receipt;
                        },receipt->{status.setText("Membership "+receipt.getString("status")+".");schedule(0);}))
                        .setNegativeButton("Cancel",null).show();
                }).setNegativeButton("Cancel",null).show();
        });
    }
    private void manageJoins(){
        if(address.isEmpty())return;String a=address;
        request("Loading membership requests…",()->client.open(a,0),result->{
            JSONArray pending=result.optJSONArray("joinRequests");
            if(pending==null||pending.length()==0){status.setText("No pending requests you can manage.");return;}
            String[] labels=new String[pending.length()];
            for(int i=0;i<labels.length;i++){
                JSONObject j=pending.getJSONObject(i);StringBuilder label=new StringBuilder(j.getString("actor"));
                JSONArray nodes=j.getJSONArray("nodes");for(int n=0;n<nodes.length();n++)label.append("\n+ ").append(nodes.getString(n));
                labels[i]=label.toString();
            }
            new AlertDialog.Builder(this).setTitle("Pending Lotus joins").setItems(labels,(dialog,i)->{
                String id=pending.optJSONObject(i).optString("requestId");
                new AlertDialog.Builder(this).setTitle("Approve these participants?").setMessage(labels[i]+"\n\nThey will be able to read this Lotus and submit instructions.")
                    .setPositiveButton("Approve",(d,w)->decide(a,id,true))
                    .setNegativeButton("Decline",(d,w)->decide(a,id,false)).setNeutralButton("Cancel",null).show();
            }).setNegativeButton("Close",null).show();
        });
    }
    private void decide(String a,String id,boolean approve){
        request("Updating membership…",()->client.decide(a,id,approve),receipt->status.setText("Join "+receipt.getString("status")+"."));
    }
    private void select(String value){
        String primary=CognitiveLotusClient.primary(value);address=value;cursor=0;joinAddress="";joinId="";joinNodes.clear();
        addressLabel.setText(value);heading.setText("Connecting to "+primary.substring(0,12)+"…");
        transcript.setText("");composer.setText("");if(pendingAddress.equals(value))composer.setText(pendingText);
        getPreferences(MODE_PRIVATE).edit().putString("lastAddress",address).apply();schedule(0);
    }
    private void copyAddress(){
        if(address.isEmpty())return;
        ClipboardManager cm=(ClipboardManager)getSystemService(Context.CLIPBOARD_SERVICE);
        if(cm!=null)cm.setPrimaryClip(ClipData.newPlainText("Lotus address",address));status.setText("Address copied.");
    }
    private void shareAddress(){
        if(address.isEmpty())return;
        Intent send=new Intent(Intent.ACTION_SEND).setType("text/plain").putExtra(Intent.EXTRA_TEXT,address);
        startActivity(Intent.createChooser(send,"Share Lotus address"));
    }
    private void send(){
        if(address.isEmpty()||busy)return;String a=address,text=composer.getText().toString().trim();if(text.isEmpty())return;
        if(pendingId.isEmpty()||!a.equals(pendingAddress)||!text.equals(pendingText)){pendingId=CognitiveLotusClient.id();pendingAddress=a;pendingText=text;}
        String id=pendingId;
        request("Sending instruction…",()->{client.instruct(a,id,text);return true;},result->{
            pendingId="";pendingText="";pendingAddress="";
            if(address.equals(a)&&text.equals(composer.getText().toString().trim()))composer.setText("");
            status.setText("Instruction accepted by primary.");
        });
    }
    private void append(JSONObject response)throws Exception{
        JSONObject summary=response.getJSONObject("summary"),info=summary.getJSONObject("info");
        String title=info.getString("title")+" · "+summary.getString("status")+" · "+summary.getInt("pending")+" pending";
        title+="\nLeader: "+info.getString("primary").substring(0,12);
        if(!info.isNull("worker"))title+=" · Worker: "+info.getString("worker").substring(0,12);
        JSONArray members=info.optJSONArray("members");if(members!=null){title+=" · "+members.length()+" members";
            StringBuilder ids=new StringBuilder("\nAxons: ");for(int i=0;i<members.length();i++){if(i>0)ids.append(", ");String pin=members.getString(i);ids.append(pin.substring(0,Math.min(12,pin.length())));}title+=ids.toString();}
        JSONArray joins=response.optJSONArray("joinRequests");if(joins!=null&&joins.length()>0)title+=" · "+joins.length()+" join requests";
        heading.setText(title);addressLabel.setText(address);
        StringBuilder text=new StringBuilder();
        if(cursor==0)text.append("OBJECTIVE\n").append(info.getString("objective")).append("\n\n");
        JSONArray events=response.getJSONArray("events");int next=cursor;
        for(int i=0;i<events.length();i++){
            JSONObject e=events.getJSONObject(i);String actor=e.getString("actor");
            text.append(e.getString("kind")).append(" · ").append(actor.substring(0,Math.min(actor.length(),12)))
                .append("\n").append(e.getString("text")).append("\n");
            JSONObject m=e.optJSONObject("metrics"),t=e.optJSONObject("transfer"),p=e.optJSONObject("pageStats");
            if(m!=null){text.append("KV cached tokens: ").append(m.optInt("cachedTokens")).append(" · generated: ").append(m.optInt("generatedTokens")).append("\n");
                if(m.optLong("gpuPageUploads")>0)text.append("GPU pages uploaded: ").append(m.optLong("gpuPageUploads")).append(" · hits: ").append(m.optLong("gpuPageHits")).append("\n");}
            if(t!=null)text.append("KV payload: ").append(t.optLong("payloadBytes")).append(" B · reused: ").append(t.optLong("reusedBytes")).append(" B\n");
            if(p!=null)text.append("Page bytes requested: ").append(p.optLong("requestedBytes")).append(" · retained: ").append(p.optLong("retainedBytes")).append("\n");
            text.append("\n");next=e.getInt("sequence");
        }
        if(next>cursor||cursor==0){
            boolean follow=scroll.getChildAt(0).getBottom()-scroll.getHeight()-scroll.getScrollY()<dp(80);
            if(cursor==0)transcript.setText(text);else transcript.append(text);
            cursor=next;if(follow)scroll.post(()->scroll.fullScroll(View.FOCUS_DOWN));
        }
        schedule(cursor<summary.getInt("eventCount")?0:1500);
    }
    private void poll(){
        if(closed||!active||busy||polling)return;
        if(!joinAddress.isEmpty()){
            String a=joinAddress,id=joinId;List<String> nodes=new ArrayList<>(joinNodes);polling=true;
            io.execute(()->{
                try{JSONObject r=client.join(a,id,nodes);main.post(()->{
                    polling=false;if(closed||!a.equals(joinAddress))return;
                    String state=r.optString("status");joinId=r.optString("requestId",id);
                    if("Approved".equals(state)){select(a);status.setText("Joined Lotus.");}
                    else if("Declined".equals(state)){joinAddress="";joinId="";joinNodes.clear();status.setText("The leader declined this join.");schedule(1500);}
                    else{status.setText("Join pending leader approval.");schedule(3500);}
                });}catch(Exception e){main.post(()->{polling=false;if(!closed){failure(e);schedule(5000);}});}
            });return;
        }
        if(address.isEmpty())return;
        String a=address;int after=cursor;polling=true;
        io.execute(()->{
            try{JSONObject response=client.open(a,after);main.post(()->{
                polling=false;if(closed)return;
                if(busy||!address.equals(a)||cursor!=after){if(!busy)schedule(1000);return;}
                try{append(response);String notice=executionNotice(response.getJSONObject("summary"));
                    status.setText(notice.isEmpty()?"Connected to private leader":notice);}
                catch(Exception e){failure(e);schedule(5000);}
            });}
            catch(Exception error){main.post(()->{polling=false;if(!closed&&!busy){failure(error);schedule(5000);}});}
        });
    }
}
