package com.wds.sixstars.contextoverlay;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.Context;
import android.content.Intent;
import android.net.Uri;
import android.content.SharedPreferences;
import android.os.Bundle;
import android.text.InputType;
import android.view.View;
import android.widget.CheckBox;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;
import android.widget.Toast;
import com.wds.sixstars.contextoverlay.expression.ExpressionRecipes;
import com.wds.sixstars.contextoverlay.expression.NativeExpression;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import org.json.JSONArray;
import org.json.JSONObject;

/** Local-first reusable writing laboratory, reachable from the Roots stream.
 * Recipes and feedback are private app data; inputs/results are not retained. */
public final class ExpressionActivity extends Activity {
    private final ExecutorService worker=Executors.newSingleThreadExecutor();
    private ExpressionClient client;
    private SharedPreferences preferences;
    private EditText agent,action,patient,writing,recipe,version;
    private CheckBox past,pluralAgent,pluralPatient;
    private LinearLayout framePanel,results;
    private TextView modeButton,targetButton,runButton,status;
    private boolean assessOnly,creativeMode,busy;
    private int creativeVariation;
    private static final int IMPORT_PACK=701;
    private String localVersion=NativeExpression.DEMO_VERSION;
    private String target;
    private String targetLabel="This device";
    private String resultRecipe;
    private boolean resultMode;
    private final List<JSONObject> candidates=new ArrayList<>();

    @Override protected void onCreate(Bundle state){
        super.onCreate(state);
        client=new ExpressionClient(this);
        preferences=getSharedPreferences("roots-expression-recipes",MODE_PRIVATE);
        LinearLayout shell=RootsUi.shell(this);
        shell.addView(RootsUi.header(this,"Expression","Compose and assess writing · deterministic local cognition"));
        ScrollView scroll=new ScrollView(this);
        LinearLayout body=RootsUi.column(this);body.setPadding(dp(12),0,dp(12),dp(12));scroll.addView(body);
        shell.addView(scroll,new LinearLayout.LayoutParams(-1,0,1));
        LinearLayout setup=RootsUi.card(this,body);
        modeButton=RootsUi.action(this,"Mode: Compose",()->chooseMode());setup.addView(modeButton);
        targetButton=RootsUi.action(this,"Execute: This device",this::chooseTarget);setup.addView(targetButton);
        setup.addView(RootsUi.text(this,"Remote execution shares the selected input and recipe with that Axon only.",12,RootsUi.MUTED,false));
        version=input(setup,"Resource version",NativeExpression.DEMO_VERSION,false,1);
        version.setEnabled(false);
        setup.addView(RootsUi.action(this,"Import local linguistic resources",this::choosePack));
        setup.addView(RootsUi.action(this,"Reset local resources",this::resetPack));
        framePanel=RootsUi.column(this);setup.addView(framePanel);
        agent=input(framePanel,"Subject (noun)","cloud",false,1);
        action=input(framePanel,"Action (verb)","hide",false,1);
        patient=input(framePanel,"Object (noun)","sun",false,1);
        past=check(framePanel,"Past tense");
        pluralAgent=check(framePanel,"Plural agent");
        pluralPatient=check(framePanel,"Plural patient");
        framePanel.addView(RootsUi.text(this,"Use ordinary base-form English words, e.g. ocean / carry / light. Select tense and number below. The resource's default word sense is used.",12,RootsUi.MUTED,false));
        writing=input(setup,"Writing to assess","",true,4);writing.setVisibility(View.GONE);
        LinearLayout composition=RootsUi.card(this,body);
        composition.addView(RootsUi.text(this,"Composition recipe",16,RootsUi.TEXT,true));
        recipe=input(composition,"RXR1 recipe (tab-separated)",ExpressionRecipes.WORDNET,true,8);
        recipe.setTypeface(android.graphics.Typeface.MONOSPACE);
        composition.addView(RootsUi.action(this,"Choose preset",this::choosePreset));
        composition.addView(RootsUi.action(this,"Save reusable recipe",this::saveRecipe));
        composition.addView(RootsUi.action(this,"Load saved recipe",this::loadRecipe));
        runButton=RootsUi.action(this,"Run composition",this::run);body.addView(runButton);
        body.addView(RootsUi.action(this,"Generate word list & run",this::experimentWords));
        body.addView(RootsUi.action(this,"Explore variations",()->{
            if(busy)return;
            if(creativeMode){
                if(!recipe.getText().toString().equals(ExpressionRecipes.tweetOriginals(creativeVariation))){
                    tell("Choose the original-works preset, or edit the variation arguments in your custom recipe.");return;
                }
                creativeVariation=(creativeVariation+1)%1000000;
                recipe.setText(ExpressionRecipes.tweetOriginals(creativeVariation));run();return;
            }
            if(assessOnly){tell("Variations are for composition mode.");return;}
            try{recipe.setText(ExpressionRecipes.nextVariation(recipe.getText().toString()));run();}
            catch(Exception e){tell(e.getMessage());}
        }));
        status=RootsUi.text(this,NativeExpression.available()?"Local expression runtime ready.":"Local expression runtime not installed; choose an Axon.",13,RootsUi.MUTED,false);
        body.addView(status);
        results=RootsUi.column(this);body.addView(results);
        RootsUi.styleInputs(this,shell);setContentView(shell);
        refreshPack();
    }
    private int dp(int n){return Math.round(n*getResources().getDisplayMetrics().density);}
    private EditText input(LinearLayout box,String hint,String initial,boolean multiline,int lines){
        EditText e=new EditText(this);e.setHint(hint);e.setText(initial);
        e.setInputType(InputType.TYPE_CLASS_TEXT|(multiline?InputType.TYPE_TEXT_FLAG_MULTI_LINE|InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS:InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS));
        e.setSingleLine(!multiline);e.setMinLines(lines);
        if(multiline){e.setGravity(android.view.Gravity.TOP);e.setMaxLines(16);}
        box.addView(e,new LinearLayout.LayoutParams(-1,-2));return e;
    }
    private CheckBox check(LinearLayout box,String label){CheckBox b=new CheckBox(this);b.setText(label);box.addView(b);return b;}
    private boolean active(){return !isFinishing()&&!isDestroyed();}
    private void tell(String text){if(active())Toast.makeText(this,text,Toast.LENGTH_SHORT).show();}
    private void chooseMode(){
        if(busy)return;
        new AlertDialog.Builder(this).setTitle("Expression mode").setItems(new String[]{"Compose from concepts","Assess existing writing","Grow five original works from text"},(d,i)->{
            assessOnly=i==1;creativeMode=i==2;creativeVariation=0;
            boolean textMode=assessOnly||creativeMode;
            modeButton.setText(creativeMode?"Mode: Original works":assessOnly?"Mode: Assess writing":"Mode: Compose");
            framePanel.setVisibility(textMode?View.GONE:View.VISIBLE);writing.setVisibility(textMode?View.VISIBLE:View.GONE);
            writing.setHint(creativeMode?"Source writing for subject and verb roots":"Writing to assess");
            recipe.setText(creativeMode?ExpressionRecipes.tweetOriginals(0):assessOnly?ExpressionRecipes.ASSESS:ExpressionRecipes.WORDNET);
            runButton.setText(creativeMode?"Grow original works":assessOnly?"Assess writing":"Run composition");
            results.removeAllViews();candidates.clear();resultRecipe=null;
        }).show();
    }
    private void experimentWords(){
        if(busy)return;
        // A custom original-works recipe remains selected; no precomposed
        // sentence or chosen pair is introduced into the experiment.
        if(!creativeMode){
            assessOnly=false;creativeMode=true;creativeVariation=0;
            modeButton.setText("Mode: Original works");
            framePanel.setVisibility(View.GONE);writing.setVisibility(View.VISIBLE);
            writing.setHint("Source writing for subject and verb roots");
            recipe.setText(ExpressionRecipes.tweetOriginals(0));
            runButton.setText("Grow original works");
        }
        String resource=version.getText().toString().trim();
        busy=true;status.setText("Sampling nouns and verbs from the installed dictionary…");
        worker.execute(()->{
            try{
                String words=ExpressionResourceStore.experimentWords(getApplicationContext(),resource);
                runOnUiThread(()->{
                    if(!active())return;busy=false;
                    if(!resource.equals(version.getText().toString().trim())){
                        status.setText("Resource version changed. Generate another word list.");return;
                    }
                    writing.setText(words);run();
                });
            }catch(Exception e){runOnUiThread(()->{
                if(!active())return;busy=false;
                status.setText(e.getMessage()==null?"Could not sample the installed dictionary.":e.getMessage());
            });}
        });
    }
    private void choosePreset(){
        if(busy)return;
        if(creativeMode){creativeVariation=0;recipe.setText(ExpressionRecipes.tweetOriginals(0));return;}
        if(assessOnly){recipe.setText(ExpressionRecipes.ASSESS);return;}
        new AlertDialog.Builder(this).setTitle("Composition").setItems(new String[]{"WordNet lexical exploration","Literal synonym realization","Original poetic beam recipe"},(d,i)->
            recipe.setText(i==0?ExpressionRecipes.WORDNET:i==1?ExpressionRecipes.LITERAL:ExpressionRecipes.POETRY)).show();
    }
    private String storageKey(){return creativeMode?"original-works":assessOnly?"assessment":"composition";}
    private void saveRecipe(){
        if(busy)return;
        String value=recipe.getText().toString();
        if(!value.startsWith("RXR1\n")||value.getBytes(java.nio.charset.StandardCharsets.UTF_8).length>32768){tell("Invalid recipe.");return;}
        preferences.edit().putString(storageKey(),value).apply();tell("Saved locally.");
    }
    private void loadRecipe(){
        if(busy)return;
        String saved=preferences.getString(storageKey(),null);
        if(saved==null){tell("No saved recipe for this mode.");return;}recipe.setText(saved);
    }
    private void refreshPack(){
        busy=true;
        worker.execute(()->{
            try{
                String value=ExpressionResourceStore.version(getApplicationContext());
                runOnUiThread(()->{if(active()){localVersion=value;version.setText(value);busy=false;status.setText("Local resource: "+value);}});
            }catch(Exception e){runOnUiThread(()->{if(active()){busy=false;status.setText("Local resource could not be loaded. Import or reset it.");}});}
        });
    }
    private void choosePack(){
        if(busy)return;
        new AlertDialog.Builder(this).setTitle("Import local linguistic resources")
            .setMessage("Select an RXL1 lexicon TSV (up to 32 MiB) and optionally a CMUdict pronunciation file (up to 8 MiB). Both files must share the version in the lexicon header. Files stay on this device.")
            .setPositiveButton("Choose files",(d,w)->{
                try{Intent i=new Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE)
                    .setType("*/*").putExtra(Intent.EXTRA_ALLOW_MULTIPLE,true);
                    startActivityForResult(i,IMPORT_PACK);
                }catch(Exception e){tell("No file picker available.");}
            }).setNegativeButton("Cancel",null).show();
    }
    @Override protected void onActivityResult(int request,int result,Intent data){
        super.onActivityResult(request,result,data);
        if(request!=IMPORT_PACK||result!=RESULT_OK||data==null||busy)return;
        List<Uri> uris=new ArrayList<>();
        if(data.getClipData()!=null){
            var clip=data.getClipData();
            if(clip.getItemCount()>2){tell("Select at most two resource files.");return;}
            for(int i=0;i<clip.getItemCount();i++)if(clip.getItemAt(i).getUri()!=null)uris.add(clip.getItemAt(i).getUri());
        }else if(data.getData()!=null)uris.add(data.getData());
        if(uris.isEmpty()){tell("No resource selected.");return;}
        busy=true;status.setText("Validating and importing local resources…");
        worker.execute(()->{
            try{
                String value=ExpressionResourceStore.install(getApplicationContext(),uris);
                runOnUiThread(()->{if(active()){busy=false;localVersion=value;selectLocal();status.setText("Imported "+value);}});
            }catch(Exception e){runOnUiThread(()->{if(active()){busy=false;status.setText(e.getMessage()==null?"Resource import failed.":e.getMessage());}});}
        });
    }
    private void selectLocal(){
        target=null;targetLabel="This device";targetButton.setText("Execute: This device");version.setText(localVersion);version.setEnabled(false);
    }
    private void resetPack(){
        if(busy)return;
        new AlertDialog.Builder(this).setTitle("Reset local resources").setMessage("Remove the imported resource pack and restore the bundled English dictionary?")
            .setPositiveButton("Reset",(d,w)->{
                busy=true;worker.execute(()->{
                    try{ExpressionResourceStore.reset(getApplicationContext());String value=ExpressionResourceStore.version(getApplicationContext());runOnUiThread(()->{
                        if(active()){busy=false;localVersion=value;selectLocal();status.setText("Bundled resource restored: "+value);}
                    });}
                    catch(Exception e){runOnUiThread(()->{if(active()){busy=false;status.setText("Could not reset local resources.");}});}
                });
            }).setNegativeButton("Cancel",null).show();
    }
    private void chooseTarget(){
        if(busy)return;
        busy=true;status.setText("Looking up bound Axons…");
        worker.execute(()->{
            List<AxonDeviceService.Peer> peers;
            try{peers=client.peers();}
            catch(Exception e){runOnUiThread(()->{if(active()){busy=false;status.setText("Bound Axons could not be listed.");}});return;}
            runOnUiThread(()->{
                if(!active())return;busy=false;status.setText("Choose a worker.");
                String[] labels=new String[peers.size()+1];labels[0]="This device (no network)";
                for(int i=0;i<peers.size();i++)labels[i+1]=peers.get(i).label();
                new AlertDialog.Builder(this).setTitle("Expression worker").setItems(labels,(d,i)->{
                    if(i==0)selectLocal();
                    else{target=peers.get(i-1).pin();targetLabel=labels[i];targetButton.setText("Execute: "+targetLabel);version.setEnabled(true);version.setText(NativeExpression.ENGLISH_VERSION);}
                    status.setText(i==0?"Local execution selected.":"Explicit remote execution selected. Enter the desktop resource version.");
                }).setNegativeButton("Cancel",null).show();
            });
        });
    }
    private void run(){
        if(busy)return;
        try{
            final String plan=recipe.getText().toString(),resource=version.getText().toString().trim(),selected=target;
            final boolean mode=assessOnly||creativeMode;
            final String input=mode?ExpressionRecipes.text(writing.getText().toString()):
                ExpressionRecipes.frame(agent.getText().toString().trim(),action.getText().toString().trim(),
                    patient.getText().toString().trim(),past.isChecked(),pluralAgent.isChecked(),pluralPatient.isChecked());
            NativeExpression.validate(plan,input,resource);
            busy=true;results.removeAllViews();candidates.clear();resultRecipe=null;status.setText("Executing on "+targetLabel+"…");
            worker.execute(()->{
                try{
                    JSONObject response=client.compose(plan,input,resource,selected);
                    runOnUiThread(()->{
                        if(!active())return;busy=false;
                        try{render(response,plan,mode);}catch(Exception e){status.setText("Invalid expression result.");}
                    });
                }catch(Exception e){runOnUiThread(()->{
                    if(!active())return;busy=false;status.setText(e.getMessage()==null?"Expression execution failed.":e.getMessage());
                });}
            });
        }catch(Exception e){tell(e.getMessage());}
    }
    private void render(JSONObject response,String plan,boolean mode)throws Exception{
        JSONArray rows=response.getJSONArray("candidates");resultRecipe=plan;resultMode=mode;
        status.setText(rows.length()+" candidate(s) · "+response.optInt("workUsed")+" work units"+
            (response.optBoolean("truncated")?" · candidate budget truncated":""));
        for(int i=0;i<rows.length();i++)candidates.add(rows.getJSONObject(i));
        for(int i=0;i<candidates.size();i++){
            final int index=i;JSONObject c=candidates.get(i);LinearLayout card=RootsUi.card(this,results);
            String text=c.getString("text");card.addView(RootsUi.text(this,text,19,RootsUi.TEXT,false));
            JSONObject metrics=c.getJSONObject("metrics");StringBuilder detail=new StringBuilder();
            if(!c.isNull("score"))detail.append("Score ").append(c.getInt("score")).append("/1000\n");
            JSONObject slots=c.getJSONObject("slots");
            if(slots.has("expression.style")){
                detail.append(XTweetOriginals.label(slots.optString("expression.style"))).append("\n");
                detail.append("Roots: ").append(slots.optString("root.subject")).append(" · ").append(slots.optString("root.verb")).append("\n");
            }else if("true".equals(slots.optString("figurative")))detail.append("Figurative expression\n");
            metrics.keys().forEachRemaining(k->detail.append(k).append(": ").append(metrics.optInt(k)).append("/1000\n"));
            card.addView(RootsUi.text(this,detail.toString().trim(),13,RootsUi.MUTED,false));
            card.addView(RootsUi.action(this,"Copy",()->{
                ClipboardManager clipboard=(ClipboardManager)getSystemService(Context.CLIPBOARD_SERVICE);
                clipboard.setPrimaryClip(ClipData.newPlainText("Expression",text));tell("Copied.");
            }));
            card.addView(RootsUi.action(this,"Transformation history",()->new AlertDialog.Builder(this).setTitle("Transformation history")
                .setMessage(c.optJSONArray("trace").toString()).setPositiveButton("OK",null).show()));
            if(!mode&&candidates.size()>1)card.addView(RootsUi.action(this,"Prefer this expression…",()->prefer(index)));
        }
    }
    private Map<String,Integer> features(JSONObject c)throws Exception{
        JSONObject m=c.getJSONObject("metrics");Map<String,Integer> out=new LinkedHashMap<>();
        for(var it=m.keys();it.hasNext();){String key=it.next();out.put(key,m.getInt(key));}return out;
    }
    private void prefer(int liked){
        if(busy||(assessOnly||creativeMode)!=resultMode||resultRecipe==null||!resultRecipe.equals(recipe.getText().toString())){
            tell("Run the current recipe before giving feedback.");return;
        }
        List<Integer> others=new ArrayList<>();List<String> labels=new ArrayList<>();
        for(int i=0;i<candidates.size();i++)if(i!=liked){others.add(i);labels.add(candidates.get(i).optString("text"));}
        new AlertDialog.Builder(this).setTitle("Prefer this expression over…").setItems(labels.toArray(new String[0]),(d,i)->{
            try{
                String updated=ExpressionRecipes.prefer(resultRecipe,features(candidates.get(liked)),features(candidates.get(others.get(i))),1);
                recipe.setText(updated);preferences.edit().putString(storageKey(),updated).apply();
                tell("Preference updated and saved locally. Run again to compare.");
            }catch(Exception e){tell(e.getMessage());}
        }).setNegativeButton("Cancel",null).show();
    }
    @Override protected void onDestroy(){worker.shutdownNow();super.onDestroy();}
}
