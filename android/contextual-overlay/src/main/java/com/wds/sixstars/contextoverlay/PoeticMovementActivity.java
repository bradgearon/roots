package com.wds.sixstars.contextoverlay;

import android.app.Activity;
import android.os.Bundle;
import android.widget.Button;
import android.widget.CheckBox;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;
import android.text.InputFilter;

public final class PoeticMovementActivity extends Activity {
    private EditText profile;
    private CryptoWordGenerator.Words words;
    private CheckBox rate;
    private TextView candidates,selected,resolutionInput,resolved,status;
    private boolean secondStarted;
    private Button run,random,download;
    private android.widget.Spinner modelSelector;
    private boolean busy,closed;
    @Override protected void onCreate(Bundle state){
        super.onCreate(state);
        LinearLayout shell=RootsUi.shell(this);
        shell.addView(RootsUi.header(this,getString(R.string.roots_ui_poetic),getString(R.string.roots_ui_poetic_sub)));
        ScrollView scroll=new ScrollView(this);
        LinearLayout content=RootsUi.column(this);int pad=RootsUi.dp(this,16);
        content.setPadding(pad,0,pad,pad);scroll.addView(content);
        shell.addView(scroll,new LinearLayout.LayoutParams(-1,0,1));
        LinearLayout prep=RootsUi.card(this,content);
        prep.addView(RootsUi.text(this,getString(R.string.roots_ui_preparation),18,RootsUi.TEXT,true));
        prep.addView(RootsUi.text(this,getString(R.string.roots_ui_cryptographically_random_nouns_and_verbs_the),13,RootsUi.MUTED,false));
        modelSelector=new android.widget.Spinner(this);
        RootsUi.styleSpinner(this,modelSelector,IntelligenceModel.labels());
        modelSelector.setSelection(IntelligenceModel.selected(this).ordinal());
        prep.addView(modelSelector);
        download=button(getString(R.string.roots_ui_download_selected_model),this::downloadModel);prep.addView(download);
        modelSelector.setOnItemSelectedListener(new android.widget.AdapterView.OnItemSelectedListener(){
            public void onItemSelected(android.widget.AdapterView<?> parent,android.view.View view,int position,long id){
                IntelligenceModel.values()[position].select(PoeticMovementActivity.this);
                if(!busy&&status!=null)status.setText(LocalIntelligenceProvider.localStatus(PoeticMovementActivity.this,IntelligenceModel.values()[position]));
            }
            public void onNothingSelected(android.widget.AdapterView<?> parent){}
        });
        random=button(getString(R.string.roots_ui_generate_new_nouns_and_verbs),this::generateWords);prep.addView(random);
        prep.addView(RootsUi.text(this,getString(R.string.roots_ui_profile),14,RootsUi.TEXT,true));
        profile=new EditText(this);profile.setSingleLine(true);profile.setFilters(new InputFilter[]{new InputFilter.LengthFilter(160)});
        profile.setText("Depth, beauty, novelty, coherence");prep.addView(profile);
        rate=new CheckBox(this);rate.setText(getString(R.string.roots_ui_rate_each_resolution_in_request_2));rate.setChecked(true);prep.addView(rate);
        candidates=RootsUi.text(this,"",14,RootsUi.MUTED,false);candidates.setTextIsSelectable(true);prep.addView(candidates);
        run=button(getString(R.string.roots_ui_run_two_requests),this::run);prep.addView(run);
        status=RootsUi.text(this,getString(R.string.roots_ui_ready),13,RootsUi.ACCENT,true);prep.addView(status);
        LinearLayout first=RootsUi.card(this,content);
        first.addView(RootsUi.text(this,getString(R.string.roots_ui_1_selection_and_ordinary_action),17,RootsUi.TEXT,true));
        selected=RootsUi.text(this,getString(R.string.roots_ui_not_run),15,RootsUi.TEXT,false);selected.setTextIsSelectable(true);first.addView(selected);
        LinearLayout second=RootsUi.card(this,content);
        second.addView(RootsUi.text(this,getString(R.string.roots_ui_2_displacement_and_resolution),17,RootsUi.TEXT,true));
        second.addView(RootsUi.text(this,getString(R.string.roots_ui_independent_request_2_input),13,RootsUi.MUTED,true));
        resolutionInput=RootsUi.text(this,getString(R.string.roots_ui_not_prepared),13,RootsUi.MUTED,false);resolutionInput.setTextIsSelectable(true);second.addView(resolutionInput);
        resolved=RootsUi.text(this,getString(R.string.roots_ui_not_run),15,RootsUi.TEXT,false);resolved.setTextIsSelectable(true);second.addView(resolved);
        shell.addView(RootsUi.action(this,getString(R.string.roots_ui_back),this::finish));
        RootsUi.styleInputs(this,shell);setContentView(shell);generateWords();
    }
    private Button button(String title,Runnable action){
        Button b=new Button(this);b.setText(title);b.setAllCaps(false);b.setTextColor(RootsUi.TEXT);
        b.setBackgroundTintList(android.content.res.ColorStateList.valueOf(0xFF164B50));
        b.setOnClickListener(v->action.run());return b;
    }
    private IntelligenceModel model(){return IntelligenceModel.values()[modelSelector.getSelectedItemPosition()];}
    private void downloadModel(){
        IntelligenceModel chosen=model();
        new android.app.AlertDialog.Builder(this).setTitle(chosen.label)
            .setMessage(getString(R.string.roots_ui_download_verified_model_weights_over_unmetered, chosen.terms()))
            .setNeutralButton(R.string.roots_ui_review_terms,(d,w)->startActivity(new android.content.Intent(android.content.Intent.ACTION_VIEW,android.net.Uri.parse(chosen.terms()))))
            .setNegativeButton(R.string.roots_ui_cancel,null).setPositiveButton(R.string.roots_ui_agree_and_download,(d,w)->{
                download.setEnabled(false);
                LocalIntelligenceProvider.download(this,chosen,(message,error)->runOnUiThread(()->{
                    if(closed)return;download.setEnabled(true);status.setText(error==null?message:error);
                }));
            }).show();
    }
    private PoeticMovement.Input input(){return PoeticMovement.input(words,profile.getText().toString(),rate.isChecked());}
    private void generateWords(){
        if(busy)return;
        words=CryptoWordGenerator.generate();
        candidates.setText(getString(R.string.roots_ui_nouns_1_s_verbs_2_s, String.join(", ",words.nouns()), String.join(", ",words.verbs())));
        selected.setText(getString(R.string.roots_ui_not_run));resolutionInput.setText(getString(R.string.roots_ui_not_prepared));resolved.setText(getString(R.string.roots_ui_not_run));status.setText(LocalIntelligenceProvider.localStatus(this,model()));
    }
    private void showCandidates(PoeticMovement.Input in){
        candidates.setText(getString(R.string.roots_ui_nouns_1_s_verbs_2_s, String.join(", ",in.nouns()), String.join(", ",in.verbs())));
    }
    private void run(){
        if(busy)return;
        final PoeticMovement.Input in;
        try{in=input();}catch(IllegalArgumentException e){status.setText(e.getMessage());return;}
        final IntelligenceModel chosen=model();
        showCandidates(in);busy=true;run.setEnabled(false);random.setEnabled(false);profile.setEnabled(false);rate.setEnabled(false);modelSelector.setEnabled(false);download.setEnabled(false);
        secondStarted=false;selected.setText(getString(R.string.roots_ui_waiting));resolutionInput.setText(getString(R.string.roots_ui_awaiting_valid_selection));resolved.setText(getString(R.string.roots_ui_not_started));status.setText(getString(R.string.roots_ui_queued_on_local_inference_engine));
        LocalIntelligenceProvider.testMovement(this,chosen,in,new LocalFunctionGemmaProvider.MovementResult(){
            @Override public void progress(String stage,String message){runOnUiThread(()->{
                if(closed)return;
                switch(stage){
                    case "selection_stream":StreamText.reveal(selected,message);break;
                    case "resolution_stream":StreamText.reveal(resolved,message);break;
                    case "selected":selected.setText(message);break;
                    case "resolution_input":resolutionInput.setText(message);break;
                    case "resolve":case "movement_resolve":secondStarted=true;resolved.setText(getString(R.string.roots_ui_generating));status.setText(message);break;
                    case "invalid_selection":selected.setText(getString(R.string.roots_ui_invalid_model_output_1_s, message));resolved.setText(getString(R.string.roots_ui_not_started_request_1_invalid));break;
                    case "invalid_resolution":resolved.setText(getString(R.string.roots_ui_invalid_model_output_1_s, message));break;
                    default:status.setText(message);
                }
            });}
            @Override public void completed(PoeticMovement.Run result,String error){runOnUiThread(()->{
                if(closed)return;
                busy=false;run.setEnabled(true);random.setEnabled(true);profile.setEnabled(true);rate.setEnabled(true);modelSelector.setEnabled(true);download.setEnabled(true);
                if(error!=null){status.setText(error);if(!secondStarted){resolutionInput.setText(getString(R.string.roots_ui_not_prepared_request_1_did_not));resolved.setText(getString(R.string.roots_ui_not_started_request_1_did_not));}else if(resolved.getText().toString().equals(getString(R.string.roots_ui_generating)))resolved.setText(getString(R.string.roots_ui_request_2_failed));return;}
                StringBuilder b=new StringBuilder();
                for(PoeticMovement.Resolution r:result.resolutions()){
                    PoeticMovement.Pair p=result.pairs().get(r.index()-1);
                    b.append(r.index()).append(". ").append(p.noun()).append(" · ").append(p.replacement()).append('\n')
                     .append(r.expression()).append('\n');
                    if(r.rating()!=null)b.append("Model self-rating: ").append(r.rating()).append("/10\n");
                    b.append('\n');
                }
                resolved.setText(b.toString().trim());
                status.setText(getString(R.string.roots_ui_1_s_2_requests_2_s, chosen.label, result.elapsedMs(), result.firstStats()[6], result.secondStats()[6]));
            });}
        });
    }
    @Override protected void onDestroy(){closed=true;super.onDestroy();}
}
