package com.wds.sixstars.contextoverlay;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.Intent;
import android.net.Uri;
import android.widget.EditText;
import android.widget.Toast;
import com.wds.sixstars.contextoverlay.tree.NativeTree;
import com.wds.sixstars.contextoverlay.tree.TreeRuntime;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/** Source navigation never uses fabricated X IDs or a search URL as a post URL. */
public final class KnowledgeRecordActions {
    private static final ExecutorService WORK=Executors.newSingleThreadExecutor(r->{Thread t=new Thread(r,"RootsRecordActions");t.setDaemon(true);return t;});
    public static void open(Activity activity,NativeTree.Master record,Runnable changed){
        String url=XPostLink.forRecord(record);
        if(url.isEmpty()){
            if(record.key().startsWith("local:x:")){
                new AlertDialog.Builder(activity).setTitle(activity.getString(R.string.roots_ui_original_post_link_unavailable))
                    .setMessage(activity.getString(R.string.roots_ui_x_has_not_exposed_an_unambiguous))
                    .setPositiveButton(R.string.roots_ui_attach_link,(d,w)->attach(activity,record,changed))
                    .setNeutralButton(R.string.roots_ui_record_options,(d,w)->options(activity,record,changed))
                    .setNegativeButton(R.string.roots_ui_close,null).show();
            }else options(activity,record,changed);
            return;
        }
        Intent intent=new Intent(Intent.ACTION_VIEW,Uri.parse(url));
        try{activity.startActivity(new Intent(intent).setPackage("com.twitter.android"));}
        catch(android.content.ActivityNotFoundException e){
            try{activity.startActivity(intent);}catch(android.content.ActivityNotFoundException ignored){toast(activity,activity.getString(R.string.roots_ui_no_app_can_open_the_source));}
        }
    }
    private static void toast(Activity a,String message){if(!a.isDestroyed())Toast.makeText(a,message,Toast.LENGTH_LONG).show();}
    private static String prefix(NativeTree.Master record){return record.key().startsWith("local:mesh:")?"record.mesh.":"record.x.";}
    public static void options(Activity activity,NativeTree.Master record,Runnable changed){
        if(record.key().isEmpty()){
            new AlertDialog.Builder(activity).setTitle(activity.getString(R.string.roots_ui_raw_observation)).setMessage(record.body().body()).setPositiveButton(R.string.roots_ui_close,null).show();
            return;
        }
        String language=new OverlayPreferences(activity).targetLanguage();
        String title=record.latest("topic");if(title.isEmpty())title=record.first("author");if(title.isEmpty())title=activity.getString(R.string.roots_ui_knowledge_record);
        final String[] labels={activity.getString(R.string.roots_ui_view_original_and_localized_text),activity.getString(R.string.roots_ui_attach_exact_x_post_link),activity.getString(R.string.roots_ui_translate_into_language, language),activity.getString(R.string.roots_ui_confirm_original_language, language),activity.getString(R.string.roots_ui_add_private_understanding),activity.getString(R.string.roots_ui_mark_wanted),activity.getString(R.string.roots_ui_publish_a_shareable_remembrance),activity.getString(R.string.roots_ui_publish_original_public_post)};
        new AlertDialog.Builder(activity).setTitle(title).setItems(labels,(dialog,index)->{
            switch(index){
                case 0 -> {
                    NativeTree.Fragment original=record.body(),local=record.localized(language);
                    String message=local.sequence()==original.sequence()?original.body():
                        activity.getString(R.string.roots_ui_localized_and_original, local.body(), original.body());
                    String link=XPostLink.forRecord(record);if(!link.isEmpty())message+="\n\n"+link;
                    new AlertDialog.Builder(activity).setTitle(activity.getString(R.string.roots_ui_knowledge)).setMessage(message).setPositiveButton(R.string.roots_ui_close,null).show();
                }
                case 1 -> attach(activity,record,changed);
                case 2 -> translate(activity,record,language,changed);
                case 3 -> new AlertDialog.Builder(activity).setTitle(activity.getString(R.string.roots_ui_confirm_language))
                    .setMessage(activity.getString(R.string.roots_ui_confirm_language_instruction, language))
                    .setNegativeButton(R.string.roots_ui_cancel,null).setPositiveButton(R.string.roots_ui_confirm,(d,w)->store(activity,record,"localized",record.body().body(),language,TreeRuntime.get(activity).captureEpoch(),changed)).show();
                case 4 -> understand(activity,record,language,changed);
                case 5 -> store(activity,record,"want","wanted","",TreeRuntime.get(activity).captureEpoch(),changed);
                case 6 -> MeshActivity.publish(activity,record,changed);
                case 7 -> PublicTreePublishing.confirmOne(activity,record,changed);
            }
        }).setNegativeButton(R.string.roots_ui_close,null).show();
    }
    private static void understand(Activity activity,NativeTree.Master record,String language,Runnable changed){
        EditText input=new EditText(activity);input.setMinLines(3);input.setHint(activity.getString(R.string.roots_ui_what_do_you_understand_about_this));
        input.setFilters(new android.text.InputFilter[]{new android.text.InputFilter.LengthFilter(3000)});
        new AlertDialog.Builder(activity).setTitle(activity.getString(R.string.roots_ui_private_understanding))
            .setMessage(activity.getString(R.string.roots_ui_a_local_language_interpretation_or_relationship))
            .setView(input).setNegativeButton(R.string.roots_ui_cancel,null).setPositiveButton(R.string.roots_ui_save,(d,w)->{
                String text=input.getText().toString().trim();if(!text.isEmpty())store(activity,record,"understanding",text,language,TreeRuntime.get(activity).captureEpoch(),changed);
            }).show();
    }
    private static void attach(Activity activity,NativeTree.Master record,Runnable changed){
        EditText input=new EditText(activity);input.setSingleLine(true);input.setHint("https://x.com/…/status/…");input.setText(XPostLink.forRecord(record));
        AlertDialog dialog=new AlertDialog.Builder(activity).setTitle(activity.getString(R.string.roots_ui_attach_the_original_post_link))
            .setMessage(activity.getString(R.string.roots_ui_copy_the_link_from_that_exact))
            .setView(input).setNegativeButton(R.string.roots_ui_cancel,null).setPositiveButton(R.string.roots_ui_save,null).create();
        dialog.setOnShowListener(v->dialog.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener(b->{
            String canonical=XPostLink.canonical(input.getText().toString());
            if(canonical.isEmpty()){input.setError(activity.getString(R.string.roots_ui_enter_an_exact_https_x_status));return;}
            store(activity,record,"link-confirmed",canonical,"",TreeRuntime.get(activity).captureEpoch(),changed);dialog.dismiss();
        }));dialog.show();
    }
    private static void translate(Activity activity,NativeTree.Master record,String language,Runnable changed){
        if(!new OverlayPreferences(activity).enabled()){toast(activity,activity.getString(R.string.roots_ui_enable_local_translation_consent_in_settings));return;}
        NativeTree.Fragment original=record.body();
        if(original.body().length()>1200){toast(activity,activity.getString(R.string.roots_ui_this_record_is_too_long_for));return;}
        long epoch=TreeRuntime.get(activity).captureEpoch();
        toast(activity,activity.getString(R.string.roots_ui_translating_locally));
        InferenceHistory.Attempt attempt=InferenceHistory.get(activity).begin("Phone","PLaMo","Localize knowledge","Explicit private localization");
        new LocalPLaMoTranslationProvider(activity).translate(original.body(),original.language(),language,new TranslationProvider.Result(){
            @Override public void started(){attempt.running("Running");}
            @Override public void completed(String text,String error){
                attempt.finish(error==null&&text!=null&&!text.trim().isEmpty(),error==null?"Local generation completed":"Local generation failed");
                if(error!=null||text==null||text.trim().isEmpty()){activity.runOnUiThread(()->toast(activity,error==null?activity.getString(R.string.roots_ui_no_translation_returned):error));return;}
                store(activity,record,"translation",text,language,epoch,changed);
            }
        });
    }
    private static void store(Activity activity,NativeTree.Master record,String role,String text,String language,long epoch,Runnable changed){
        TreeRuntime tree=TreeRuntime.get(activity);
        WORK.execute(()->{
            String error=null;
            try{String source=prefix(record)+((role.equals("translation")||role.equals("localized")||role.equals("understanding"))?language+".":"")+role;
                tree.storeExplicit(java.util.Collections.singletonList(new NativeTree.Observation(source,record.key(),text,language,System.currentTimeMillis())),epoch);}
            catch(Exception|LinkageError e){error=activity.getString(R.string.roots_ui_save_record_failed, e.getMessage());}
            String message=error;
            activity.runOnUiThread(()->{if(activity.isDestroyed())return;if(message==null){changed.run();toast(activity,activity.getString(R.string.roots_ui_knowledge_updated));}else toast(activity,message);});
        });
    }
}
