package com.wds.sixstars.contextoverlay;

import android.app.Activity;
import android.view.View;
import android.view.ViewGroup;
import android.widget.BaseAdapter;
import android.widget.LinearLayout;
import android.widget.TextView;
import com.wds.sixstars.contextoverlay.tree.NativeTree;
import java.text.DateFormat;
import java.util.Date;
import java.util.List;
import java.util.Locale;

/** Shared record cards. Never create unavailable authors, metrics or text. */
public final class KnowledgeRecordAdapter extends BaseAdapter {
    private final Activity activity;
    private final List<NativeTree.Master> rows;
    private final java.util.Map<String,KnowledgeRank.Ranked> ranks;
    public KnowledgeRecordAdapter(Activity activity,List<NativeTree.Master> rows){this(activity,rows,null);}
    KnowledgeRecordAdapter(Activity activity,List<NativeTree.Master> rows,java.util.Map<String,KnowledgeRank.Ranked> ranks){
        this.activity=activity;this.rows=rows;this.ranks=ranks;
    }
    @Override public int getCount(){return rows.size();}
    @Override public Object getItem(int p){return rows.get(p);}
    @Override public long getItemId(int p){return rows.get(p).sequence();}
    @Override public boolean hasStableIds(){return true;}
    @Override public View getView(int p,View convert,ViewGroup parent){
        NativeTree.Master record=rows.get(p);
        String localLanguage=new OverlayPreferences(activity).targetLanguage();
        NativeTree.Fragment originalBody=record.body(),body=record.localized(localLanguage);
        boolean translated=body.source().endsWith(".translation");
        boolean home=ranks!=null;
        boolean mesh=record.key().startsWith("local:mesh:");
        LinearLayout outer=RootsUi.column(activity);
        LinearLayout card=RootsUi.card(activity,outer);
        boolean grouped=!record.key().isEmpty();
        String sourceLink=XPostLink.forRecord(record);
        String author=grouped?record.first("author"):"";
        String handle=grouped?record.first("handle"):"";
        String externalPeer=mesh?record.latest("external-peer"):"";
        card.addView(RootsUi.text(activity,!externalPeer.isEmpty()?activity.getString(R.string.roots_ui_roots_mesh_external_reference):mesh?activity.getString(R.string.roots_ui_roots_mesh_remembrance):grouped?activity.getString(R.string.roots_ui_x_knowledge):activity.getString(R.string.roots_ui_raw_observation_2),12,RootsUi.ACCENT,true));
        if(!externalPeer.isEmpty())card.addView(RootsUi.text(activity,activity.getString(R.string.roots_ui_received_via_axon, externalPeer.substring(0,Math.min(12,externalPeer.length()))),12,RootsUi.MUTED,false));
        String topic=record.latest("topic");if(!topic.isEmpty())card.addView(RootsUi.text(activity,topic,18,RootsUi.TEXT,true));
        if(!author.isEmpty())card.addView(RootsUi.text(activity,author,17,RootsUi.TEXT,true));
        if(!handle.isEmpty())card.addView(RootsUi.text(activity,handle,13,RootsUi.MUTED,false));
        String language=body.language().isEmpty()?activity.getString(R.string.roots_ui_language_unknown):body.language().toUpperCase(Locale.ROOT);
        card.addView(RootsUi.text(activity,language+(translated?" · "+activity.getString(R.string.roots_ui_translated):localLanguage.equals(body.language())?" · "+activity.getString(R.string.roots_ui_local_language):" · "+activity.getString(R.string.roots_ui_original_not_localized))+" · "+DateFormat.getDateTimeInstance(DateFormat.MEDIUM,DateFormat.SHORT).format(new Date(originalBody.at())),12,RootsUi.MUTED,false));
        TextView original=RootsUi.text(activity,body.body(),16,RootsUi.TEXT,false);
        // Selectable child views consume ListView taps and long presses.
        // Grouped records use card navigation; raw observations remain selectable.
        original.setTextIsSelectable(!grouped&&sourceLink.isEmpty()&&!home);
        if(home)original.setMaxLines(9);
        original.setPadding(0,RootsUi.dp(activity,8),0,RootsUi.dp(activity,8));
        original.setLineSpacing(RootsUi.dp(activity,3),1f);card.addView(original);
        if(grouped&&!home){
            if(body.sequence()!=originalBody.sequence())card.addView(RootsUi.text(activity,activity.getString(R.string.roots_ui_record_original, originalBody.body()),13,RootsUi.MUTED,false));
            for(NativeTree.Fragment f:record.members()){
                if(f.sequence()==body.sequence()||f.sequence()==originalBody.sequence()||f.source().endsWith(".author")||f.source().endsWith(".handle")||f.source().endsWith(".offer"))continue;
                String role=f.source().substring(f.source().lastIndexOf('.')+1);
                String label=roleLabel(role);
                TextView member=RootsUi.text(activity,label+" · "+f.body(),13,RootsUi.MUTED,false);
                card.addView(member);
            }
        }
        if(home){
            KnowledgeRank.Ranked rank=ranks.get(record.key());
            if(rank!=null){
                if(!rank.branches().isEmpty())card.addView(RootsUi.text(activity,activity.getString(R.string.roots_ui_record_branches, String.join("  /  ",rank.branches())),13,RootsUi.ACCENT,false));
                String metrics=activity.getString(R.string.roots_ui_record_relation_types, rank.relations())+(rank.replicas()>0?" · "+activity.getString(R.string.roots_ui_record_observed_peers, rank.replicas()):"")+(rank.demand()>0?" · "+activity.getString(R.string.roots_ui_record_observed_wants, rank.demand()):"");
                card.addView(RootsUi.text(activity,metrics,12,RootsUi.MUTED,false));
                if(rank.wave()!=null){
                    var wave=rank.wave();
                    card.addView(RootsUi.text(activity,activity.getString(R.string.roots_ui_record_wave, wave.activation()*100, wave.convergence()*100, wave.novelty()*100, wave.neighbors()),12,RootsUi.ACCENT,false));
                }
            }
            String metrics="";for(String role:new String[]{"reply-count","repost-count","like-count","view-count"}){
                String value=record.latest(role);if(!value.isEmpty())metrics+=(metrics.isEmpty()?"":"  ·  ")+roleLabel(role)+" "+value;
            }
            if(!metrics.isEmpty())card.addView(RootsUi.text(activity,metrics,12,RootsUi.MUTED,false));
            String understanding=record.latest("understanding");
            if(!understanding.isEmpty()){TextView note=RootsUi.text(activity,activity.getString(R.string.roots_ui_record_understanding, understanding),14,RootsUi.MUTED,false);note.setMaxLines(3);card.addView(note);}
            if(!record.latest("want").isEmpty())card.addView(RootsUi.text(activity,activity.getString(R.string.roots_ui_wanted),12,RootsUi.ACCENT,true));
        }
        String footer;
        if(!sourceLink.isEmpty())footer=activity.getString(R.string.roots_ui_open_original_on_x_hold_for);
        else if(record.key().startsWith("local:x:"))footer=activity.getString(R.string.roots_ui_source_link_not_captured_tap_to);
        else if(grouped)footer=activity.getString(R.string.roots_ui_tap_for_details_hold_for_options);
        else footer=activity.getString(R.string.roots_ui_record_fragment, body.source(), body.sequence());
        if(grouped&&!home)footer+=activity.getString(R.string.roots_ui_record_fragments, record.members().size(), record.sequence());
        TextView foot=RootsUi.text(activity,footer,12,sourceLink.isEmpty()?RootsUi.MUTED:RootsUi.ACCENT,false);
        foot.setPadding(0,RootsUi.dp(activity,8),0,0);card.addView(foot);
        return outer;
    }
    private String roleLabel(String role){
        return switch(role){
            case "body" -> activity.getString(R.string.roots_ui_body);
            case "author" -> activity.getString(R.string.roots_ui_author);
            case "handle" -> activity.getString(R.string.roots_ui_handle);
            case "link" -> activity.getString(R.string.roots_ui_link);
            case "time" -> activity.getString(R.string.roots_ui_time);
            case "reply-count" -> activity.getString(R.string.roots_ui_replies);
            case "repost-count" -> activity.getString(R.string.roots_ui_reposts);
            case "like-count" -> activity.getString(R.string.roots_ui_likes);
            case "view-count" -> activity.getString(R.string.roots_ui_views);
            case "media-description" -> activity.getString(R.string.roots_ui_media_description);
            case "context" -> activity.getString(R.string.roots_ui_context);
            case "poll-option" -> activity.getString(R.string.roots_ui_poll_option);
            case "translation" -> activity.getString(R.string.roots_ui_translation);
            case "localized" -> activity.getString(R.string.roots_ui_localized);
            case "understanding" -> activity.getString(R.string.roots_ui_understanding);
            case "want" -> activity.getString(R.string.roots_ui_wanted);
            case "topic" -> activity.getString(R.string.roots_ui_topic);
            case "external-peer" -> activity.getString(R.string.roots_ui_source_peer);
            case "link-confirmed" -> activity.getString(R.string.roots_ui_confirmed_link);
            default -> role.replace('-', ' ');
        };
    }
}
