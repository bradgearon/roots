package com.wds.sixstars.contextoverlay;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;

/** Reader effects in canonical order; the final wire field is legacy quality. */
final class EmotionVector27 {
    static final String SCHEMA="roots-reader27-style-v2";
    static final String[] NAMES={"Amusement","Delight","Playfulness","Curiosity","Intrigue","Wonder","Awe","Admiration","Inspiration","Contemplation","Resonance","Tenderness","Warmth","Hope","Nostalgia","Longing","Melancholy","Grief","Compassion","Concern","Unease","Anger","Disgust","Surprise","Exhilaration","Serenity","Resolve"};
    private final int[] scores;
    private EmotionVector27(int[] scores){this.scores=scores;}
    static EmotionVector27 parse(String raw){
        if(raw==null||raw.length()>256)throw new IllegalArgumentException("Emotion vector bounds");
        String[] fields=raw.trim().split(";",-1);
        if(fields.length!=28)throw new IllegalArgumentException("Emotion vector length");
        int[] scores=new int[28];
        for(int i=0;i<scores.length;i++){
            if(!fields[i].matches("[0-9]{1,3}"))throw new IllegalArgumentException("Emotion score");
            scores[i]=Integer.parseInt(fields[i]);
            if(scores[i]>100)throw new IllegalArgumentException("Emotion score range");
        }
        return new EmotionVector27(scores);
    }
    // The legacy 28th field is validated for wire compatibility but never
    // drives the UI. Use the three strongest independent reader effects;
    // zero-valued slots count too, so adding an effect never lowers the score.
    double overallPercent(){
        int first=0,second=0,third=0;
        for(int i=0;i<NAMES.length;i++){
            int v=scores[i];
            if(v>=first){third=second;second=first;first=v;}
            else if(v>=second){third=second;second=v;}
            else if(v>third)third=v;
        }
        return (first+second+third)/3.0;
    }
    String overall(){return String.format(Locale.ROOT,"%.1f/10",overallPercent()/10.0);}
    List<String> top(){
        ArrayList<Integer> ids=new ArrayList<>();
        for(int i=0;i<27;i++)if(scores[i]>0)ids.add(i);
        ids.sort(Comparator.<Integer>comparingInt(i->scores[i]).reversed().thenComparingInt(i->i));
        List<String> names=new ArrayList<>();
        for(int i=0;i<Math.min(3,ids.size());i++)names.add(NAMES[ids.get(i)]);
        return names;
    }
    String summary(){List<String> names=top();return overall()+(names.isEmpty()?"":" · "+String.join(" · ",names));}
    String details(){
        List<String> top=top();ArrayList<String> rows=new ArrayList<>();
        rows.add("Overall reader-emotion intensity "+overall());
        for(String name:top)for(int i=0;i<NAMES.length;i++)if(NAMES[i].equals(name))rows.add(name+" "+scores[i]+"/100");
        return String.join("\n",rows);
    }
}
