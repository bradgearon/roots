package com.wds.sixstars.contextoverlay;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;

/** Reader effects in canonical order, plus a separate overall quality rating. */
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
    String overall(){return String.format(Locale.ROOT,"%.1f/10",scores[27]/10.0);}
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
        rows.add("Overall reading value "+overall());
        for(String name:top)for(int i=0;i<NAMES.length;i++)if(NAMES[i].equals(name))rows.add(name+" "+scores[i]+"/100");
        return String.join("\n",rows);
    }
}
