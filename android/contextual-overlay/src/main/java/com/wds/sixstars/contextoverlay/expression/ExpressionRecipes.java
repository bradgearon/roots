package com.wds.sixstars.contextoverlay.expression;

import java.util.Map;
import java.util.ArrayList;
import java.util.List;

/** Data-only recipe presets and the same explicit sign-based preference
 * adjustment as the native Honey primitive. No inferred user preference. */
public final class ExpressionRecipes {
    private ExpressionRecipes(){}
    public static final String POETRY="RXR1\nseq\t3\nbeam\t4\t2\nseq\t3\nassociate\taction\tmetaphor\t8\nrealize\nassess\timagery=4\tanchors=1\nseq\t3\nassociate\tpatient\tassociated\t8\nrealize\nassess\timagery=4\tanchors=1\nunique\nbest\t4\n";
    public static final String LITERAL="RXR1\nseq\t5\nassociate\taction\tsynonym\t8\nliteral_only\nrealize\nassess\tanchors=5\tvariety=1\nbest\t4\n";
    // Explore a real lexical graph. Each independent branch changes only
    // one role, retaining the original and recording figurative substitutions.
    public static final String WORDNET="RXR1\nseq\t5\nbranch\t6\nassociate\tagent\tsynonym\t4\nassociate\taction\tsynonym\t4\nassociate\tpatient\tsynonym\t4\nassociate\tagent\tassociated\t4\nassociate\taction\tassociated\t4\nassociate\tpatient\tassociated\t4\nrealize\nunique\nassess\tanchors=2\tvariety=1\nexplore\t4\t0\n";
    public static String nextVariation(String recipe){
        if(recipe==null||!recipe.startsWith("RXR1\n"))throw new IllegalArgumentException("Invalid recipe.");
        String clean=recipe.stripTrailing();
        int last=clean.lastIndexOf('\n');
        if(last<0)throw new IllegalArgumentException("The recipe must end in best or explore.");
        String[] fields=clean.substring(last+1).split("\t",-1);
        int count,page;
        if(fields.length==2&&fields[0].equals("best")){count=Integer.parseInt(fields[1]);page=1;}
        else if(fields.length==3&&fields[0].equals("explore")){
            count=Integer.parseInt(fields[1]);int previous=Integer.parseInt(fields[2]);
            if(previous<0||previous>1000000)throw new IllegalArgumentException("Invalid exploration page.");
            page=previous==1000000?0:previous+1;
        }else throw new IllegalArgumentException("The recipe must end in best or explore to browse candidates.");
        if(count<1||count>32)throw new IllegalArgumentException("Explore supports 1–32 candidates.");
        return clean.substring(0,last+1)+"explore\t"+count+"\t"+page+"\n";
    }
    // Five distinct compositions of the same subject/action roots. Each
    // branch grows its own candidates, applies its own scoring, and selects
    // one original expression; no branch can consume another's quota.
    public static String tweetOriginals(int variation){
        if(variation<0||variation>999999)throw new IllegalArgumentException("Invalid creative variation.");
        String page=Integer.toString(variation);
        String next=Integer.toString(variation+1);
        return "RXR1\nseq\t2\nroots\nbranch\t5\n"+
            "seq\t4\ngrow\tsubject\timage\t6\t"+page+"\nexpress\tmetaphor\t"+page+"\nassess\troot_echo=3\tcreative_novelty=4\tlength:16=1\nbest\t1\n"+
            "seq\t4\ngrow\tsubject\timage\t6\t"+next+"\nexpress\tpersonification\t"+page+"\nassess\troot_echo=3\tcreative_sound=4\tlength:14=1\nbest\t1\n"+
            "seq\t5\ngrow\tsubject\tassociated\t3\t"+page+"\ngrow\tsubject\timage\t3\t"+next+"\nexpress\tcontrast\t"+page+"\nassess\troot_echo=3\tcreative_novelty=3\tbigrams=2\nbest\t1\n"+
            "seq\t5\ngrow\tverb\tsynonym\t4\t"+page+"\ngrow\tsubject\timage\t3\t"+page+"\nexpress\taphorism\t"+page+"\nassess\troot_echo=4\tcreative_novelty=2\tlength:18=2\nbest\t1\n"+
            "seq\t4\ngrow\tsubject\timage\t6\t"+next+"\nexpress\twit\t"+page+"\nassess\troot_echo=2\tcreative_novelty=2\tlength:15=4\nbest\t1\n";
    }
    // Independent vocabulary pools, not authored subject/action pairs or
    // thematic groups. A seed makes an experiment repeatable. The native
    // recipe determines the actual roots and all subsequent writing.
    private static final String[] EXPERIMENT_NOUNS=(
        "river stone window memory feather lantern ocean frost garden clock rain shadow " +
        "harbor candle mountain silence mirror bird moon forest thread glass thunder dawn " +
        "horizon ember leaf bridge snow dust bell meadow wave anchor branch wheel shell " +
        "path blossom night door cloud sun star light island valley flame echo pearl " +
        "compass book willow sky sand mist roof shore grain song breath").split(" ");
    private static final String[] EXPERIMENT_VERBS=(
        "carry hide swallow embrace conceal wander gather scatter drift bend listen " +
        "whisper tremble remember forget return discover awaken descend rise unfold " +
        "break mend follow cross dissolve reflect shelter illuminate weave linger " +
        "bloom sing borrow surrender reveal preserve escape seek turn " +
        "float depart arrive touch wait rest open close travel fall grow " +
        "shine hold pull send stretch protect divide connect transform").split(" ");
    private static void sampleWords(String[] pool,int count,java.util.Random random,List<String> output){
        List<String> values=new ArrayList<>(new java.util.LinkedHashSet<>(List.of(pool)));
        java.util.Collections.shuffle(values,random);
        output.addAll(values.subList(0,Math.min(count,values.size())));
    }
    public static String experimentWords(long seed,boolean demo){
        java.util.Random random=new java.util.Random(seed);
        List<String> words=new ArrayList<>();
        sampleWords(demo?new String[]{"sun","star","cloud","shadow","light"}:EXPERIMENT_NOUNS,12,random,words);
        sampleWords(demo?new String[]{"carry","hide","swallow","embrace","conceal"}:EXPERIMENT_VERBS,12,random,words);
        java.util.Collections.shuffle(words,random);
        return String.join(" ",words);
    }
    public static final String ASSESS="RXR1\nassess\tvariety=1\tadjacent=1\tbigrams=1\n";
    public static String frame(String agent,String action,String patient,boolean past,boolean pluralAgent,boolean pluralPatient){
        for(String id:List.of(agent,action,patient))
            if(id.isBlank()||id.length()>256||id.codePoints().anyMatch(Character::isISOControl))
                throw new IllegalArgumentException("Enter a base-form noun or verb (or a lexical concept ID).");
        return "RXF1\t"+agent+"\t"+action+"\t"+patient+"\t"+(past?"past":"present")+"\t"+
            (pluralAgent?"plural":"singular")+"\t"+(pluralPatient?"plural":"singular");
    }
    public static String text(String text){
        if(text==null||text.isBlank()||text.getBytes(java.nio.charset.StandardCharsets.UTF_8).length>2048)
            throw new IllegalArgumentException("Enter up to 2,048 UTF-8 bytes of writing.");
        return "RXT1\n"+text;
    }
    public static String prefer(String recipe,Map<String,Integer> liked,Map<String,Integer> rejected,int step){
        if(recipe==null||!recipe.startsWith("RXR1\n")||step<1||step>50)throw new IllegalArgumentException("Invalid preference.");
        for(var e:liked.entrySet())if(rejected.containsKey(e.getKey())&&
            (e.getValue()<0||e.getValue()>1000||rejected.get(e.getKey())<0||rejected.get(e.getKey())>1000))
            throw new IllegalArgumentException("Invalid candidate metrics.");
        String[] lines=recipe.split("\n",-1);boolean changed=false;
        for(int i=1;i<lines.length;i++){
            String[] parts=lines[i].split("\t",-1);
            if(!parts[0].equals("assess"))continue;
            for(int j=1;j<parts.length;j++){
                int eq=parts[j].lastIndexOf('=');if(eq<=0)throw new IllegalArgumentException("Invalid metric weight.");
                String metric=parts[j].substring(0,eq);
                if(!liked.containsKey(metric)||!rejected.containsKey(metric))continue;
                int w=Integer.parseInt(parts[j].substring(eq+1));
                if(w<0||w>1000)throw new IllegalArgumentException("Invalid metric weight.");
                int sign=Integer.compare(liked.get(metric),rejected.get(metric));
                if(sign==0||w==0)continue;
                int updated=Math.max(1,Math.min(1000,w+sign*step));
                if(updated!=w){parts[j]=metric+"="+updated;changed=true;}
            }
            lines[i]=String.join("\t",parts);
        }
        if(!changed)throw new IllegalArgumentException("These candidates provide no adjustable preference signal.");
        return String.join("\n",lines);
    }
}
