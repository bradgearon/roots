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
    public static final String ASSESS="RXR1\nassess\tvariety=1\tadjacent=1\tbigrams=1\n";
    public static String frame(String agent,String action,String patient,boolean past,boolean pluralAgent,boolean pluralPatient){
        for(String id:List.of(agent,action,patient))
            if(id.isBlank()||id.length()>256||id.codePoints().anyMatch(Character::isISOControl))
                throw new IllegalArgumentException("Use valid lexical concept IDs.");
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
