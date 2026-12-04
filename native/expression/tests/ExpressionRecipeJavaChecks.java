import com.wds.sixstars.contextoverlay.expression.ExpressionRecipes;
import java.util.Map;
public class ExpressionRecipeJavaChecks {
    public static void main(String[] args)throws Exception{
        if(!ExpressionRecipes.frame("cloud","hide","sun",false,false,false).equals("RXF1\tcloud\thide\tsun\tpresent\tsingular\tsingular"))throw new AssertionError("frame");
        String changed=ExpressionRecipes.prefer(ExpressionRecipes.POETRY,Map.of("imagery",900,"anchors",100),Map.of("imagery",100,"anchors",900),1);
        if(!changed.contains("imagery=5\tanchors=1"))throw new AssertionError("preference update");
        try{ExpressionRecipes.frame("cloud\nbad","hide","sun",false,false,false);throw new AssertionError("invalid frame accepted");}catch(IllegalArgumentException expected){}
        try{ExpressionRecipes.text(" ".repeat(2049));throw new AssertionError("invalid text accepted");}catch(IllegalArgumentException expected){}
        String fixture="RXL1\tfixture-en/1\n"+
            "lexeme\t1\tcloud\tn\tclouds\t\t\tsky\t0\t0\n"+
            "lexeme\t2\tstar\tn\tstars\t\t\tsky\t0\t0\n"+
            "lexeme\t3\tcarry\tv\t\tcarries\tcarried\tmovement\t0\t0\n"+
            "lexeme\t4\thide\tv\t\thides\thid\tmovement\t0\t0\n"+
            "lexeme\t5\tcloud\tn\tclouds\t\t\tsky\t0\t0\n"+
            "lexeme\t6\tice cream\tn\t\t\t\tfood\t0\t0\n"+
            "link\t1\tassociated\t2\n";
        var vocabulary=com.wds.sixstars.contextoverlay.expression.ExperimentVocabulary.fromLexicon(
            fixture.getBytes(java.nio.charset.StandardCharsets.UTF_8));
        if(vocabulary.nounCount()!=2||vocabulary.verbCount()!=2)throw new AssertionError("dictionary POS/dedup");
        String words=vocabulary.sample(12,new java.security.SecureRandom());
        if(!new java.util.HashSet<>(java.util.List.of(words.split(" "))).equals(
            java.util.Set.of("cloud","star","carry","hide")))throw new AssertionError("dictionary-only sampling");
        if(args.length>0){
            var full=com.wds.sixstars.contextoverlay.expression.ExperimentVocabulary.fromLexicon(
                java.nio.file.Files.readAllBytes(java.nio.file.Path.of(args[0])));
            if(full.nounCount()<10000||full.verbCount()<1000)throw new AssertionError("full dictionary not indexed");
            for(int i=0;i<20;i++)if(full.sample(12,new java.security.SecureRandom()).split(" ").length!=24)
                throw new AssertionError("full dictionary sample");
            System.out.println("WordNet vocabulary: "+full.nounCount()+" nouns, "+full.verbCount()+" verbs");
        }
        System.out.println("Expression recipe Java checks passed");
    }
}
