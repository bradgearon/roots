import com.wds.sixstars.contextoverlay.expression.NativeExpression;

public class ExpressionJniChecks {
    static void check(boolean ok,String message){if(!ok)throw new AssertionError(message);}
    public static void main(String[] args){
        check(NativeExpression.available(),"JNI library available");
        String frame="RXF1\tcloud\thide\tsun\tpresent\tsingular\tsingular";
        String recipe="RXR1\nseq\t3\nassociate\taction\tmetaphor\t8\nrealize\nassess\timagery=4\tanchors=1\n";
        String a=NativeExpression.compose(recipe,frame,NativeExpression.DEMO_VERSION);
        check(a.contains("The cloud swallows the sun."),"figurative candidate");
        check(a.equals(NativeExpression.compose(recipe,frame,NativeExpression.DEMO_VERSION)),"replay");
        String text=NativeExpression.compose("RXR1\nassess\tvariety=1\tbigrams=1\n","RXT1\nlight light light 🌟",NativeExpression.DEMO_VERSION);
        check(text.contains("🌟")&&text.contains("\"bigrams\":500"),"counted UTF-8 and metrics");
        try{NativeExpression.compose(recipe,frame,"wrong");throw new AssertionError("version mismatch accepted");}
        catch(IllegalArgumentException expected){}
        try{NativeExpression.compose("RXR1\ninvert\n","RXT1\ntext",NativeExpression.DEMO_VERSION);throw new AssertionError("text transform accepted");}
        catch(IllegalArgumentException expected){}
        byte[] lex="RXL1\tlocal-pack/1\nlexeme\tmoon\tmoon\tn\tmoons\t\t\tsky\t0\t800\n".getBytes(java.nio.charset.StandardCharsets.UTF_8);
        byte[] dict="MOON M UW1 N\nSOON S UW1 N\n".getBytes(java.nio.charset.StandardCharsets.UTF_8);
        NativeExpression.Pack pack=NativeExpression.openPack(lex,dict);
        try(pack){
            check(pack.version().equals("local-pack/1"),"local resource version");
            String rhyming=pack.compose("RXR1\nassess\trhyme:moon=1\n","RXT1\nsoon",pack.version());
            check(rhyming.contains("\"rhyme:moon\":1000"),"local pronunciation resources");
        }
        try{pack.compose(recipe,frame,pack.version());throw new AssertionError("closed pack used");}
        catch(IllegalStateException expected){}
        System.out.println("Expression JNI checks passed");
    }
}
