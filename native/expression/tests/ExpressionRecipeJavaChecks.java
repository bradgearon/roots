import com.wds.sixstars.contextoverlay.expression.ExpressionRecipes;
import java.util.Map;
public class ExpressionRecipeJavaChecks {
    public static void main(String[] args){
        if(!ExpressionRecipes.frame("cloud","hide","sun",false,false,false).equals("RXF1\tcloud\thide\tsun\tpresent\tsingular\tsingular"))throw new AssertionError("frame");
        String changed=ExpressionRecipes.prefer(ExpressionRecipes.POETRY,Map.of("imagery",900,"anchors",100),Map.of("imagery",100,"anchors",900),1);
        if(!changed.contains("imagery=5\tanchors=1"))throw new AssertionError("preference update");
        try{ExpressionRecipes.frame("cloud\nbad","hide","sun",false,false,false);throw new AssertionError("invalid frame accepted");}catch(IllegalArgumentException expected){}
        try{ExpressionRecipes.text(" ".repeat(2049));throw new AssertionError("invalid text accepted");}catch(IllegalArgumentException expected){}
        System.out.println("Expression recipe Java checks passed");
    }
}
