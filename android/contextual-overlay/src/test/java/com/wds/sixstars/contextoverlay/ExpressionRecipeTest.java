package com.wds.sixstars.contextoverlay;

import com.wds.sixstars.contextoverlay.expression.ExpressionRecipes;
import com.wds.sixstars.contextoverlay.expression.NativeExpression;
import java.util.Map;
import org.junit.Test;
import static org.junit.Assert.*;

public final class ExpressionRecipeTest {
    @Test public void frameAndText(){
        assertEquals("RXF1\tcloud\thide\tsun\tpast\tplural\tsingular",
            ExpressionRecipes.frame("cloud","hide","sun",true,true,false));
        assertEquals("RXT1\nExisting writing.",ExpressionRecipes.text("Existing writing."));
        NativeExpression.validate(ExpressionRecipes.ASSESS,"RXT1\nExisting writing.",NativeExpression.DEMO_VERSION);
    }
    @Test(expected=IllegalArgumentException.class) public void rejectControlInConcept(){
        ExpressionRecipes.frame("cloud\nx","hide","sun",false,false,false);
    }
    @Test(expected=IllegalArgumentException.class) public void rejectOversizedText(){
        ExpressionRecipes.text("a".repeat(2049));
    }
    @Test public void learnsOnlyFromExplicitComparison(){
        String updated=ExpressionRecipes.prefer(ExpressionRecipes.POETRY,
            Map.of("imagery",900,"anchors",100),Map.of("imagery",100,"anchors",900),1);
        assertTrue(updated.contains("imagery=5\tanchors=1"));
        assertTrue(updated.contains("RXR1\nseq\t3"));
    }
}
