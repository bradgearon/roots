package com.wds.sixstars.contextoverlay;

import com.wds.sixstars.contextoverlay.expression.ExpressionRecipes;
import com.wds.sixstars.contextoverlay.expression.NativeExpression;
import java.util.Map;
import org.junit.Test;
import static org.junit.Assert.*;

public final class ExpressionRecipeTest {
    @Test public void experimentWordsComeFromDictionary()throws Exception{
        String fixture="RXL1\tfixture-en/1\n"+
            "lexeme\tn1\tcloud\tn\tclouds\t\t\tsky\t0\t0\n"+
            "lexeme\tn2\tstar\tn\tstars\t\t\tsky\t0\t0\n"+
            "lexeme\tv1\tcarry\tv\t\tcarries\tcarried\tmovement\t0\t0\n"+
            "lexeme\tv2\thide\tv\t\thides\thid\tmovement\t0\t0\n"+
            "lexeme\tn3\tcloud\tn\tclouds\t\t\tsky\t0\t0\n"+
            "lexeme\tn4\tice cream\tn\t\t\t\tfood\t0\t0\n";
        var vocabulary=com.wds.sixstars.contextoverlay.expression.ExperimentVocabulary.fromLexicon(
            fixture.getBytes(java.nio.charset.StandardCharsets.UTF_8));
        assertEquals(2,vocabulary.nounCount());assertEquals(2,vocabulary.verbCount());
        String words=vocabulary.sample(12,new java.security.SecureRandom());
        assertEquals(4,words.split(" ").length);
        assertEquals(java.util.Set.of("cloud","star","carry","hide"),
            new java.util.HashSet<>(java.util.List.of(words.split(" "))));
    }
    @Test public void experimentWordsHandleOverlappingPartsOfSpeech()throws Exception{
        String fixture="RXL1\tfixture-en/1\n"+
            "lexeme\tn1\tlight\tn\tlights\t\t\tsky\t0\t0\n"+
            "lexeme\tn2\tcloud\tn\tclouds\t\t\tsky\t0\t0\n"+
            "lexeme\tv1\tlight\tv\t\tlights\tlit\tlight\t0\t0\n";
        var vocabulary=com.wds.sixstars.contextoverlay.expression.ExperimentVocabulary.fromLexicon(
            fixture.getBytes(java.nio.charset.StandardCharsets.UTF_8));
        for(int i=0;i<20;i++)assertEquals(java.util.Set.of("light","cloud"),
            new java.util.HashSet<>(java.util.List.of(vocabulary.sample(12,new java.security.SecureRandom()).split(" "))));
    }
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
    @Test public void versionedResourceHeader(){
        byte[] pack="RXL1\tlocal-en/1\r\nlexeme\tmoon\tmoon\tn\tmoons\t\t\tsky\t0\t800\n"
            .getBytes(java.nio.charset.StandardCharsets.UTF_8);
        assertEquals("local-en/1",NativeExpression.packVersion(pack));
    }
    @Test(expected=IllegalArgumentException.class) public void builtinResourceVersionReserved(){
        NativeExpression.packVersion("RXL1\troots-demo-en/1\n".getBytes(java.nio.charset.StandardCharsets.UTF_8));
    }
    @Test public void explorationChangesOnlySelection(){
        String first=ExpressionRecipes.WORDNET;
        String next=ExpressionRecipes.nextVariation(first);
        assertEquals(first.replace("explore\t4\t0\n","explore\t4\t1\n"),next);
        assertTrue(ExpressionRecipes.nextVariation(next).endsWith("explore\t4\t2\n"));
        assertTrue(ExpressionRecipes.nextVariation(ExpressionRecipes.LITERAL).endsWith("explore\t4\t1\n"));
    }
    @Test public void fiveCreativeBranchesUseDifferentElements(){
        String first=ExpressionRecipes.tweetOriginals(0),next=ExpressionRecipes.tweetOriginals(1);
        assertTrue(first.startsWith("RXR1\nseq\t2\nroots\nbranch\t5\n"));
        for(String style:new String[]{"metaphor","personification","contrast","aphorism","wit"})
            assertTrue(first.contains("express\t"+style+"\t0\n"));
        assertTrue(first.contains("grow\tsubject\tassociated\t3\t0\n"));
        assertTrue(first.contains("grow\tverb\tsynonym\t4\t0\n"));
        assertTrue(first.contains("creative_sound=4"));
        assertNotEquals(first,next);
        assertTrue(next.contains("express\twit\t1\n"));
    }
    @Test public void learnsOnlyFromExplicitComparison(){
        String updated=ExpressionRecipes.prefer(ExpressionRecipes.POETRY,
            Map.of("imagery",900,"anchors",100),Map.of("imagery",100,"anchors",900),1);
        assertTrue(updated.contains("imagery=5\tanchors=1"));
        assertTrue(updated.contains("RXR1\nseq\t3"));
    }
}
