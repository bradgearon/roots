package com.wds.sixstars.contextoverlay;
import org.junit.Test;
import static org.junit.Assert.*;

public class XTweetOriginalsInputTest {
    @Test public void allLanguagesUseSameActionButNeedEnglishRoots(){
        assertFalse(XTweetOriginals.needsEnglish("The ocean carries light.",""));
        assertTrue(XTweetOriginals.needsEnglish("海が光を運ぶ",""));
        assertTrue(XTweetOriginals.needsEnglish("La mer porte la lumière.","fr"));
        assertFalse(XTweetOriginals.needsEnglish("The ocean carries light.","en"));
    }
    @Test public void excerptsDoNotSplitSurrogates(){
        assertEquals("abc",XTweetOriginals.excerpt("abc🌊d",6,99));
        assertEquals("abc🌊",XTweetOriginals.excerpt("abc🌊d",7,99));
    }
}
