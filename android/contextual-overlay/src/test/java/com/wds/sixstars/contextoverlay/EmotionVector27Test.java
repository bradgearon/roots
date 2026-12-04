package com.wds.sixstars.contextoverlay;

import org.junit.Test;
import static org.junit.Assert.*;
import java.util.Arrays;
import java.util.List;

public final class EmotionVector27Test {
    private static String vector(int... values){
        String[] fields=new String[28];Arrays.fill(fields,"0");
        for(int i=0;i<values.length;i++)fields[i]=Integer.toString(values[i]);
        fields[27]="78";return String.join(";",fields);
    }
    @Test public void parsesAndRanksWithIndependentOverall(){
        EmotionVector27 v=EmotionVector27.parse(vector(72,5,10,0,0,0,0,0,85,40));
        assertEquals(List.of("Inspiration","Amusement","Contemplation"),v.top());
        assertEquals("7.8/10",v.overall());
        assertEquals("7.8/10 · Inspiration · Amusement · Contemplation",v.summary());
    }
    @Test public void tiesAreCanonicalAndAbsentEmotionsAreNotInvented(){
        assertEquals(List.of("Amusement","Delight"),EmotionVector27.parse(vector(50,50)).top());
        assertTrue(EmotionVector27.parse(vector()).top().isEmpty());
    }
    @Test public void invalidLengthsAndOutOfRangeNeverBecomeFakeRatings(){
        String good=vector(70);
        for(String bad:List.of("","[ "+good+" ]",good+";0",good.substring(0,good.lastIndexOf(';')),
                "101"+good.substring(2),"-1"+good.substring(2),"1.0"+good.substring(2),
                "xx"+good.substring(2)," 7"+good.substring(2,good.length()-1)+"x")){
            try{EmotionVector27.parse(bad);fail("Accepted invalid vector "+bad);}
            catch(IllegalArgumentException expected){}
        }
    }
}
