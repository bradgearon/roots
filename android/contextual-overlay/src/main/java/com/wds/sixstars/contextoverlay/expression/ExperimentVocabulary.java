package com.wds.sixstars.contextoverlay.expression;

import java.io.BufferedReader;
import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.security.SecureRandom;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;

/** Runtime vocabulary index of the installed linguistic resource.
 * Cryptographic randomness selects words; no authored vocabulary, pairings,
 * themes or generated sentence are part of this sampler. */
public final class ExperimentVocabulary {
    private final String[] nouns,verbs;
    private final String version;
    private ExperimentVocabulary(String version,Set<String> nouns,Set<String> verbs){
        this.version=version;
        this.nouns=nouns.toArray(new String[0]);this.verbs=verbs.toArray(new String[0]);
    }
    public String version(){return version;}
    public int nounCount(){return nouns.length;}
    public int verbCount(){return verbs.length;}
    public static ExperimentVocabulary fromLexicon(byte[] data)throws IOException{
        String version=NativeExpression.packVersion(data);
        Set<String> nouns=new LinkedHashSet<>(),verbs=new LinkedHashSet<>();
        try(BufferedReader reader=new BufferedReader(new InputStreamReader(
                new ByteArrayInputStream(data),StandardCharsets.UTF_8))){
            reader.readLine();String line;
            while((line=reader.readLine())!=null){
                if(Thread.currentThread().isInterrupted())throw new java.io.InterruptedIOException();
                if(!line.startsWith("lexeme\t"))continue;
                // RXL1: lexeme, ID, lemma, POS, inflections, metadata.
                int idEnd=line.indexOf('\t',7);
                int lemmaEnd=idEnd<0?-1:line.indexOf('\t',idEnd+1);
                int posEnd=lemmaEnd<0?-1:line.indexOf('\t',lemmaEnd+1);
                if(idEnd<0||lemmaEnd<0||posEnd<0)throw new IOException("Malformed dictionary lexeme.");
                String lemma=line.substring(idEnd+1,lemmaEnd).toLowerCase(Locale.ROOT);
                // Native root extraction supports single ASCII words only.
                // Do not invent splits of multiword lemmas.
                if(lemma.length()<2||lemma.length()>30||
                    !lemma.chars().allMatch(c->c>='a'&&c<='z'))continue;
                String pos=line.substring(lemmaEnd+1,posEnd);
                if(pos.equals("n"))nouns.add(lemma);
                else if(pos.equals("v"))verbs.add(lemma);
            }
        }
        if(nouns.isEmpty()||verbs.isEmpty())
            throw new IOException("The dictionary must contain single-word noun and verb lemmas.");
        return new ExperimentVocabulary(version,nouns,verbs);
    }
    private static int draw(String[] pool,int count,SecureRandom random,Set<String> chosen){
        // Partial Fisher-Yates: unbiased bounded draws without replacement.
        // Only a small prefix is drawn from the full dictionary.
        String[] available=pool.clone();int added=0;
        for(int remaining=available.length;remaining>0&&added<count;remaining--){
            int index=random.nextInt(remaining);String word=available[index];
            available[index]=available[remaining-1];
            if(chosen.add(word))added++;
        }
        return added;
    }
    public String sample(int perRole,SecureRandom random){
        if(perRole<1||perRole>16||random==null)throw new IllegalArgumentException("Invalid experiment sample size.");
        // Reserve one noun so a small dictionary with overlapping POS
        // spellings cannot have all its nouns consumed by the verb draw.
        String first=nouns[random.nextInt(nouns.length)];
        if(verbs.length==1&&verbs[0].equals(first)){
            Set<String> excluded=new LinkedHashSet<>();excluded.add(first);
            if(draw(nouns,1,random,excluded)==0)
                throw new IllegalArgumentException("The dictionary needs distinct noun and verb words.");
            first=new ArrayList<>(excluded).get(1);
        }
        Set<String> chosen=new LinkedHashSet<>();chosen.add(first);
        if(draw(verbs,perRole,random,chosen)==0)
            throw new IllegalArgumentException("No distinct verb is available.");
        draw(nouns,perRole-1,random,chosen);
        List<String> words=new ArrayList<>(chosen);
        Collections.shuffle(words,random);
        return String.join(" ",words);
    }
}
