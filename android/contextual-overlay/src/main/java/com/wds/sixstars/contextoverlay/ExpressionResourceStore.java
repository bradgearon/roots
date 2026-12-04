package com.wds.sixstars.contextoverlay;

import android.content.Context;
import android.net.Uri;
import android.util.AtomicFile;
import com.wds.sixstars.contextoverlay.expression.NativeExpression;
import com.wds.sixstars.contextoverlay.expression.ExperimentVocabulary;
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.util.List;

/** Operator-selected resources are retained only in app-private storage.
 * The parsed native pack is reused for local requests and never sent to a peer. */
final class ExpressionResourceStore {
    private static final int MAGIC=0x52585031; // RXP1
    private static NativeExpression.Pack cached;
    private static boolean loaded;
    private static ExperimentVocabulary experimentVocabulary;
    private static final java.security.SecureRandom EXPERIMENT_RANDOM=new java.security.SecureRandom();
    private ExpressionResourceStore(){}
    private static AtomicFile file(Context app){
        return new AtomicFile(new File(app.getFilesDir(),"roots-expression-pack.bin"));
    }
    private static void ensureLoaded(Context app)throws IOException{
        if(loaded)return;
        AtomicFile storage=file(app);
        try(DataInputStream in=new DataInputStream(new BufferedInputStream(storage.openRead()))){
            if(in.readInt()!=MAGIC)throw new IOException("Invalid saved expression resource.");
            int n=in.readInt(),p=in.readInt();
            if(n<=0||n>NativeExpression.MAX_LEXICON_BYTES||p<0||p>NativeExpression.MAX_PRONUNCIATION_BYTES)
                throw new IOException("Invalid saved resource size.");
            byte[] lex=new byte[n],dict=p==0?null:new byte[p];
            in.readFully(lex);if(dict!=null)in.readFully(dict);
            if(in.read()!=-1)throw new IOException("Invalid trailing resource data.");
            cached=NativeExpression.openPack(lex,dict);loaded=true;
        }catch(FileNotFoundException e){
            if(storage.getBaseFile().exists())throw e;
            // The normal APK includes a real WordNet/CMUdict pack. A missing
            // asset is permitted only for explicitly model-free developer builds.
            try(InputStream lex=app.getAssets().open("expression/lexicon.tsv");
                InputStream dict=app.getAssets().open("expression/cmudict.dict")){
                cached=NativeExpression.openPack(readBounded(lex,NativeExpression.MAX_LEXICON_BYTES),
                    readBounded(dict,NativeExpression.MAX_PRONUNCIATION_BYTES));
                loaded=true;
            }catch(FileNotFoundException missing){
                loaded=true;
            }
        }
    }
    static synchronized String version(Context app)throws IOException{
        ensureLoaded(app);return cached==null?NativeExpression.DEMO_VERSION:cached.version();
    }
    static synchronized String compose(Context app,String recipe,String input,String version)throws IOException{
        ensureLoaded(app);
        return cached==null?NativeExpression.compose(recipe,input,version):cached.compose(recipe,input,version);
    }
    static synchronized String experimentWords(Context app,String expectedVersion)throws IOException{
        ensureLoaded(app);
        if(cached==null)throw new IOException("Install the WordNet resource pack or import a dictionary to generate experiment words.");
        if(!cached.version().equals(expectedVersion))
            throw new IOException("Select the same dictionary version on this device and the execution worker.");
        if(experimentVocabulary==null){
            byte[] data;
            AtomicFile storage=file(app);
            try(DataInputStream in=new DataInputStream(new BufferedInputStream(storage.openRead()))){
                if(in.readInt()!=MAGIC)throw new IOException("Invalid saved expression resource.");
                int n=in.readInt(),p=in.readInt();
                if(n<=0||n>NativeExpression.MAX_LEXICON_BYTES||p<0||p>NativeExpression.MAX_PRONUNCIATION_BYTES)
                    throw new IOException("Invalid saved resource size.");
                data=new byte[n];in.readFully(data);
            }catch(FileNotFoundException missing){
                if(storage.getBaseFile().exists())throw missing;
                try(InputStream lex=app.getAssets().open("expression/lexicon.tsv")){
                    data=readBounded(lex,NativeExpression.MAX_LEXICON_BYTES);
                }
            }
            ExperimentVocabulary vocabulary=ExperimentVocabulary.fromLexicon(data);
            if(!vocabulary.version().equals(cached.version()))
                throw new IOException("The dictionary changed. Reload the local resource.");
            experimentVocabulary=vocabulary;
        }
        return experimentVocabulary.sample(12,EXPERIMENT_RANDOM);
    }
    private static byte[] read(Context app,Uri uri)throws IOException{
        try(InputStream in=app.getContentResolver().openInputStream(uri)){
            if(in==null)throw new IOException("Cannot open selected resource.");
            return readBounded(in,NativeExpression.MAX_LEXICON_BYTES);
        }
    }
    private static byte[] readBounded(InputStream in,int limit)throws IOException{
        ByteArrayOutputStream out=new ByteArrayOutputStream();
        byte[] buf=new byte[8192];int n;
        while((n=in.read(buf))!=-1){
            if(n==0)continue;
            if(Thread.currentThread().isInterrupted())throw new InterruptedIOException();
            if(n>limit-out.size())throw new IOException("Selected resource exceeds its byte limit.");
            out.write(buf,0,n);
        }
        return out.toByteArray();
    }
    private static boolean isLexicon(byte[] data){
        byte[] prefix="RXL1\t".getBytes(StandardCharsets.US_ASCII);
        if(data.length<prefix.length)return false;
        for(int i=0;i<prefix.length;i++)if(data[i]!=prefix[i])return false;
        return true;
    }
    static synchronized String install(Context app,List<Uri> uris)throws IOException{
        if(uris.isEmpty()||uris.size()>2)throw new IllegalArgumentException("Select one RXL1 lexicon and optionally one CMUdict file.");
        byte[] lex=null,dict=null;
        for(Uri uri:uris){
            byte[] data=read(app,uri);
            if(isLexicon(data)){
                if(lex!=null)throw new IllegalArgumentException("Select only one lexicon.");lex=data;
            }else{
                if(dict!=null||data.length==0||data.length>NativeExpression.MAX_PRONUNCIATION_BYTES)
                    throw new IllegalArgumentException("Select at most one pronunciation file up to 8 MiB.");
                dict=data;
            }
        }
        if(lex==null)throw new IllegalArgumentException("An RXL1 lexicon is required.");
        NativeExpression.Pack next=NativeExpression.openPack(lex,dict);
        boolean installed=false;
        try{
            AtomicFile storage=file(app);FileOutputStream stream=null;
            try{
                stream=storage.startWrite();
                DataOutputStream out=new DataOutputStream(stream);
                out.writeInt(MAGIC);out.writeInt(lex.length);out.writeInt(dict==null?0:dict.length);
                out.write(lex);if(dict!=null)out.write(dict);out.flush();
                storage.finishWrite(stream);stream=null;
            }finally{if(stream!=null)storage.failWrite(stream);}
            if(cached!=null)cached.close();cached=next;experimentVocabulary=null;loaded=true;installed=true;
            return next.version();
        }finally{if(!installed)next.close();}
    }
    static synchronized void reset(Context app)throws IOException{
        AtomicFile storage=file(app);storage.delete();
        if(storage.getBaseFile().exists())throw new IOException("Could not remove the local resource.");
        if(cached!=null)cached.close();cached=null;experimentVocabulary=null;loaded=false;
    }
}
