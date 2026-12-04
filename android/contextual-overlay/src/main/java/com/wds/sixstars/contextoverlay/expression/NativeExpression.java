package com.wds.sixstars.contextoverlay.expression;

import java.nio.ByteBuffer;
import java.nio.CharBuffer;
import java.nio.charset.CharacterCodingException;
import java.nio.charset.CodingErrorAction;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.Semaphore;

/** Shared native expression runtime; no Android SDK dependency for host JVM tests. */
public final class NativeExpression {
    private NativeExpression(){}
    public static final String DEMO_VERSION="roots-demo-en/1";
    public static final String ENGLISH_VERSION="roots-wordnet30-cmudict/1";
    private static final boolean AVAILABLE;
    private static final Semaphore ADMISSION=new Semaphore(1);
    public static final int MAX_LEXICON_BYTES=32*1024*1024,MAX_PRONUNCIATION_BYTES=8*1024*1024;
    static{
        boolean ok=false;
        try{System.loadLibrary("roots_expression_runtime");ok=nAbi()==3;}
        catch(LinkageError|RuntimeException ignored){}
        AVAILABLE=ok;
    }
    public static boolean available(){return AVAILABLE;}
    private static byte[] encode(String text,int max){
        if(text==null||text.isEmpty()||text.length()>max||text.indexOf('\0')>=0)
            throw new IllegalArgumentException("Invalid expression input.");
        try{
            ByteBuffer b=StandardCharsets.UTF_8.newEncoder().onMalformedInput(CodingErrorAction.REPORT)
                .onUnmappableCharacter(CodingErrorAction.REPORT).encode(CharBuffer.wrap(text));
            if(b.remaining()>max)throw new IllegalArgumentException("Expression input exceeds byte limit.");
            byte[] out=new byte[b.remaining()];b.get(out);return out;
        }catch(CharacterCodingException e){throw new IllegalArgumentException("Invalid Unicode.",e);}
    }
    public static void validate(String recipe,String frame,String version){
        if(recipe==null||!recipe.startsWith("RXR1\n")||frame==null||
            !(frame.startsWith("RXF1\t")||frame.startsWith("RXT1\n"))||
            version==null||version.codePoints().anyMatch(Character::isISOControl))
            throw new IllegalArgumentException("Expected RXR1 recipe, RXF1 frame or RXT1 text and resource version.");
        encode(recipe,32768);encode(frame,4096);encode(version,512);
    }
    public static String compose(String recipe,String frame,String version){
        validate(recipe,frame,version);
        if(!AVAILABLE)throw new IllegalStateException("Native Expression is not included in this build.");
        if(!ADMISSION.tryAcquire())throw new IllegalStateException("Expression worker is busy.");
        try{
            return decodeReply(nCompose(encode(recipe,32768),encode(frame,4096),encode(version,512)));
        }finally{ADMISSION.release();}
    }
    private static String decodeReply(byte[] reply){
            if(reply==null||reply.length==0)throw new IllegalStateException("Expression provider unavailable.");
            switch(reply[0]){
                case 0:break;
                case 1:throw new IllegalArgumentException("Invalid recipe, input or resource version.");
                case 2:throw new IllegalStateException("Expression execution budget exceeded or execution failed.");
                case 4:throw new IllegalArgumentException("Subject not found in the selected dictionary. Enter a base-form English noun.");
                case 5:throw new IllegalArgumentException("Action not found in the selected dictionary. Enter a base-form English verb.");
                case 6:throw new IllegalArgumentException("Object not found in the selected dictionary. Enter a base-form English noun.");
                default:throw new IllegalStateException("Expression resource unavailable.");
            }
            if(reply.length==1||reply.length>65539)throw new IllegalStateException("Invalid expression response.");
            try{return StandardCharsets.UTF_8.newDecoder().onMalformedInput(CodingErrorAction.REPORT)
                .onUnmappableCharacter(CodingErrorAction.REPORT).decode(ByteBuffer.wrap(reply,1,reply.length-1)).toString();}
            catch(CharacterCodingException e){throw new IllegalStateException("Invalid expression response encoding.",e);}
    }
    public static String packVersion(byte[] lexicon){
        if(lexicon==null||lexicon.length<6||lexicon.length>MAX_LEXICON_BYTES)
            throw new IllegalArgumentException("Invalid lexicon size.");
        int end=0;while(end<lexicon.length&&end<520&&lexicon[end]!='\n')end++;
        if(end==0||end>=520||end==lexicon.length)throw new IllegalArgumentException("Missing RXL1 header.");
        int count=end;if(lexicon[count-1]=='\r')count--;
        String header;
        try{header=StandardCharsets.UTF_8.newDecoder().onMalformedInput(CodingErrorAction.REPORT)
            .onUnmappableCharacter(CodingErrorAction.REPORT).decode(ByteBuffer.wrap(lexicon,0,count)).toString();}
        catch(CharacterCodingException e){throw new IllegalArgumentException("Invalid lexicon header.",e);}
        if(!header.startsWith("RXL1\t"))throw new IllegalArgumentException("Expected RXL1 lexicon.");
        String version=header.substring(5);
        if(version.isBlank()||version.equals(DEMO_VERSION)||version.codePoints().anyMatch(Character::isISOControl))
            throw new IllegalArgumentException("Assign a unique resource version.");
        encode(version,512);return version;
    }
    /** A reusable immutable resource pack. Close only after active calls complete. */
    public static final class Pack implements AutoCloseable {
        private long handle;
        private final String version;
        private Pack(long handle,String version){this.handle=handle;this.version=version;}
        public String version(){return version;}
        public synchronized String compose(String recipe,String frame,String expectedVersion){
            validate(recipe,frame,expectedVersion);
            if(handle==0)throw new IllegalStateException("Expression pack is closed.");
            if(!version.equals(expectedVersion))throw new IllegalArgumentException("Selected resource version does not match this pack.");
            if(!ADMISSION.tryAcquire())throw new IllegalStateException("Expression worker is busy.");
            try{return decodeReply(nComposePack(handle,encode(recipe,32768),encode(frame,4096),encode(expectedVersion,512)));}
            finally{ADMISSION.release();}
        }
        @Override public synchronized void close(){if(handle!=0){nClosePack(handle);handle=0;}}
    }
    public static Pack openPack(byte[] lexicon,byte[] pronunciation){
        String version=packVersion(lexicon);
        if(!AVAILABLE)throw new IllegalStateException("Native Expression is not included in this build.");
        if(pronunciation!=null&&(pronunciation.length==0||pronunciation.length>MAX_PRONUNCIATION_BYTES))
            throw new IllegalArgumentException("Invalid pronunciation resource size.");
        if(!ADMISSION.tryAcquire())throw new IllegalStateException("Expression worker is busy.");
        try{
            long handle=nOpenPack(lexicon,pronunciation);
            if(handle==0)throw new IllegalArgumentException("Resource pack could not be opened. Check RXL1/CMUdict format and limits.");
            return new Pack(handle,version);
        }finally{ADMISSION.release();}
    }
    private static native long nOpenPack(byte[] lexicon,byte[] pronunciation);
    private static native void nClosePack(long handle);
    private static native byte[] nComposePack(long handle,byte[] recipe,byte[] frame,byte[] version);
    private static native int nAbi();
    private static native byte[] nCompose(byte[] recipe,byte[] frame,byte[] version);
}
