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
    private static final boolean AVAILABLE;
    private static final Semaphore ADMISSION=new Semaphore(1);
    static{
        boolean ok=false;
        try{System.loadLibrary("roots_expression_runtime");ok=nAbi()==1;}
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
            byte[] reply=nCompose(encode(recipe,32768),encode(frame,4096),encode(version,512));
            if(reply==null||reply.length==0)throw new IllegalStateException("Expression provider unavailable.");
            switch(reply[0]){
                case 0:break;
                case 1:throw new IllegalArgumentException("Invalid recipe, input or resource version.");
                case 2:throw new IllegalStateException("Expression execution budget exceeded or execution failed.");
                default:throw new IllegalStateException("Expression resource unavailable.");
            }
            if(reply.length==1||reply.length>65539)throw new IllegalStateException("Invalid expression response.");
            try{return StandardCharsets.UTF_8.newDecoder().onMalformedInput(CodingErrorAction.REPORT)
                .onUnmappableCharacter(CodingErrorAction.REPORT).decode(ByteBuffer.wrap(reply,1,reply.length-1)).toString();}
            catch(CharacterCodingException e){throw new IllegalStateException("Invalid expression response encoding.",e);}
        }finally{ADMISSION.release();}
    }
    private static native int nAbi();
    private static native byte[] nCompose(byte[] recipe,byte[] frame,byte[] version);
}
