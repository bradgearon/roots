package com.wds.sixstars.contextoverlay;

import android.content.Context;
import java.util.concurrent.RejectedExecutionException;

/** In-process capability endpoint of the phone's compute Axon.
 * No LAN address, socket, or second inference queue is necessary for local
 * work. Retain the native provider's model lifecycle and bounded GPU/CPU lane. */
final class LocalComputeAxon {
    static final String ADDRESS="root://local/axon/compute";
    private final TranslationProvider translation;
    LocalComputeAxon(Context context){translation=new LocalPLaMoTranslationProvider(context);}
    void translate(String text,String source,String target,TranslationProvider.Result result){
        translation.translate(text,source,target,result);
    }
    static void submitIntelligence(Runnable operation,Runnable rejected){
        try{LocalPLaMoTranslationProvider.WORK.execute(operation);}
        catch(RejectedExecutionException e){rejected.run();}
    }
}
