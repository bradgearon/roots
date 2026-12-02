package com.wds.sixstars.contextoverlay;

import android.content.Context;

/** Compatibility facade for callers using the old provider class name.
 * All requests now enter the paired/local compute Axon runtime. No HTTP or
 * independent translation connection can be opened by this facade. */
@Deprecated
public final class LanPLaMoTranslationProvider implements TranslationProvider {
    private final TranslationProvider axon;
    public LanPLaMoTranslationProvider(Context context){axon=FastestComputeRouter.get(context);}
    @Override public void translate(String text,String source,String target,Result callback){
        axon.translate(text,source,target,callback);
    }
    @Override public void translateChecked(String text,String source,String target,boolean name,boolean automatic,Result callback){
        axon.translateChecked(text,source,target,name,automatic,callback);
    }
}
