package com.wds.sixstars.contextoverlay;

/** Embedded native Roots RAX translation. Independent of the legacy brain ABI. */
final class RootsRaxTranslationNative {
    static { System.loadLibrary("roots_rax_translation"); }
    private RootsRaxTranslationNative() {}
    static void ensure() {}
    static native String revision();
    static native boolean vulkanBuilt();
    static native String accelerationInfo();
    static native void load(String path,String privateCacheDirectory,boolean automatic,int threads);
    static native void unload();
    interface BatchListener {
        void onPrefix(int index,byte[] prefix);
        void onComplete(int index,byte[] result,long[] stats);
        void onError(int index,String message);
    }
    static native void generateBatch(byte[][] prompts,BatchListener listener);
    static native byte[] generateStreaming(byte[] prompt,long[] stats,LocalPLaMoTranslationProvider.PrefixListener listener);
}
