package com.wds.sixstars.contextoverlay;

import android.content.Context;

/** Translation capability facade. FastestComputeRouter resolves the paired Axon or executes the on-device provider. */
public final class TranslationRuntime {
    private static volatile TranslationProvider.Factory factory = FastestComputeRouter::get;
    private TranslationRuntime() { }

    public static void useProvider(TranslationProvider.Factory providerFactory) {
        if (providerFactory == null) throw new IllegalArgumentException("Provider factory is required");
        factory = providerFactory;
    }

    public static String transportStatus() {
        return FastestComputeRouter.status();
    }

    /** Service-owned connection survives leaving X, not disabling permission. */
    public static void startCompute(Context context){FastestComputeRouter.get(context).startBackground();}
    public static void stopCompute(Context context){FastestComputeRouter.get(context).stopBackground();}
    public static void disconnect() {
        PersistentMobileTranslationSocket.instance().disconnect();
        FastestComputeRouter.invalidate();
    }

    public static TranslationProvider provider(Context context) {
        return factory.create(context.getApplicationContext());
    }
}
