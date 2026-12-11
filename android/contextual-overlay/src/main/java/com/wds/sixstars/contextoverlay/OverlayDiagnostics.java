package com.wds.sixstars.contextoverlay;

import android.content.Context;
import android.content.SharedPreferences;
import android.text.format.DateFormat;

import java.util.Date;

/**
 * Non-sensitive on-device diagnostics for the optional X accessibility reader.
 * Stores only aggregate counts/status. Never persists tweet text, identifiers,
 * translation requests, or screen coordinates.
 */
public final class OverlayDiagnostics {
    private static final String FILE = "contextual_overlay_diagnostics";
    private static final String KEY_TIME = "last_scan_time";
    private static final String KEY_PHASE = "last_scan_phase";
    private static final String KEY_X_TIME = "last_x_scan_time";
    private static final String KEY_NODES = "visited_node_count";
    private static final String KEY_TEXT = "text_node_count";
    private static final String KEY_MATCHES = "candidate_count";
    private static final String KEY_BADGES = "visible_badge_count";
    private static final String KEY_ERROR = "overlay_error";
    private static final String KEY_AUTO_MODE = "auto_mode";
    private static final String KEY_AUTO_ELIGIBLE = "auto_eligible_count";
    private static final String KEY_AUTO_PLACEABLE = "auto_placeable_count";
    private static final String KEY_AUTO_RENDERED = "auto_rendered_count";
    private static final String KEY_AVATAR_NODES = "last_avatar_nodes";
    private static final String KEY_AUTHOR_SAMPLES = "last_author_samples";
    private static final String KEY_AUTHOR_MATCHES = "last_author_matches";
    private static final String KEY_CLIPPED_NAMES = "last_clipped_names";

    private static final String KEY_EXPRESSION_ENABLED="expression_enabled";
    private static final String KEY_EXPRESSION_BODIES="expression_bodies";
    private static final String KEY_EXPRESSION_MARKERS="expression_markers";
    private static final String KEY_EXPRESSION_ERROR="expression_window_error";
    private OverlayDiagnostics() { }
    private static final long SAMPLE_MS=2000L;
    private static long lastScan=-SAMPLE_MS,lastAuto=-SAMPLE_MS,lastAuthor=-SAMPLE_MS,lastExpression=-SAMPLE_MS;
    private static String lastPhase="";
    private static boolean lastExpressionEnabled,lastAutoEnabled;
    private static synchronized boolean due(int lane,String phase,boolean enabled){
        long now=android.os.SystemClock.uptimeMillis();
        switch(lane){
            case 0:
                if(phase.equals(lastPhase)&&now-lastScan<SAMPLE_MS)return false;
                lastPhase=phase;lastScan=now;return true;
            case 1:
                if(enabled==lastAutoEnabled&&now-lastAuto<SAMPLE_MS)return false;
                lastAutoEnabled=enabled;lastAuto=now;return true;
            case 2:
                if(now-lastAuthor<SAMPLE_MS)return false;
                lastAuthor=now;return true;
            default:
                if(enabled==lastExpressionEnabled&&now-lastExpression<SAMPLE_MS)return false;
                lastExpressionEnabled=enabled;lastExpression=now;return true;
        }
    }

    static void recordExpression(Context context,boolean enabled,int bodies,int markers,String error){
        if(!due(3,"",enabled))return;
        context.getApplicationContext().getSharedPreferences(FILE,Context.MODE_PRIVATE).edit()
            .putBoolean(KEY_EXPRESSION_ENABLED,enabled)
            .putInt(KEY_EXPRESSION_BODIES,Math.max(0,bodies))
            .putInt(KEY_EXPRESSION_MARKERS,Math.max(0,markers))
            .putString(KEY_EXPRESSION_ERROR,error==null?"":error).apply();
    }

    public static void record(Context context, String phase, int nodes, int text, int candidates,
                              int badges, String error) {
        if(!due(0,phase==null?"":phase.startsWith("X active;")?"X active":phase,false))return;
        SharedPreferences prefs = context.getApplicationContext()
                .getSharedPreferences(FILE, Context.MODE_PRIVATE);
        SharedPreferences.Editor editor = prefs.edit()
                .putLong(KEY_TIME, System.currentTimeMillis())
                .putString(KEY_PHASE, phase);
        // Preserve the latest X scan when the user opens Roots settings:
        // leaving X necessarily generates an "Outside X" accessibility event.
        if (phase != null && phase.startsWith("X active;")) {
            editor.putLong(KEY_X_TIME, System.currentTimeMillis())
                    .putInt(KEY_NODES, Math.max(0, nodes))
                    .putInt(KEY_TEXT, Math.max(0, text))
                    .putInt(KEY_MATCHES, Math.max(0, candidates))
                    .putInt(KEY_BADGES, Math.max(0, badges))
                    .putString(KEY_ERROR, error == null ? "" : error);
        }
        editor.apply();
    }

    /**
     * Only aggregate stage counters for the most recent foreground X scan.
     * No post text, content hashes, URLs, token values or coordinates are stored.
     */
    public static void recordAuto(Context context, boolean autoMode, int eligible,
                                  int placeable, int rendered) {
        if(!due(1,"",autoMode))return;
        context.getApplicationContext()
                .getSharedPreferences(FILE, Context.MODE_PRIVATE)
                .edit()
                .putBoolean(KEY_AUTO_MODE, autoMode)
                .putInt(KEY_AUTO_ELIGIBLE, Math.max(0, eligible))
                .putInt(KEY_AUTO_PLACEABLE, Math.max(0, placeable))
                .putInt(KEY_AUTO_RENDERED, Math.max(0, rendered))
                .apply();
    }

    /** Stage counts only; never store account names or tweet content. */
    public static void recordAuthorCounts(Context context,
            int avatars, int samples, int matches, int clipped) {
        if(!due(2,"",false))return;
        context.getApplicationContext()
                .getSharedPreferences(FILE, Context.MODE_PRIVATE)
                .edit()
                .putInt(KEY_AVATAR_NODES, Math.max(0, avatars))
                .putInt(KEY_AUTHOR_SAMPLES, Math.max(0, samples))
                .putInt(KEY_AUTHOR_MATCHES, Math.max(0, matches))
                .putInt(KEY_CLIPPED_NAMES, Math.max(0, clipped))
                .apply();
    }

    public static String summary(Context context) {
        SharedPreferences p = context.getApplicationContext()
                .getSharedPreferences(FILE, Context.MODE_PRIVATE);
        long time = p.getLong(KEY_TIME, 0L);
        if (time == 0L) return context.getString(R.string.roots_ui_no_accessibility_scans);
        String when = DateFormat.format("HH:mm:ss", new Date(time)).toString();
        String message = context.getString(R.string.roots_ui_accessibility_last_event, when, RootsStatusText.fixed(context,p.getString(KEY_PHASE, "unknown")));
        long xTime = p.getLong(KEY_X_TIME, 0L);
        if (xTime == 0L) return message + "\n"+context.getString(R.string.roots_ui_no_x_scan);
        message += "\n"+context.getString(R.string.roots_ui_accessibility_scan_counts, DateFormat.format("HH:mm:ss", new Date(xTime)).toString(), p.getInt(KEY_NODES,0), p.getInt(KEY_TEXT,0), p.getInt(KEY_MATCHES,0), p.getInt(KEY_BADGES,0));
        if (p.getBoolean(KEY_AUTO_MODE, false)) {
            message += "\n"+context.getString(R.string.roots_ui_accessibility_auto_counts, p.getInt(KEY_AUTO_ELIGIBLE,0), p.getInt(KEY_AUTO_PLACEABLE,0), p.getInt(KEY_AUTO_RENDERED,0));
            message += "\n"+context.getString(R.string.roots_ui_accessibility_name_counts, p.getInt(KEY_AVATAR_NODES,0), p.getInt(KEY_AUTHOR_SAMPLES,0), p.getInt(KEY_AUTHOR_MATCHES,0), p.getInt(KEY_CLIPPED_NAMES,0));
        } else {
            message += "\n"+context.getString(R.string.roots_ui_accessibility_manual_scan);
        }
        if(p.contains(KEY_EXPRESSION_ENABLED)){
            message+="\nExpression: "+(p.getBoolean(KEY_EXPRESSION_ENABLED,false)?
                p.getInt(KEY_EXPRESSION_MARKERS,0)+" actions / "+p.getInt(KEY_EXPRESSION_BODIES,0)+" post bodies":"off");
            String expressionError=p.getString(KEY_EXPRESSION_ERROR,"");
            if(expressionError!=null&&!expressionError.isEmpty())message+=" · "+expressionError;
        }
        String error = p.getString(KEY_ERROR, "");
        return error == null || error.isEmpty() ? message : message + "\n"+context.getString(R.string.roots_ui_accessibility_overlay_error, error);
    }
}
