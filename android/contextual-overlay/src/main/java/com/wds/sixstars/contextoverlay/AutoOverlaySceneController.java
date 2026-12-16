package com.wds.sixstars.contextoverlay;

import android.accessibilityservice.AccessibilityService;
import android.content.Context;
import android.graphics.Paint;
import android.graphics.Rect;
import android.graphics.PixelFormat;
import android.os.Handler;
import android.os.Looper;
import android.os.SystemClock;
import android.text.Layout;
import android.text.StaticLayout;
import android.text.TextPaint;
import android.text.TextUtils;
import android.util.DisplayMetrics;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.View;
import android.view.WindowManager;
import android.widget.ImageView;
import android.widget.TextView;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * The only AUTO renderer and WindowManager owner. Accessibility snapshots,
 * measured scroll deltas and completed translations arrive as DATA; NONE of
 * those callbacks directly draws a view or performs WindowManager operations.
 *
 * Choreographer coalesces updates into a single vsync frame. All translated
 * text is drawn by ONE shared, touch-through Canvas surface. Each post has
 * one small, separately touchable DETAILS control below its avatar.
 *
 * The translated text preserves the restored visual baseline. The single
 * avatar-gutter details icon toggles the existing on-demand bottom sheet.
 */
final class AutoOverlaySceneController {
    private static final int MAX_STORED_TRANSLATIONS = 512;
    private static final int MAX_VISIBLE = 8;
    private String renderedTarget="";

    private final Context context;
    private final WindowManager windowManager;
    private final OverlayPreferences preferences;
    private final AutoOverlayPositionStore positions;
    private final AutoOverlayFrameScheduler frames;
    private final AutoTranslationExpansionRenderer expanded;
    private final Handler main = new Handler(Looper.getMainLooper());
    private final LinkedHashMap<String, TranslationState> translations =
            new LinkedHashMap<String, TranslationState>(32, .75f, true) {
                @Override
                protected boolean removeEldestEntry(Map.Entry<String, TranslationState> eldest) {
                    return size() > MAX_STORED_TRANSLATIONS;
                }
            };
    private final Map<String, TranslationState> partials = new HashMap<>();
    private final Map<String, Controls> controls = new HashMap<>();
    private final Set<String> activeTranslations = new HashSet<>();
    private Map<String,EmotionVector27> emotionScores=Map.of();
    private List<EmotionAnchor> emotionAnchors=List.of();
    private final Map<String,EmotionControl> emotionControls=new HashMap<>();
    private record EmotionAnchor(String id,String fingerprint,Rect bounds,Rect alternateBounds,String timestamp,boolean replacesTime){}
    private static final class EmotionControl {
        TextView view; WindowManager.LayoutParams params; EmotionAnchor anchor; EmotionVector27 score;
        boolean showTime; int fill,foreground;
    }

    void setActiveTranslations(Set<String> ids) {
        if(destroyed || activeTranslations.equals(ids))return;
        activeTranslations.clear();
        activeTranslations.addAll(ids);
        frames.request();
    }
    private final AutoSceneSurfaceManager surfaces;
    private String lastError = "";
    private int visibleCount;
    private boolean destroyed;

    AutoOverlaySceneController(AccessibilityService service) {
        context = service;
        windowManager = (WindowManager) service.getSystemService(Context.WINDOW_SERVICE);
        preferences = new OverlayPreferences(service);
        DisplayMetrics display = context.getResources().getDisplayMetrics();
        positions = new AutoOverlayPositionStore(display.widthPixels,
                display.heightPixels, statusBarHeight());
        frames = new AutoOverlayFrameScheduler(this::renderFrame);
        surfaces = new AutoSceneSurfaceManager(service, AutoScenePresentation.create(AutoScenePresentation.Mode.SELECTIVE_REPLACEMENT));
        expanded = new AutoTranslationExpansionRenderer(service);
    }

    int visibleCount() { return visibleCount; }

    void resetWindowAttachment() {
        if (destroyed) return;
        surfaces.resetAttachment();
        frames.request();
    }

    String lastError() {
        String expansionError = expanded.lastWindowError();
        if (!expansionError.isEmpty()) return expansionError;
        String surfaceError = surfaces.lastError();
        return surfaceError.isEmpty() ? lastError : surfaceError;
    }

    /** Only the verified foreground X application window may host our surface. */
    void setTargetWindow(int windowId, Rect bounds,XOverlayOrigin.Offset origin) {
        if (destroyed) return;
        boolean changed = surfaces.setTarget(
                bounds == null ? null : new AutoWindowTarget(windowId, bounds,origin));
        // A moved/resized X window changes our screen-to-window transform.
        if (changed) frames.request();
    }

    /** Accept immutable post positions. NEVER called by the frame callback. */
    void publishPositions(List<TextCandidate> candidates, boolean scrolling) {
        String targetLanguage=preferences.targetLanguage();
        if(!targetLanguage.equals(renderedTarget)){
            clear();translations.clear();partials.clear();renderedTarget=targetLanguage;
        }

        if (destroyed) return;
        ArrayList<AutoOverlayPositionStore.Observation> observations = new ArrayList<>();
        DisplayMetrics screen = context.getResources().getDisplayMetrics();
        long nowMs = SystemClock.uptimeMillis();
        HashSet<String> seen = new HashSet<>();
        // Names use their own observation IDs and anchor, independent of
        // body placement or whether the body has finished translating.
        int nameCount=0;
        for(TextCandidate candidate:candidates){
            if(nameCount>=MAX_VISIBLE)break;
            if(!candidate.authorName || candidate.author==null || !seen.add(candidate.fingerprint+"@"+candidate.bounds.flattenToString()))continue;
            boolean foreign=AutoTranslationEligibilityService.accepts(candidate,preferences.targetLanguage());
            if(!foreign&&!candidate.author.truncated)continue;
            Rect n=candidate.bounds, avatar=candidate.avatarBounds;
            AutoDetailsPlacementService.Placement badge=AutoDetailsPlacementService.locateName(
                    n.left,n.top,n.right,n.bottom,n.left,n.top,n.right,n.bottom,false,
                    avatar.left,avatar.top,avatar.right,avatar.bottom,
                    screen.widthPixels,screen.heightPixels,screen.density);
            AutoInlinePlacementService.Placement nameRect=AutoInlinePlacementService.locate(
                    n.left,n.top,n.right,n.bottom,screen.widthPixels,screen.heightPixels,screen.density);
            if(nameRect!=null&&(candidate.author.inlineSafe||badge!=null)){
                observations.add(new AutoOverlayPositionStore.Observation(candidate.fingerprint,
                        nameRect,null,badge,candidate.text,candidate.author.inlineSafe,candidate.author.truncated));
                nameCount++;
            }
        }
        int bodyCount=0,pollCount=0;
        for (TextCandidate candidate : candidates) {
            if(candidate.authorName || (candidate.pollOption ? pollCount>=16 : bodyCount>=MAX_VISIBLE))continue;
            boolean translatable = AutoTranslationEligibilityService.accepts(
                    candidate, preferences.targetLanguage());
            if ((!translatable && !translations.containsKey(candidate.fingerprint))
                    || !seen.add(candidate.fingerprint+"@"+candidate.bounds.flattenToString())) continue;
            AutoInlinePlacementService.Placement rectangle =
                    AutoInlinePlacementService.locate(
                            candidate.bounds.left, candidate.bounds.top,
                            candidate.bounds.right, candidate.bounds.bottom,
                            screen.widthPixels, screen.heightPixels, screen.density);
            if (rectangle != null) {
                Rect avatar = candidate.avatarBounds;
                AutoDetailsPlacementService.Placement tweetDetails = candidate.pollOption ? null :
                        AutoDetailsPlacementService.locateTweet(
                                candidate.bounds.left, candidate.bounds.top,
                                candidate.bounds.right, candidate.bounds.bottom,
                                candidate.postBounds.right, screen.widthPixels,
                                screen.heightPixels, screen.density);
                observations.add(new AutoOverlayPositionStore.Observation(
                        candidate.fingerprint, rectangle, tweetDetails));
                if(candidate.pollOption)pollCount++;else bodyCount++;
            }
        }

        if (scrolling) expanded.hide();
        long previousVersion = positions.version();
        positions.publishScene(observations, scrolling, nowMs);
        // A missing stationary post gets 1.1 seconds' grace. There may be no
        // later accessibility event, so expire it with ONE delayed frame.
        main.removeCallbacks(pruneMissing);
        long nextExpiry = positions.nextExpiryDelayMs(nowMs);
        if (nextExpiry >= 0L) main.postDelayed(pruneMissing, nextExpiry);
        if (previousVersion != positions.version()) frames.request();
        // The compositor compares the actual painted text. Changes to an
        // untranslated candidate or a badge must not blank other translations.
    }

    private final Runnable pruneMissing = () -> {
        if (!destroyed) requestNextFrame();
    };

    private void requestNextFrame() {
        if (!destroyed) {
            frames.request();
        }
    }

    /** A measured scroll delta from X; positive Y means content moved up. */
    void measuredScroll(int deltaX, int deltaY) {
        if (destroyed) return;
        expanded.hide();
        // Let the next vsync reconcile a fresh measured snapshot before
        // removing rating windows; no WindowManager churn on scroll callbacks.
        emotionAnchors=List.of();frames.request();
        // Accessibility scroll events are delivered asynchronously. Their
        // displacement may already be included in the last measured bounds,
        // or may belong to a nested scroller. Do not offset the painted scene.
        // The service schedules a new authoritative geometry snapshot.
    }

    /** No reliable delta reported: hide until the next measured snapshot. */
    void uncertainScroll() {
        if (destroyed) return;
        expanded.hide();
        clearEmotionAnchors();
        if(!positions.isTrusted())return;
        positions.suspendUntilMeasured();
        // Reserved for a genuinely unverified window/geometry, not every
        // scroll event or minor candidate update.
        surfaces.present(java.util.Collections.emptyList());
        for(String id:new java.util.HashSet<>(controls.keySet()))removeControls(id);
        frames.request();
    }

    /** A translation arrives without any AccessibilityService tree scan. */
    void publishPartial(String id,String prefix){
        if(destroyed||!positions.containsContent(id)||prefix==null||prefix.trim().isEmpty()||translations.containsKey(id))return;
        TranslationState state=partials.get(id);
        if(state==null){state=new TranslationState(id);partials.put(id,state);}
        if(!prefix.equals(state.translation)){state.translation=prefix;state.invalidateLayout();frames.request();}
    }
    void clearPartial(String id){if(partials.remove(id)!=null)frames.request();}
    void publishTranslation(String fingerprint, String translation) {
        if (destroyed || fingerprint == null || translation == null ||
                translation.trim().isEmpty() || !positions.containsContent(fingerprint)) return;
        clearPartial(fingerprint);
        TranslationState state = translations.get(fingerprint);
        if (state == null) {
            state = new TranslationState(fingerprint);
            translations.put(fingerprint, state);
        }
        String normalized = translation.trim();
        if (!normalized.equals(state.translation)) {
            state.translation = normalized;
            state.invalidateLayout();
            frames.request();
        }
    }

    void publishEmotionPositions(List<TextCandidate> candidates){
        if(destroyed)return;
        ArrayList<EmotionAnchor> anchors=new ArrayList<>();
        if(preferences.remoteEmotionEnabled()&&preferences.enabled()&&preferences.autoPreview())
            for(TextCandidate candidate:candidates){
                XEmotionHeader header=candidate.emotionHeader;
                if(candidate.emotionEligible&&header!=null)
                    anchors.add(new EmotionAnchor(candidate.fingerprint+"@"+candidate.order,candidate.fingerprint,
                        new Rect(header.bounds),header.alternateBounds==null?null:new Rect(header.alternateBounds),header.timestamp,header.replacesTime));
            }
        if(!emotionAnchors.equals(anchors)){emotionAnchors=List.copyOf(anchors);frames.request();}
    }

    /** Result callbacks supply scores only; the frame owns rendering. */
    void publishEmotionScores(Map<String,EmotionVector27> scores){
        if(destroyed||emotionScores.equals(scores))return;
        emotionScores=Map.copyOf(scores);frames.request();
    }

    private void clearEmotionAnchors(){
        emotionAnchors=List.of();
        for(String id:new HashSet<>(emotionControls.keySet()))removeEmotionControl(id);
    }

    private void removeEmotionControl(String id){
        EmotionControl old=emotionControls.remove(id);
        if(old!=null){remove(old.view);expanded.hideIfSource("emotion:"+id);}
    }

    private static int flatTint(AutoInlineThemeService.Palette palette,boolean warm){
        int base=palette.background,tint=warm?0xFFD87F88:0xFF789FBE;
        boolean light=android.graphics.Color.red(base)+android.graphics.Color.green(base)+android.graphics.Color.blue(base)>500;
        float mix=light?.32f:.58f;
        return android.graphics.Color.rgb(
            Math.round(android.graphics.Color.red(base)*(1-mix)+android.graphics.Color.red(tint)*mix),
            Math.round(android.graphics.Color.green(base)*(1-mix)+android.graphics.Color.green(tint)*mix),
            Math.round(android.graphics.Color.blue(base)*(1-mix)+android.graphics.Color.blue(tint)*mix));
    }

    private boolean overlapsNameAction(Rect box,Set<String> presentNameControls){
        for(String id:presentNameControls){
            Controls control=controls.get(id);
            if(control==null||control.name==null||control.lastName==null)continue;
            var p=control.lastName;
            if(Rect.intersects(box,new Rect(p.x,p.y,p.x+p.width,p.y+p.height)))return true;
        }
        return false;
    }

    private void renderEmotions(AutoInlineThemeService.Palette palette,Set<String> presentNameControls){
        Set<String> present=new HashSet<>();
        if(positions.isTrusted()&&preferences.enabled()&&preferences.remoteEmotionEnabled()&&preferences.autoPreview()){
            for(EmotionAnchor measured:emotionAnchors){
                EmotionAnchor anchor=measured;
                EmotionVector27 score=emotionScores.get(anchor.fingerprint());
                Rect r=anchor.bounds();
                if(score==null||r.width()<=0||r.height()<=0||r.top<statusBarHeight())continue;
                // Name details can also appear later when a translation
                // overflows. Never let a gutter rating obscure that action.
                if(!anchor.replacesTime()&&overlapsNameAction(r,presentNameControls)){
                    Rect alt=anchor.alternateBounds();
                    if(alt==null||alt.top<statusBarHeight()||overlapsNameAction(alt,presentNameControls))continue;
                    r=alt;
                    anchor=new EmotionAnchor(anchor.id(),anchor.fingerprint(),alt,null,anchor.timestamp(),false);
                }
                if(!present.add(anchor.id()))continue;
                EmotionControl control=emotionControls.get(anchor.id());
                int fill=flatTint(palette,false);
                if(control==null){
                    control=new EmotionControl();
                    TextView view=new TextView(context);
                    view.setGravity(Gravity.CENTER);view.setIncludeFontPadding(false);
                    view.setPadding(dp(1),0,dp(1),0);view.setClickable(true);view.setFocusable(false);
                    control.view=view;control.params=params(r.width(),r.height(),false);
                    control.params.x=r.left;control.params.y=r.top;
                    control.params.setTitle("Roots emotion estimate");
                    final String id=anchor.id();
                    view.setOnClickListener(v->{
                        EmotionControl current=emotionControls.get(id);if(current==null)return;
                        if(!current.anchor.timestamp().isEmpty()){
                            current.showTime=!current.showTime;updateEmotionLabel(current);
                        }else showEmotionDetail(id,current);
                    });
                    view.setOnLongClickListener(v->{
                        EmotionControl current=emotionControls.get(id);
                        if(current==null)return false;
                        showEmotionDetail(id,current);return true;
                    });
                    control.anchor=anchor;control.score=score;control.fill=fill;control.foreground=palette.foreground;
                    updateEmotionLabel(control);
                    try{windowManager.addView(view,control.params);emotionControls.put(id,control);}
                    catch(RuntimeException e){lastError=e.getClass().getSimpleName();remove(view);}
                }else{
                    boolean moved=!control.anchor.bounds().equals(r);
                    boolean changed=moved||!control.anchor.equals(anchor)||control.score!=score||
                        control.fill!=fill||control.foreground!=palette.foreground;
                    control.anchor=anchor;control.score=score;control.fill=fill;control.foreground=palette.foreground;
                    if(changed)updateEmotionLabel(control);
                    if(moved){
                        control.params.x=r.left;control.params.y=r.top;control.params.width=r.width();control.params.height=r.height();
                        try{windowManager.updateViewLayout(control.view,control.params);}
                        catch(RuntimeException e){lastError=e.getClass().getSimpleName();removeEmotionControl(anchor.id());}
                    }
                }
            }
        }
        for(String id:new HashSet<>(emotionControls.keySet()))if(!present.contains(id))removeEmotionControl(id);
    }
    private void showEmotionDetail(String id,EmotionControl control){
        String time=control.anchor.timestamp();
        expanded.showEmotion(id,control.score.details()+(time.isEmpty()?"":"\n\nPosted: "+time));
    }

    private void updateEmotionLabel(EmotionControl control){
        TextView view=control.view;Rect box=control.anchor.bounds();
        String full=control.score.summary(),rating=control.score.overall();
        List<String> names=control.score.top();
        ArrayList<String> shortNames=new ArrayList<>();
        for(String name:names)shortNames.add(name.substring(0,Math.min(3,name.length())));
        String abbreviated=rating.replace("/10","")+(shortNames.isEmpty()?"":" · "+String.join(" ",shortNames));
        int lines=Math.max(1,Math.min(4,box.height()/dp(11)));
        view.setMaxLines(lines);view.setEllipsize(TextUtils.TruncateAt.END);
        view.setTextSize(TypedValue.COMPLEX_UNIT_SP,10);
        float space=Math.max(1,box.width()-dp(2));
        String label=full;
        if(!control.anchor.replacesTime()&&lines>=4)
            label=rating+"\n"+String.join("\n",shortNames);
        else if(view.getPaint().measureText(full)>space){
            if(lines>=2)label=rating+"\n"+String.join(" ",shortNames);
            else label=view.getPaint().measureText(abbreviated)<=space?abbreviated:rating.replace("/10","");
        }
        if(control.showTime&&!control.anchor.timestamp().isEmpty())label=control.anchor.timestamp();
        view.setText(label);view.setTextColor(control.foreground);view.setBackgroundColor(control.fill);
        view.setContentDescription(control.showTime?"Posted: "+control.anchor.timestamp()+". Tap for emotion estimate.":
            "AI reader-emotion estimate: "+full+". Tap for post time; long press for details.");
        view.setAutoSizeTextTypeUniformWithConfiguration(8,12,1,TypedValue.COMPLEX_UNIT_SP);
    }

    private void renderFrame() {
        if (destroyed) return;
        List<AutoOverlayPositionStore.Located> located =
                positions.snapshot(SystemClock.uptimeMillis());
        ArrayList<AutoOverlaySceneView.TextItem> painted = new ArrayList<>();
        Set<String> present = new HashSet<>();
        AutoInlineThemeService.Palette palette = AutoInlineThemeService.resolve(
                context, preferences.inlineTheme());

        int translatedCount=0;
        for (AutoOverlayPositionStore.Located item : located) {
            String content=AutoOverlayPositionStore.contentId(item.id);
            boolean name=content.startsWith("name:");
            TranslationState state=translations.get(content);
            boolean streaming=state==null&&partials.containsKey(content);
            if(streaming)state=partials.get(content);
            if(state==null || state.translation==null){
                // A clipped original is still useful while its translation
                // is pending, already localized, or uncertain.
                if(name&&item.nameClipped&&item.nameDetails!=null&&item.authorName!=null){
                    present.add(item.id);
                    ensureNameAction(item.id,item.authorName,item.nameDetails,palette);
                }else removeNameAction(item.id);
                removeTweetAction(item.id);
                if(preferences.showTranslationActivity() && activeTranslations.contains(content)){
                    // A tiny touch-through dot inside the current source rectangle.
                    int size=Math.min(dp(7),Math.min(item.rectangle.width,item.rectangle.height));
                    if(size>0)painted.add(new AutoOverlaySceneView.TextItem(
                        item.rectangle.x+item.rectangle.width-size,
                        item.rectangle.y,size,size,0xFF52A9E8,null));
                }
                continue;
            }
            state.prepareLayout(item.rectangle,palette);
            present.add(item.id);
            // A merged author+handle node is not a safe replacement rectangle.
            if(!name||item.nameInlineSafe){
                painted.add(new AutoOverlaySceneView.TextItem(
                        item.rectangle.x,item.rectangle.y,item.rectangle.width,item.rectangle.height,
                        palette.background,state.inlineLayout,content.startsWith("poll:")));
                translatedCount++;
            }
            if(streaming){
                removeNameAction(item.id);removeTweetAction(item.id);
                int size=Math.min(dp(4),Math.min(item.rectangle.width,item.rectangle.height));
                if(size>0)painted.add(new AutoOverlaySceneView.TextItem(item.rectangle.x+item.rectangle.width-size,item.rectangle.y,size,size,0xFF7BC4BB,null));
                continue;
            }
            if(name){
                removeTweetAction(item.id);
                if((state.needsMore||item.nameClipped||!item.nameInlineSafe) && item.nameDetails!=null)
                    ensureNameAction(item.id,state.translation,item.nameDetails,palette);
                else removeNameAction(item.id);
            }else{
                removeNameAction(item.id);
                if(state.needsMore && item.details!=null)
                    ensureTweetAction(item.id,item.details,palette);
                else removeTweetAction(item.id);
            }
        }

        // The scene is one touchless window-attached GPU surface (API 34+),
        // or the existing FLAG_NOT_TOUCHABLE WindowManager fallback.
        surfaces.present(painted,positions.version());
        renderEmotions(palette,present);
        for (String key : new HashSet<>(controls.keySet())) {
            if (!present.contains(key)) removeControls(key);
        }
        visibleCount = translatedCount;
    }

    private Controls controlsFor(String id) {
        Controls existing = controls.get(id);
        if (existing == null) {
            existing = new Controls();
            controls.put(id, existing);
        }
        return existing;
    }

    /** NAME action: underneath the actual avatar, only if X clips its name. */
    private void ensureNameAction(String id, String name,
            AutoDetailsPlacementService.Placement placement,
            AutoInlineThemeService.Palette palette) {
        Controls action = controlsFor(id);
        if(action.name!=null)styleDetails(action.name,palette,true);
        action.nameText = name;
        expanded.updateName(id,name);
        if (action.name == null) {
            ImageView view = actionView(android.R.drawable.ic_menu_info_details,
                    "Read full account name", palette);
            WindowManager.LayoutParams params = params(
                    placement.width, placement.height, false);
            params.setTitle("Roots clipped author name");
            view.setOnClickListener(v -> {
                Controls current = controls.get(id);
                if (current == null || current.nameText == null) return;
                expanded.toggleName(id, current.nameText);
                if (expanded.isShowing("name:" + id)) raiseAction(view, params);
            });
            place(params, placement);
            try {
                windowManager.addView(view, params);
                action.name = view;
                action.nameParams = params;
                action.lastName = placement;
                lastError = "";
            } catch (RuntimeException error) {
                lastError = error.getClass().getSimpleName();
                remove(view);
            }
        } else if (!placement.sameAs(action.lastName)) {
            place(action.nameParams, placement);
            action.lastName = placement;
            try {
                windowManager.updateViewLayout(action.name, action.nameParams);
            } catch (RuntimeException error) {
                lastError = error.getClass().getSimpleName();
                removeNameAction(id);
            }
        }
    }

    /** TWEET action: thumb-side RIGHT and only for a clipped translation. */
    private void ensureTweetAction(String id,
            AutoDetailsPlacementService.Placement placement,
            AutoInlineThemeService.Palette palette) {
        Controls action = controlsFor(id);
        if(action.tweet!=null)styleDetails(action.tweet,palette,false);
        if (action.tweet == null) {
            ImageView view = actionView(android.R.drawable.ic_menu_search,
                    "Read full translated tweet", palette);
            WindowManager.LayoutParams params = params(
                    placement.width, placement.height, false);
            params.setTitle("Roots clipped tweet details");
            view.setOnClickListener(v -> {
                TranslationState state = translations.get(AutoOverlayPositionStore.contentId(id));
                if (state == null || state.translation == null) return;
                expanded.toggleTweet(id, state.translation);
                if (expanded.isShowing("tweet:" + id)) raiseAction(view, params);
            });
            place(params, placement);
            try {
                windowManager.addView(view, params);
                action.tweet = view;
                action.tweetParams = params;
                action.lastTweet = placement;
                lastError = "";
            } catch (RuntimeException error) {
                lastError = error.getClass().getSimpleName();
                remove(view);
            }
        } else if (!placement.sameAs(action.lastTweet)) {
            place(action.tweetParams, placement);
            action.lastTweet = placement;
            try {
                windowManager.updateViewLayout(action.tweet, action.tweetParams);
            } catch (RuntimeException error) {
                lastError = error.getClass().getSimpleName();
                removeTweetAction(id);
            }
        }
    }

    private ImageView actionView(int icon, String description,
            AutoInlineThemeService.Palette palette) {
        ImageView view = new ImageView(context);
        // Flat tinted hotspots deliberately have no tiny target glyph.
        view.setImageDrawable(null);
        view.setContentDescription(description);
        view.setFocusable(false);
        view.setClickable(true);
        styleDetails(view, palette,icon==android.R.drawable.ic_menu_info_details);
        return view;
    }

    private void raiseAction(View view, WindowManager.LayoutParams params) {
        // Keep the pressed icon above the expansion sheet so another tap
        // can close it, without making the whole overlay touchable.
        try {
            windowManager.removeViewImmediate(view);
            windowManager.addView(view, params);
        } catch (RuntimeException error) {
            lastError = error.getClass().getSimpleName();
        }
    }

    private static void place(WindowManager.LayoutParams params,
            AutoDetailsPlacementService.Placement placement) {
        params.x = placement.x;
        params.y = placement.y;
        params.width = placement.width;
        params.height = placement.height;
    }

    private void removeNameAction(String id) {
        Controls action = controls.get(id);
        if (action == null || action.name == null) return;
        remove(action.name);
        action.name = null;
        action.nameParams = null;
        action.lastName = null;
        action.nameText = null;
        expanded.hideIfSource("name:" + id);
        if (action.tweet == null) controls.remove(id);
    }

    private void removeTweetAction(String id) {
        Controls action = controls.get(id);
        if (action == null || action.tweet == null) return;
        remove(action.tweet);
        action.tweet = null;
        action.tweetParams = null;
        action.lastTweet = null;
        expanded.hideIfSource("tweet:" + id);
        if (action.name == null) controls.remove(id);
    }

    private void styleDetails(ImageView details,AutoInlineThemeService.Palette palette,boolean warm){
        int color=flatTint(palette,warm);
        if(!(details.getBackground() instanceof android.graphics.drawable.ColorDrawable old)||old.getColor()!=color)
            details.setBackgroundColor(color);
    }

    private WindowManager.LayoutParams params(int width, int height, boolean touchThrough) {
        int flags = WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE |
                WindowManager.LayoutParams.FLAG_NOT_TOUCH_MODAL |
                WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN;
        if (touchThrough) {
            flags |= WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE;
            flags |= WindowManager.LayoutParams.FLAG_HARDWARE_ACCELERATED;
        }
        WindowManager.LayoutParams p = new WindowManager.LayoutParams(
                width, height, WindowManager.LayoutParams.TYPE_ACCESSIBILITY_OVERLAY,
                flags, PixelFormat.TRANSLUCENT);
        p.gravity = Gravity.TOP | Gravity.LEFT;
        return p;
    }

    /** Keep the overlay below system status icons during an upward fling. */
    private int statusBarHeight() {
        int resource = context.getResources().getIdentifier(
                "status_bar_height", "dimen", "android");
        return resource == 0 ? dp(24) :
                context.getResources().getDimensionPixelSize(resource);
    }

    private int dp(int value) {
        return Math.max(1, Math.round(value *
                context.getResources().getDisplayMetrics().density));
    }

    private float sp(int value) {
        return TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_SP, value,
                context.getResources().getDisplayMetrics());
    }

    private void removeControls(String id) {
        removeTweetAction(id);
        removeNameAction(id);
        controls.remove(id);
        expanded.hideIfSource(id);
    }

    private void remove(View view) {
        if (view == null) return;
        try { windowManager.removeViewImmediate(view); }
        catch (RuntimeException ignored) { }
    }

    void clear() {
        main.removeCallbacks(pruneMissing);
        expanded.hide();
        positions.clear();
        clearEmotionAnchors();emotionScores=Map.of();
        activeTranslations.clear();
        partials.clear();
        for (String id : new HashSet<>(controls.keySet())) removeControls(id);
        visibleCount = 0;
        surfaces.clear();
        // Preserve only bounded in-memory translations and user choices;
        // the source geometry is cleared whenever X leaves the foreground.
    }

    void destroy() {
        destroyed = true;
        clear();
        frames.stop();
        partials.clear();translations.clear();
    }

    private final class TranslationState {
        final String id;
        String translation;
        int cachedWidth = -1;
        int cachedHeight = -1;
        int cachedColor;
        StaticLayout inlineLayout;
        boolean needsMore;

        TranslationState(String id) { this.id = id; }

        void invalidateLayout() {
            cachedWidth = -1;
            inlineLayout = null;
        }

        void prepareLayout(AutoInlinePlacementService.Placement p,
                AutoInlineThemeService.Palette palette) {
            if (inlineLayout != null && cachedWidth == p.width &&
                    cachedHeight == p.height && cachedColor == palette.foreground)
                return;

            TextPaint paint = new TextPaint(Paint.ANTI_ALIAS_FLAG);
            boolean name=id.startsWith("name:"),poll=id.startsWith("poll:");
            paint.setTextSize(name||poll ? Math.min(sp(16),p.height*0.78f) : sp(15));
            paint.setFakeBoldText(name||poll);
            paint.setColor(palette.foreground);

            int fullWidth = Math.max(1, p.width - dp(4));
            int maxLines = name||poll ? 1 : Math.max(1, p.height / dp(18));
            if(poll&&paint.measureText(translation)>fullWidth)paint.setTextSize(Math.max(sp(10),paint.getTextSize()*fullWidth/paint.measureText(translation)));
            StaticLayout full = StaticLayout.Builder.obtain(
                        translation, 0, translation.length(), paint, fullWidth)
                    .setIncludePad(false)
                    .setLineSpacing(0f, 1.09f)
                    .setAlignment(poll?Layout.Alignment.ALIGN_CENTER:Layout.Alignment.ALIGN_NORMAL)
                    .build();
            needsMore = full.getHeight() > p.height || full.getLineCount() > maxLines;
            // Reserve the right thumb-side control without obscuring text.
            int displayWidth = Math.max(1, fullWidth - (needsMore && !name && !poll ? dp(52) : 0));
            inlineLayout = StaticLayout.Builder.obtain(
                        translation, 0, translation.length(), paint, displayWidth)
                    .setIncludePad(false)
                    .setLineSpacing(0f, 1.09f)
                    .setAlignment(poll?Layout.Alignment.ALIGN_CENTER:Layout.Alignment.ALIGN_NORMAL)
                    .setMaxLines(maxLines)
                    .setEllipsize(TextUtils.TruncateAt.END)
                    .setEllipsizedWidth(displayWidth)
                    .build();
            cachedWidth = p.width;
            cachedHeight = p.height;
            cachedColor = palette.foreground;
        }
    }


    /** Two independent semantic actions, keyed by the SAME post fingerprint. */
    private static final class Controls {
        ImageView name;
        ImageView tweet;
        WindowManager.LayoutParams nameParams;
        WindowManager.LayoutParams tweetParams;
        AutoDetailsPlacementService.Placement lastName;
        AutoDetailsPlacementService.Placement lastTweet;
        String nameText;
    }
}
