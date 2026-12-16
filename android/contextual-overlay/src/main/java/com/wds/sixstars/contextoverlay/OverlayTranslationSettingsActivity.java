package com.wds.sixstars.contextoverlay;

import android.accessibilityservice.AccessibilityServiceInfo;
import android.app.Activity;
import java.util.List;
import android.app.AlertDialog;
import android.content.Context;
import android.content.Intent;
import android.graphics.Color;
import android.os.Bundle;
import android.provider.Settings;
import android.text.InputType;
import android.widget.EditText;
import android.widget.Spinner;
import android.widget.AdapterView;
import android.view.Gravity;
import android.view.ViewGroup;
import android.view.accessibility.AccessibilityManager;
import android.widget.Button;
import android.widget.CheckBox;
import android.widget.RadioButton;
import android.widget.RadioGroup;
import android.view.View;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;
import com.wds.sixstars.contextoverlay.tree.TreeActivity;
import com.wds.sixstars.contextoverlay.tree.TreeRuntime;

/**
 * Explicit in-app disclosure and settings; self-contained so the library can be
 * moved to another host application without a Roots UI dependency.
 */
public final class OverlayTranslationSettingsActivity extends Activity {
    private OverlayPreferences prefs;
    private TextView status;
    private TextView diagnostics;
    private TextView preview;
    private EditText bridgeAddress;
    private EditText translationKey;
    private CheckBox desktopTranslation;
    private RadioGroup translationMode;
    private Spinner inlineAppearance;
    private int manualModeId;
    private int autoModeId;
    private Spinner targetLanguage;

    public static Intent openIntent(Context context) {
        return new Intent(context, OverlayTranslationSettingsActivity.class);
    }

    @Override
    protected void onCreate(Bundle saved) {
        super.onCreate(saved);
        prefs = new OverlayPreferences(this);

        LinearLayout shell=RootsUi.shell(this);
        shell.addView(RootsUi.header(this,getString(R.string.roots_ui_settings),getString(R.string.roots_ui_settings_sub)));
        shell.addView(RootsUi.action(this,getString(R.string.roots_ui_history),()->startActivity(new Intent(this,InferenceHistoryActivity.class))));
        ScrollView scroll = new ScrollView(this);
        scroll.setFillViewport(true);
        LinearLayout sections = RootsUi.column(this);
        sections.setPadding(dp(16),dp(8),dp(16),dp(20));
        scroll.addView(sections);
        shell.addView(scroll,new LinearLayout.LayoutParams(-1,0,1));
        LinearLayout content=RootsUi.section(this,sections,getString(R.string.roots_ui_accessibility),
                getString(R.string.roots_ui_permissions_detail),true);
        TextView disclosure = text(
            getString(R.string.roots_ui_if_enabled_roots_can_read_text),
            14, 0xFFE5EFF4);
        disclosure.setPadding(0, dp(8), 0, dp(14));
        content.addView(disclosure);

        status = text("", 14, 0xFFB9F6CA);
        content.addView(status);

        LinearLayout permissions=content;
        LinearLayout diagnosticSection=RootsUi.section(this,sections,getString(R.string.roots_ui_diagnostics),getString(R.string.roots_ui_diagnostics_detail),false);
        content=diagnosticSection;
        diagnostics = text("", 13, 0xFF9BCAD8);
        content.addView(diagnostics);
        Button refreshDiagnostics = button(getString(R.string.roots_ui_refresh_scan_diagnostics));
        refreshDiagnostics.setOnClickListener(v -> refreshStatus());
        content.addView(refreshDiagnostics);
        Button inspectPost=button(getString(R.string.roots_ui_x_timeline_inspector));
        inspectPost.setOnClickListener(v->showPostInspector());
        content.addView(inspectPost);
        content=permissions;

        Button consent = button(getString(R.string.roots_ui_consent_accessibility));
        consent.setOnClickListener(v -> showConsentDialog());
        content.addView(consent);

        Button stop = button(getString(R.string.roots_ui_stop_processing));
        stop.setOnClickListener(v -> {
            prefs.setEnabled(false);
            XAccessibilityInspector.cancel();
            TreeRuntime.get(this).setEnabled(false);
            prefs.setDesktopTranslationEnabled(false);
            prefs.setAutoPreview(false);
            TranslationRuntime.disconnect();
            if (desktopTranslation != null) desktopTranslation.setChecked(false);
            if (translationMode != null) translationMode.check(manualModeId);
            refreshStatus();
        });
        content.addView(stop);

        content=RootsUi.section(this,sections,getString(R.string.roots_ui_storage),getString(R.string.roots_ui_storage_detail),false);
        Button tree = button(getString(R.string.roots_ui_tree));
        tree.setOnClickListener(v -> startActivity(new Intent(this, TreeActivity.class)));
        content.addView(tree);

        LinearLayout models=RootsUi.section(this,sections,getString(R.string.roots_ui_models),getString(R.string.roots_ui_models_detail),false);
        content=models;
        Button download = button(getString(R.string.roots_ui_download_local_plamo_model_550_mb));
        download.setOnClickListener(v -> LocalPLaMoTranslationProvider.downloadModel(this, (message, error) -> runOnUiThread(() -> new AlertDialog.Builder(this).setMessage(error == null ? message : error).setPositiveButton(android.R.string.ok, null).show())));
        content.addView(download);
        content=RootsUi.section(this,sections,getString(R.string.roots_ui_desktop),getString(R.string.roots_ui_desktop_detail),false);
        content.addView(text(getString(R.string.roots_ui_desktop_bridge_address_https_your_pc), 13, 0xFFAAC8D4));
        bridgeAddress = new EditText(this);
        bridgeAddress.setSingleLine(true);
        bridgeAddress.setText(prefs.bridgeUrl());
        bridgeAddress.setTextColor(Color.WHITE);
        bridgeAddress.setHint("Optional LAN address — automatically discovered from key");
        bridgeAddress.setHintTextColor(0xFF8AADB6);
        bridgeAddress.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_URI);
        content.addView(bridgeAddress);
        Button remember=button(getString(R.string.roots_ui_remember_current_network_for_desktop));
        remember.setOnClickListener(v->{
            try{
                prefs.setBridgeUrl(bridgeAddress.getText().toString());
                TranslationRuntime.disconnect();
                boolean ok=FastestComputeRouter.rememberCurrent(this);
                refreshStatus();
                status.setText(status.getText()+("\n"+(ok?getString(R.string.roots_ui_network_remembered):getString(R.string.roots_ui_pair_and_wifi_first))));
            }catch(IllegalArgumentException e){status.setText(e.getMessage());}
        });
        content.addView(remember);
        content.addView(text(getString(R.string.roots_ui_desktop_key_help), 13, 0xFFAAC8D4));
        translationKey = new EditText(this);
        translationKey.setSingleLine(true);
        translationKey.setHint(OverlayTranslationKeyStore.isConfigured(this) ? getString(R.string.roots_ui_key_saved_securely_leave_blank_to) : getString(R.string.roots_ui_run_get_key_cmd_on_desktop));
        translationKey.setHintTextColor(0xFF8AADB6);
        translationKey.setTextColor(Color.WHITE);
        translationKey.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_PASSWORD);
        content.addView(translationKey);

        Button saveKey = button(getString(R.string.roots_ui_save_connection));
        saveKey.setOnClickListener(v -> saveTranslationConnection());
        content.addView(saveKey);
        TextView desktopTestStatus=text(getString(R.string.roots_ui_desktop_test_help),13,0xFFAAC8D4);
        Button testDesktop=button(getString(R.string.roots_ui_test_desktop_only));
        content.addView(testDesktop);
        content.addView(desktopTestStatus);
        testDesktop.setOnClickListener(v->{
            // Do not silently test an older saved destination when an edit is pending.
            String entered=bridgeAddress.getText().toString().trim().replaceAll("/+$","").replaceFirst("^http://","https://");
            if(!entered.isEmpty()&&!entered.equals(prefs.bridgeUrl())&&!entered.equals("https://127.0.0.1:8223")||!translationKey.getText().toString().trim().isEmpty()){
                desktopTestStatus.setText(getString(R.string.roots_ui_save_translation_connection_first_then_test, entered));
                return;
            }
            testDesktop.setEnabled(false);desktopTestStatus.setText(getString(R.string.roots_ui_sending_sample_to_1_s, prefs.bridgeUrl()));
            FastestComputeRouter.testDesktop(this,(message,error)->runOnUiThread(()->{
                if(isDestroyed())return;
                testDesktop.setEnabled(true);desktopTestStatus.setText(error==null?message:error);
                refreshStatus();
            }));
        });

        Button clearKey = button(getString(R.string.roots_ui_clear_key));
        clearKey.setOnClickListener(v -> {
            PairedTranslationRoutes.clear(this);
            OverlayTranslationKeyStore.clear(this);
            prefs.setExternalTranslationEnabled(false);
            FastestComputeRouter.forgetNetworks(this);
            prefs.setDesktopTranslationEnabled(false);
            TranslationRuntime.disconnect();
            if (desktopTranslation != null) desktopTranslation.setChecked(false);
            prefs.setAutoPreview(false);
            if (translationMode != null) translationMode.check(manualModeId);
            translationKey.setText("");
            refreshStatus();
        });
        content.addView(clearKey);

        LinearLayout translation=RootsUi.section(this,sections,getString(R.string.roots_ui_translation),getString(R.string.roots_ui_scheduling),true);
        content=translation;
        content.addView(text(getString(R.string.roots_ui_translate_into), 13, 0xFFAAC8D4));
        targetLanguage = new Spinner(this);
        String[] languages = TranslationLanguages.settingLabels(getString(R.string.roots_ui_follow_system));
        String[] codes = TranslationLanguages.settingCodes();
        RootsUi.styleSpinner(this, targetLanguage, languages);
        String configured = prefs.targetLanguageSetting();
        for (int i = 0; i < codes.length; i++) {
            if (codes[i].equals(configured)) targetLanguage.setSelection(i);
        }
        targetLanguage.setOnItemSelectedListener(new AdapterView.OnItemSelectedListener(){
            @Override public void onItemSelected(AdapterView<?> parent,View view,int position,long id){
                if(!codes[position].equals(prefs.targetLanguageSetting())){
                    prefs.setTargetLanguage(codes[position]); if(com.wds.sixstars.contextoverlay.tree.NativeTree.available())TreeRuntime.get(OverlayTranslationSettingsActivity.this).languageChanged(); refreshStatus();
                }
            }
            @Override public void onNothingSelected(AdapterView<?> parent){}
        });
        content.addView(targetLanguage);

        desktopTranslation = new CheckBox(this);
        desktopTranslation.setText(getString(R.string.roots_ui_automatically_use_fastest_paired_compute_phone));
        desktopTranslation.setTextColor(0xFFE5EFF4);
        desktopTranslation.setChecked(prefs.desktopTranslationEnabled());
        desktopTranslation.setOnCheckedChangeListener((button, checked) -> {
            if (!checked) {
                prefs.setDesktopTranslationEnabled(false);
                TranslationRuntime.disconnect();
                refreshStatus();
                return;
            }
            if (prefs.desktopTranslationEnabled()) {
                refreshStatus();
                return;
            }
            button.setChecked(false);
            if (!OverlayTranslationKeyStore.isConfigured(this)) {
                status.setText(getString(R.string.roots_ui_save_the_desktop_translation_key_first));
                return;
            }
            new AlertDialog.Builder(this)
                    .setTitle(getString(R.string.roots_ui_allow_sending_x_text_to_your))
                    .setMessage(getString(R.string.roots_ui_roots_may_send_selected_visible_x))
                    .setNegativeButton(R.string.roots_ui_later, null)
                    .setPositiveButton(R.string.roots_ui_i_consent_to_desktop_translation, (dialog, which) -> {
                        prefs.setDesktopTranslationEnabled(true);
                        TranslationRuntime.disconnect();
                        TranslationRuntime.startCompute(this);
                        desktopTranslation.setChecked(true);
                        refreshStatus();
                    })
                    .show();
        });
        content.addView(desktopTranslation);
        CheckBox externalTranslation=new CheckBox(this);
        externalTranslation.setText("Allow paired desktop translation over cellular / external networks");
        externalTranslation.setTextColor(0xFFE5EFF4);
        externalTranslation.setChecked(prefs.externalTranslationEnabled());
        externalTranslation.setOnCheckedChangeListener((button,checked)->{
            if(checked&&!OverlayTranslationKeyStore.isConfigured(this)){
                button.setChecked(false);status.setText("Save the paired desktop key first.");return;
            }
            prefs.setExternalTranslationEnabled(checked);TranslationRuntime.disconnect();
            TranslationRuntime.startCompute(this);refreshStatus();
        });
        content.addView(externalTranslation);
        content.addView(text("Automatically binds the translation-only transport during a successful authenticated LAN pairing. Saved routes work without a bootstrap; Kademlia recovers changed routes when available. No public translation port is opened.",13,0xFFAAC8D4));

        content.addView(text(getString(R.string.roots_ui_display_mode), 18, 0xFFFFFFFF));
        translationMode = new RadioGroup(this);
        translationMode.setOrientation(RadioGroup.VERTICAL);
        manualModeId = View.generateViewId();
        autoModeId = View.generateViewId();

        RadioButton manual = new RadioButton(this);
        manual.setId(manualModeId);
        manual.setText(getString(R.string.roots_ui_manual));
        manual.setTextColor(0xFFE5EFF4);
        translationMode.addView(manual);

        RadioButton automatic = new RadioButton(this);
        automatic.setId(autoModeId);
        automatic.setText(getString(R.string.roots_ui_automatic));
        automatic.setTextColor(0xFFE5EFF4);
        translationMode.addView(automatic);

        translationMode.check(prefs.autoPreview() ? autoModeId : manualModeId);
        translationMode.setOnCheckedChangeListener((group, selectedId) -> {
            if (selectedId == autoModeId && !prefs.translationEnabled()) {
                group.check(manualModeId);
                status.setText(getString(R.string.roots_ui_grant_x_text_processing_consent_before));
                return;
            }
            prefs.setAutoPreview(selectedId == autoModeId);
            refreshStatus();
        });
        content.addView(translationMode);
        content.addView(text(getString(R.string.roots_ui_predictive_translation_scheduling), 13, 0xFFAAC8D4));
        CheckBox activity = new CheckBox(this);
        activity.setText(getString(R.string.roots_ui_show_translation_activity_dot));
        activity.setTextColor(0xFFE5EFF4);
        activity.setChecked(prefs.showTranslationActivity());
        activity.setOnCheckedChangeListener((button,checked)->prefs.setShowTranslationActivity(checked));
        content.addView(activity);
        content.addView(text(getString(R.string.roots_ui_scheduling_help), 12, 0xFFAAC8D4));
        CheckBox originals=new CheckBox(this);
        originals.setText("Expression on every X post · grow five original works");
        originals.setTextColor(0xFFE5EFF4);
        originals.setChecked(prefs.tweetOriginalsEnabled());
        originals.setOnCheckedChangeListener((button,checked)->prefs.setTweetOriginalsEnabled(checked));
        content.addView(originals);
        content.addView(text("Every recognized visible post has a ✦ action, regardless of translation mode or emotion ratings. Tap or hold it (or hold the post text when X exposes that gesture) to grow five original works. Uses the local Expression library. Never posts automatically.",12,0xFFAAC8D4));
        CheckBox emotionPreview=new CheckBox(this);
        emotionPreview.setText("X emotion ratings · use paired desktop Gemma 4");
        emotionPreview.setTextColor(0xFFE5EFF4);emotionPreview.setChecked(prefs.remoteEmotionEnabled());
        content.addView(emotionPreview);
        TextView emotionPeer=text(prefs.emotionDesktop().isEmpty()?"No desktop Axon selected":"Selected Axon · "+prefs.emotionDesktop().substring(0,12),13,0xFFAAC8D4);
        content.addView(emotionPeer);
        content.addView(text(XEmotionPrefetch.status(),12,0xFFAAC8D4));
        Button chooseEmotionDesktop=button("Choose emotion analysis desktop");content.addView(chooseEmotionDesktop);
        chooseEmotionDesktop.setOnClickListener(v->{
            List<AxonDeviceService.Peer> peers=new java.util.ArrayList<>();
            for(var peer:new AxonDeviceService(this).peers())if(peer.encounter())peers.add(peer);
            if(peers.isEmpty()){emotionPeer.setText("Bind your desktop in Encounters/Axons and save its pairing key first.");return;}
            String[] labels=peers.stream().map(AxonDeviceService.Peer::label).toArray(String[]::new);
            new android.app.AlertDialog.Builder(this).setTitle("Choose your paired Gemma desktop").setItems(labels,(dialog,index)->{
                String pin=peers.get(index).pin();prefs.setEmotionDesktop(pin);
                emotionPeer.setText("Selected Axon · "+pin.substring(0,12));
            }).setNegativeButton(R.string.roots_ui_cancel,null).show();
        });
        emotionPreview.setOnCheckedChangeListener((v,checked)->{
            if(checked&&(!prefs.enabled()||!MeshNetworkAccess.validHex(prefs.emotionDesktop()))){
                v.setChecked(false);emotionPeer.setText("Enable X text access and choose your desktop first.");return;
            }
            prefs.setRemoteEmotionEnabled(checked);
        });
        content.addView(text("Off by default. Sends only exposed timeline post text to your selected authorized desktop over Axons; no public publishing. In automatic mode, pauses during scrolling and rates the upcoming edge first. Tap the rating to see the original time; long-press for the full emotion summary.",12,0xFFAAC8D4));
        content=RootsUi.section(this,sections,getString(R.string.roots_ui_appearance),getString(R.string.roots_ui_appearance_detail),false);
        content.addView(text(getString(R.string.roots_ui_inline_overlay_theme), 13, 0xFFAAC8D4));
        inlineAppearance = new Spinner(this);
        String[] appearanceLabels = { getString(R.string.roots_ui_follow_android_system), getString(R.string.roots_ui_x_black), getString(R.string.roots_ui_x_dim), getString(R.string.roots_ui_x_light) };
        String[] appearanceValues = {
                AutoInlineThemeService.SYSTEM, AutoInlineThemeService.BLACK,
                AutoInlineThemeService.DIM, AutoInlineThemeService.LIGHT
        };
        RootsUi.styleSpinner(this, inlineAppearance, appearanceLabels);
        for (int i = 0; i < appearanceValues.length; i++) {
            if (appearanceValues[i].equals(prefs.inlineTheme()))
                inlineAppearance.setSelection(i);
        }
        inlineAppearance.setOnItemSelectedListener(new AdapterView.OnItemSelectedListener() {
            @Override public void onItemSelected(AdapterView<?> parent, View view,
                    int position, long id) {
                prefs.setInlineTheme(appearanceValues[position]);
            }
            @Override public void onNothingSelected(AdapterView<?> parent) { }
        });
        content.addView(inlineAppearance);
        content.addView(text(
            getString(R.string.roots_ui_overlay_help),
            12, 0xFFAAC8D4));

        content=permissions;
        Button system = button(getString(R.string.roots_ui_open_accessibility));
        system.setOnClickListener(v -> openAndroidSettings());
        content.addView(system);

        content=models;
        content.addView(text(getString(R.string.roots_ui_local_inference_acceleration), 16, 0xFFFFFFFF));
        boolean vulkanBuilt=LocalPLaMoTranslationProvider.vulkanBuilt();
        CheckBox vulkan = new CheckBox(this);
        vulkan.setText(vulkanBuilt ? getString(R.string.roots_ui_vulkan_gpu_experimental_compare_latency_and) : getString(R.string.roots_ui_vulkan_gpu_not_included_in_this));
        vulkan.setTextColor(0xFFE5EFF4);
        vulkan.setEnabled(vulkanBuilt);
        // A CPU-only APK must not overwrite the saved automatic preference.
        vulkan.setChecked(vulkanBuilt&&prefs.localVulkanEnabled());
        vulkan.setOnCheckedChangeListener((button,checked)->prefs.setLocalVulkanEnabled(checked));
        content.addView(vulkan);
        content.addView(text(getString(R.string.roots_ui_cpu_thread_count_also_used_for), 13, 0xFFAAC8D4));
        Spinner threads = new Spinner(this);
        int[] threadValues={0,2,4,6,8};
        String[] threadLabels={getString(R.string.roots_ui_auto_up_to_6), getString(R.string.roots_ui_2_threads), getString(R.string.roots_ui_4_threads), getString(R.string.roots_ui_6_threads), getString(R.string.roots_ui_8_threads)};
        RootsUi.styleSpinner(this, threads, threadLabels);
        for(int i=0;i<threadValues.length;i++)if(threadValues[i]==prefs.localThreadSetting())threads.setSelection(i);
        threads.setOnItemSelectedListener(new AdapterView.OnItemSelectedListener(){
            @Override public void onItemSelected(AdapterView<?> parent,View view,int position,long id){prefs.setLocalThreadSetting(threadValues[position]);}
            @Override public void onNothingSelected(AdapterView<?> parent){}
        });
        content.addView(threads);
        content.addView(text(getString(R.string.roots_ui_acceleration_help),12,0xFFAAC8D4));

        content.addView(text(getString(R.string.roots_ui_plamo_translation_connection_test), 18, 0xFFFFFFFF));
        Button sample = button(getString(R.string.roots_ui_test_translation));
        content.addView(sample);
        preview = text(getString(R.string.roots_ui_sample_bonjour_a_tous), 14, 0xFFE5EFF4);
        content.addView(preview);
        sample.setOnClickListener(v -> {
            preview.setText(getString(R.string.roots_ui_translating_with_plamo));
            sample.setEnabled(false);
            long start=android.os.SystemClock.elapsedRealtime();
            String acceleration=prefs.desktopTranslationEnabled()?getString(R.string.roots_ui_automatic_paired_compute):
                    getString(R.string.roots_ui_translation_threads,prefs.localVulkanEnabled()?"RAX Auto":"RAX CPU",prefs.localThreadSetting()==0?prefs.localThreads():prefs.localThreadSetting());
            TranslationRuntime.provider(this).translate("Bonjour à tous!", "fr", prefs.targetLanguage(),
                new TranslationProvider.Result(){
                @Override public void partial(String text){runOnUiThread(()->{if(!isDestroyed())StreamText.reveal(preview,text);});}
                @Override public void completed(String result,String error){runOnUiThread(() -> {
                    if(isDestroyed())return;
                    sample.setEnabled(true);
                    preview.setText(getString(R.string.roots_ui_1_s_transport_2_s_3, (error == null ? getString(R.string.roots_ui_translation_result,result) : getString(R.string.roots_ui_translation_failed,error)), RootsStatusText.transport(OverlayTranslationSettingsActivity.this,TranslationRuntime.transportStatus()), acceleration, (android.os.SystemClock.elapsedRealtime()-start)));
                });}
                });
        });

        content=RootsUi.section(this,sections,getString(R.string.roots_ui_intelligence),getString(R.string.roots_ui_intelligence_detail),true);
        content.addView(text(getString(R.string.roots_ui_intelligence_help),13,0xFFAAC8D4));
        Spinner intelligence=new Spinner(this);
        RootsUi.styleSpinner(this,intelligence,IntelligenceModel.labels());
        intelligence.setSelection(IntelligenceModel.selected(this).ordinal());
        content.addView(intelligence);
        TextView intelligenceStatus=text(LocalIntelligenceProvider.status(this,IntelligenceModel.selected(this)),14,0xFFE5EFF4);
        content.addView(text(getString(R.string.roots_ui_desktop_intelligence_help),13,0xFFAAC8D4));
        CheckBox desktopIntelligence=new CheckBox(this);
        desktopIntelligence.setText(getString(R.string.roots_ui_use_desktop_intelligence));desktopIntelligence.setTextColor(0xFFE5EFF4);
        desktopIntelligence.setChecked(prefs.desktopIntelligenceEnabled());content.addView(desktopIntelligence);
        EditText intelligenceAddress=new EditText(this);intelligenceAddress.setSingleLine(true);
        intelligenceAddress.setInputType(InputType.TYPE_CLASS_TEXT|InputType.TYPE_TEXT_VARIATION_URI);
        intelligenceAddress.setHint(getString(R.string.roots_ui_intelligence_address_hint));intelligenceAddress.setText(prefs.desktopIntelligenceUrl());content.addView(intelligenceAddress);
        EditText intelligenceKey=new EditText(this);intelligenceKey.setSingleLine(true);intelligenceKey.setSaveEnabled(false);
        intelligenceKey.setInputType(InputType.TYPE_CLASS_TEXT|InputType.TYPE_TEXT_VARIATION_PASSWORD);
        if(android.os.Build.VERSION.SDK_INT>=26)intelligenceKey.setImportantForAutofill(View.IMPORTANT_FOR_AUTOFILL_NO_EXCLUDE_DESCENDANTS);
        intelligenceKey.setFilters(new android.text.InputFilter[]{new android.text.InputFilter.LengthFilter(129)});
        intelligenceKey.setHint(DesktopIntelligenceKeyStore.configured(this) ? getString(R.string.roots_ui_intelligence_key_saved_leave_blank_to) : getString(R.string.roots_ui_paste_key_from_get_intelligence_key));content.addView(intelligenceKey);
        desktopIntelligence.setOnCheckedChangeListener((button,checked)->{
            if(checked&&(prefs.desktopIntelligenceUrl().isEmpty()||!DesktopIntelligenceKeyStore.configured(this))){
                desktopIntelligence.setChecked(false);intelligenceStatus.setText(getString(R.string.roots_ui_save_the_pc_intelligence_address_and));return;
            }
            prefs.setDesktopIntelligenceEnabled(checked);
            intelligenceStatus.setText(LocalIntelligenceProvider.status(this,IntelligenceModel.selected(this)));
        });
        Button saveIntelligence=button(getString(R.string.roots_ui_save_intelligence_connection));content.addView(saveIntelligence);
        saveIntelligence.setOnClickListener(v->{
            try{
                String base=DesktopIntelligenceProtocol.baseUrl(intelligenceAddress.getText().toString());
                String typed=intelligenceKey.getText().toString().trim();
                if(!typed.isEmpty())DesktopIntelligenceProtocol.pairedKey(typed);
                DesktopIntelligenceProvider.disconnect();
                if(!typed.isEmpty())DesktopIntelligenceKeyStore.save(this,typed);
                prefs.setDesktopIntelligenceUrl(base);intelligenceAddress.setText(base);intelligenceKey.setText("");
                intelligenceKey.setHint(DesktopIntelligenceKeyStore.configured(this) ? getString(R.string.roots_ui_intelligence_key_saved_leave_blank_to) : getString(R.string.roots_ui_paste_key_from_get_intelligence_key));
                intelligenceStatus.setText(getString(R.string.roots_ui_intelligence_connection_saved_test_it_then));
            }catch(Exception error){intelligenceStatus.setText(error.getMessage());}
        });
        Button copyInternalIdentity=button(getString(R.string.roots_ui_copy_my_internal_mesh_device_identity));content.addView(copyInternalIdentity);
        copyInternalIdentity.setOnClickListener(v->{
            // Public device keys only; no bearer or private key in clipboard.
            new Thread(()->{
                try{
                    String identity=DesktopWhirlwind.identity(this);
                    runOnUiThread(()->{
                        android.content.ClipboardManager clipboard=(android.content.ClipboardManager)getSystemService(CLIPBOARD_SERVICE);
                        if(clipboard!=null)clipboard.setPrimaryClip(android.content.ClipData.newPlainText("Internal Mesh device identity",identity));
                        intelligenceStatus.setText(getString(R.string.roots_ui_internal_device_identity_copied_on_your));
                    });
                }catch(Exception e){runOnUiThread(()->intelligenceStatus.setText(getString(R.string.roots_ui_could_not_create_internal_mesh_identity)));}
            },"RootsInternalIdentity").start();
        });
        Button testIntelligenceConnection=button(getString(R.string.roots_ui_test_desktop_intelligence_connection));content.addView(testIntelligenceConnection);
        testIntelligenceConnection.setOnClickListener(v->{
            try{
                if(!DesktopIntelligenceProtocol.baseUrl(intelligenceAddress.getText().toString()).equals(prefs.desktopIntelligenceUrl())||
                    !intelligenceKey.getText().toString().trim().isEmpty()){
                    intelligenceStatus.setText(getString(R.string.roots_ui_save_intelligence_connection_first_then_test));return;
                }
            }catch(IllegalArgumentException error){intelligenceStatus.setText(error.getMessage());return;}
            testIntelligenceConnection.setEnabled(false);intelligenceStatus.setText(getString(R.string.roots_ui_checking_the_intelligence_listener_on_port));
            DesktopIntelligenceProvider.testConnection(this,IntelligenceModel.selected(this),(message,error)->runOnUiThread(()->{
                if(isDestroyed())return;testIntelligenceConnection.setEnabled(true);intelligenceStatus.setText(error==null?message:error);
            }));
        });
        Button clearIntelligence=button(getString(R.string.roots_ui_clear_intelligence_connection_key));content.addView(clearIntelligence);
        clearIntelligence.setOnClickListener(v->{
            prefs.setDesktopIntelligenceEnabled(false);desktopIntelligence.setChecked(false);
            try{
                DesktopIntelligenceKeyStore.clear(this);intelligenceKey.setText("");intelligenceKey.setHint(getString(R.string.roots_ui_paste_key_from_get_intelligence_key));
                intelligenceStatus.setText(getString(R.string.roots_ui_desktop_intelligence_key_removed_intelligence_now));
            }catch(Exception error){intelligenceStatus.setText(error.getMessage());}
        });
        intelligence.setOnItemSelectedListener(new AdapterView.OnItemSelectedListener(){
            public void onItemSelected(AdapterView<?> parent,View view,int position,long id){
                IntelligenceModel model=IntelligenceModel.values()[position];model.select(OverlayTranslationSettingsActivity.this);
                intelligenceStatus.setText(LocalIntelligenceProvider.status(OverlayTranslationSettingsActivity.this,model));
            }
            public void onNothingSelected(AdapterView<?> parent){}
        });
        Button intelligenceDownload=button(getString(R.string.roots_ui_download_selected_intelligence_model));
        content.addView(intelligenceDownload);
        intelligenceDownload.setOnClickListener(v->{
            IntelligenceModel model=IntelligenceModel.values()[intelligence.getSelectedItemPosition()];
            new AlertDialog.Builder(this).setTitle(model.label)
                .setMessage(getString(R.string.roots_ui_download_verified_gguf_weights_for_on, model.terms()))
                .setNeutralButton(R.string.roots_ui_review_terms,(d,w)->startActivity(new Intent(Intent.ACTION_VIEW,android.net.Uri.parse(model.terms()))))
                .setNegativeButton(R.string.roots_ui_cancel,null).setPositiveButton(R.string.roots_ui_agree_and_download,(d,w)->
                    LocalIntelligenceProvider.download(this,model,(message,error)->runOnUiThread(()->{
                        if(!isDestroyed())intelligenceStatus.setText(error==null?message:error);
                    }))).show();
        });
        EditText intelligenceInput=new EditText(this);
        intelligenceInput.setInputType(InputType.TYPE_CLASS_TEXT|InputType.TYPE_TEXT_FLAG_MULTI_LINE);
        intelligenceInput.setFilters(new android.text.InputFilter[]{new android.text.InputFilter.LengthFilter(3000)});
        intelligenceInput.setText(getString(R.string.roots_ui_intelligence_sample_prompt));
        content.addView(intelligenceInput);
        Button intelligenceTest=button(getString(R.string.roots_ui_test_general_intelligence));
        content.addView(intelligenceTest);
        intelligenceTest.setOnClickListener(v->{
            IntelligenceModel model=IntelligenceModel.values()[intelligence.getSelectedItemPosition()];
            intelligenceTest.setEnabled(false);intelligenceStatus.setText(getString(R.string.roots_ui_queued));
            LocalIntelligenceProvider.generate(this,model,intelligenceInput.getText().toString(),new LocalIntelligenceProvider.Result(){
                @Override public void partial(String prefix){runOnUiThread(()->{if(!isDestroyed())StreamText.reveal(intelligenceStatus,prefix);});}
                @Override public void completed(String message,String error){runOnUiThread(()->{
                    if(isDestroyed())return;intelligenceTest.setEnabled(true);intelligenceStatus.setText(error==null?message:error);
                });}
            });
        });
        Button runtimeNeed=button(getString(R.string.roots_ui_resolve_request_through_axon));
        runtimeNeed.setOnClickListener(v->{
            IntelligenceModel model=IntelligenceModel.values()[intelligence.getSelectedItemPosition()];
            String request=intelligenceInput.getText().toString();
            if(request.trim().isEmpty()||request.length()>1500||request.indexOf('<')>=0){intelligenceStatus.setText(getString(R.string.roots_ui_enter_plain_text_up_to_1500));return;}
            AxonRuntime.choose(this,request,plan->{
                runtimeNeed.setEnabled(false);intelligenceTest.setEnabled(false);intelligenceStatus.setText(getString(R.string.roots_ui_preparing_intelligence_and_axon_references));
                LocalIntelligenceProvider.generateWithAxon(this,model,request,plan,new LocalIntelligenceProvider.Result(){
                    @Override public void partial(String prefix){runOnUiThread(()->{if(!isDestroyed())StreamText.reveal(intelligenceStatus,prefix);});}
                    @Override public void completed(String message,String error){runOnUiThread(()->{
                        if(isDestroyed())return;runtimeNeed.setEnabled(true);intelligenceTest.setEnabled(true);intelligenceStatus.setText(error==null?message:error);
                    });}
                });
            },error->intelligenceStatus.setText(error),()->{});
        });content.addView(runtimeNeed);
        Button intelligenceRelease=button(getString(R.string.roots_ui_release_intelligence_memory));
        intelligenceRelease.setOnClickListener(v->LocalIntelligenceProvider.release((message,error)->runOnUiThread(()->{
            if(!isDestroyed())intelligenceStatus.setText(error==null?message:error);
        })));
        content.addView(intelligenceRelease);
        content.addView(intelligenceStatus);
        Button movement=button(getString(R.string.roots_ui_poetic));
        movement.setOnClickListener(view->startActivity(new Intent(this,PoeticMovementActivity.class)));
        content.addView(movement);

        content=RootsUi.section(this,sections,getString(R.string.roots_ui_gemma_flow_analyzer),getString(R.string.roots_ui_flow_detail),false);
        content.addView(text(getString(R.string.roots_ui_flow_help),13,0xFFAAC8D4));
        android.widget.CheckBox observe=new android.widget.CheckBox(this);
        observe.setText(getString(R.string.roots_ui_observe_intelligence_requests_and_advise_hot));observe.setTextColor(0xFFE5EFF4);
        observe.setChecked(ElementFlow.enabled(this));
        observe.setOnCheckedChangeListener((v,checked)->ElementFlow.setEnabled(this,checked));content.addView(observe);
        TextView flowStatus=text(getString(R.string.roots_ui_select_a_model_above_and_run),13,0xFFE5EFF4);
        Button inspectFlow=button(getString(R.string.roots_ui_read_selected_model_flow));
        inspectFlow.setOnClickListener(v->{
            IntelligenceModel chosen=IntelligenceModel.values()[intelligence.getSelectedItemPosition()];
            inspectFlow.setEnabled(false);
            java.util.concurrent.CompletableFuture.supplyAsync(()->ElementFlow.report(this,chosen)).whenComplete((result,error)->runOnUiThread(()->{
                if(isDestroyed())return;inspectFlow.setEnabled(true);flowStatus.setText(error==null ? result : getString(R.string.roots_ui_flow_report_unavailable));
            }));
        });
        content.addView(inspectFlow);
        content.addView(flowStatus);
        Button resetFlow=button(getString(R.string.roots_ui_clear_selected_model_baseline));
        resetFlow.setOnClickListener(v->{
            IntelligenceModel chosen=IntelligenceModel.values()[intelligence.getSelectedItemPosition()];
            new AlertDialog.Builder(this).setTitle(getString(R.string.roots_ui_clear_measured_flow))
                .setMessage(getString(R.string.roots_ui_clears_aggregate_observations_for_1_s, chosen.label))
                .setNegativeButton(R.string.roots_ui_cancel,null).setPositiveButton(R.string.roots_ui_clear,(d,w)->{
                    try{LocalPLaMoTranslationProvider.WORK.execute(()->{
                        try{ElementFlow.clear(this,chosen);runOnUiThread(()->{if(!isDestroyed())flowStatus.setText(getString(R.string.roots_ui_baseline_cleared));});}
                        catch(Exception e){runOnUiThread(()->{if(!isDestroyed())flowStatus.setText(getString(R.string.roots_ui_could_not_clear_baseline));});}
                    });}catch(java.util.concurrent.RejectedExecutionException e){flowStatus.setText(getString(R.string.roots_ui_local_inference_queue_busy));}
                }).show();
        });content.addView(resetFlow);

        content=RootsUi.section(this,sections,"FunctionGemma",getString(R.string.roots_ui_function_detail),false);
        content.addView(text(getString(R.string.roots_ui_function_help),13,0xFFAAC8D4));
        Button functionDownload=button(getString(R.string.roots_ui_download_functiongemma_q8_292_mb));
        content.addView(functionDownload);
        TextView functionStatus=text(getString(R.string.roots_ui_download_the_model_then_test_a),14,0xFFE5EFF4);
        functionDownload.setOnClickListener(v -> new AlertDialog.Builder(this)
            .setTitle(getString(R.string.roots_ui_functiongemma_model_terms))
            .setMessage(getString(R.string.roots_ui_google_gemma_terms_apply_review_https))
            .setNeutralButton(R.string.roots_ui_review_terms,(d,w)->startActivity(new Intent(Intent.ACTION_VIEW,android.net.Uri.parse(LocalFunctionGemmaProvider.TERMS))))
            .setNegativeButton(R.string.roots_ui_cancel,null)
            .setPositiveButton(R.string.roots_ui_agree_and_download,(d,w)->LocalFunctionGemmaProvider.download(this,(message,error)->runOnUiThread(()->functionStatus.setText(error==null?message:error))))
            .show());
        EditText functionInput=new EditText(this);
        functionInput.setTextColor(0xFFE5EFF4);
        functionInput.setHintTextColor(0xFFAAC8D4);
        functionInput.setInputType(InputType.TYPE_CLASS_TEXT|InputType.TYPE_TEXT_FLAG_MULTI_LINE);
        functionInput.setFilters(new android.text.InputFilter[]{new android.text.InputFilter.LengthFilter(FunctionGemmaProtocol.MAX_INPUT)});
        functionInput.setMinLines(2);
        functionInput.setText(getString(R.string.roots_ui_function_sample_prompt));
        content.addView(functionInput);
        Button functionSample=button(getString(R.string.roots_ui_test_functiongemma_operation_proposal));
        content.addView(functionSample);
        functionSample.setOnClickListener(v->{
            functionSample.setEnabled(false);
            functionStatus.setText(getString(R.string.roots_ui_inspecting_the_request_locally));
            LocalFunctionGemmaProvider.propose(this,functionInput.getText().toString(),new LocalFunctionGemmaProvider.Result(){
                @Override public void partial(String prefix){runOnUiThread(()->{if(!isDestroyed())StreamText.reveal(functionStatus,prefix);});}
                @Override public void completed(String message,String error){runOnUiThread(()->{
                    if(isDestroyed())return;
                    functionSample.setEnabled(true);
                    functionStatus.setText(error==null?message:error);
                });}
            });
        });
        Button functionRelease=button(getString(R.string.roots_ui_release_functiongemma_memory));
        content.addView(functionRelease);
        functionRelease.setOnClickListener(v->LocalFunctionGemmaProvider.release(this,(message,error)->runOnUiThread(()->functionStatus.setText(error==null?message:error))));
        content.addView(functionStatus);

        content.addView(text(
            getString(R.string.roots_ui_in_manual_mode_tap_the_button),
            13, 0xFFAAC8D4));
        // Put everyday controls first, leave maintenance and disclosure accessible.
        View translationCard=(View)translation.getParent();
        sections.removeView(translationCard);sections.addView(translationCard,0);
        shell.addView(RootsUi.navigation(this,true));
        RootsUi.styleInputs(this, shell);
        setContentView(shell);
        refreshStatus();
    }

    private void saveTranslationConnection() {
        try {
            if(!bridgeAddress.getText().toString().trim().isEmpty())prefs.setBridgeUrl(bridgeAddress.getText().toString());
            String typed = translationKey.getText().toString().trim();
            if (!typed.isEmpty()) {
                if(!typed.equalsIgnoreCase(OverlayTranslationKeyStore.read(this)))PairedTranslationRoutes.clear(this);
                OverlayTranslationKeyStore.save(this, typed);
                translationKey.setText("");
                translationKey.setHint(getString(R.string.roots_ui_key_saved_securely_leave_blank_to));
            }
            int selected = targetLanguage.getSelectedItemPosition();
            String[] codes = TranslationLanguages.settingCodes();
            if (selected >= 0 && selected < codes.length) prefs.setTargetLanguage(codes[selected]);
            TranslationRuntime.disconnect(); // key, URL or language may have changed
            TranslationRuntime.startCompute(this);
            boolean remembered=FastestComputeRouter.rememberCurrent(this);
            refreshStatus();
            status.setText(getString(R.string.roots_ui_1_s_translation_connection_saved_2, status.getText(), (remembered?" "+getString(R.string.roots_ui_network_remembered):"")));
        } catch (Exception error) {
            status.setText(getString(R.string.roots_ui_could_not_save_translation_settings_1, error.getMessage()));
        }
    }

    private void showConsentDialog() {
        new AlertDialog.Builder(this)
            .setTitle(getString(R.string.roots_ui_allow_x_screen_text_reading))
            .setMessage(getString(R.string.roots_ui_roots_will_inspect_visible_x_text))
            .setNegativeButton(R.string.roots_ui_later, null)
            .setPositiveButton(R.string.roots_ui_i_consent, (dialog, which) -> {
                prefs.setEnabled(true);
                openAndroidSettings();
            })
            .show();
    }

    private void openAndroidSettings() {
        startActivity(new Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS));
    }

    @Override protected void onResume() {
        super.onResume();
        if(prefs.enabled()&&prefs.desktopTranslationEnabled())TranslationRuntime.startCompute(this);
        refreshStatus();
    }

    private void refreshStatus() {
        if (status == null || prefs == null) return;
        boolean on = prefs.enabled();
        boolean granted = accessibilityEnabled();
        String guidance;
        if (granted && !on) {
            guidance = "\n"+getString(R.string.roots_ui_accessibility_consent_missing);
        } else if (on && !granted) {
            guidance = "\n"+getString(R.string.roots_ui_accessibility_service_missing);
        } else if (on) {
            guidance = "\n"+getString(R.string.roots_ui_accessibility_both_enabled);
        } else {
            guidance = "\n"+getString(R.string.roots_ui_accessibility_grant_first);
        }
        status.setText(getString(R.string.roots_ui_in_app_consent_1_s_android, getString(on ? R.string.roots_ui_state_on : R.string.roots_ui_state_off), getString(granted ? R.string.roots_ui_state_on : R.string.roots_ui_state_off), guidance, getString(prefs.desktopTranslationEnabled() ? R.string.roots_ui_state_on : R.string.roots_ui_state_off), getString(OverlayTranslationKeyStore.isConfigured(this) ? R.string.roots_ui_state_saved : R.string.roots_ui_state_missing), (prefs.autoPreview()
                        ? getString(R.string.roots_ui_display_automatic_short)
                        : getString(R.string.roots_ui_display_manual_short)), prefs.bridgeUrl(), RootsStatusText.transport(OverlayTranslationSettingsActivity.this,TranslationRuntime.transportStatus())));
        if (diagnostics != null) {
            diagnostics.setText(OverlayDiagnostics.summary(this));
        }
    }

    private void showPostInspector(){
        XAccessibilityInspector.Snapshot snapshot=XAccessibilityInspector.snapshot();
        AlertDialog.Builder dialog=new AlertDialog.Builder(this,android.R.style.Theme_Material_Dialog_Alert)
            .setTitle(getString(R.string.roots_ui_x_timeline_inspector));
        LinearLayout panel=RootsUi.column(this);
        panel.setBackgroundColor(RootsUi.BG);
        panel.setPadding(dp(16),dp(12),dp(16),dp(12));
        panel.addView(RootsUi.text(this,snapshot.status(),14,RootsUi.TEXT,true));
        panel.addView(RootsUi.text(this,getString(R.string.roots_ui_automatically_records_recent_snapshots_while_local),13,RootsUi.MUTED,false));
        Button copy=button(getString(R.string.roots_ui_copy_report));
        copy.setEnabled(!snapshot.report().isEmpty());
        copy.setAlpha(copy.isEnabled()?1f:0.45f);
        copy.setOnClickListener(v->copyInspectorReport("X timeline report",snapshot.report()));
        panel.addView(copy);
        Button attributes=button(getString(R.string.roots_ui_copy_node_attributes_json));
        attributes.setEnabled(!snapshot.attributes().isEmpty());
        attributes.setAlpha(attributes.isEnabled()?1f:0.45f);
        attributes.setOnClickListener(v->copyInspectorReport("X accessibility node attributes",snapshot.attributes()));
        panel.addView(attributes);
        if(!snapshot.latest().isEmpty()){
            TextView detail=RootsUi.text(this,snapshot.latest(),13,RootsUi.TEXT,false);
            detail.setTypeface(android.graphics.Typeface.MONOSPACE);
            detail.setBackgroundColor(RootsUi.CARD);
            detail.setTextIsSelectable(true);
            detail.setPadding(dp(12),dp(8),dp(12),dp(8));
            ScrollView scroll=new ScrollView(this);
            scroll.setBackgroundColor(RootsUi.CARD);scroll.setFillViewport(true);
            scroll.addView(detail,new ScrollView.LayoutParams(-1,-2));
            int height=Math.min(dp(420),getResources().getDisplayMetrics().heightPixels*45/100);
            panel.addView(scroll,new LinearLayout.LayoutParams(-1,height));
        }
        dialog.setView(panel).setNegativeButton(R.string.roots_ui_close,null);
        dialog.setNeutralButton(R.string.roots_ui_record_90_seconds,(d,w)->{
            if(!prefs.enabled()||!accessibilityEnabled()){
                android.widget.Toast.makeText(this,getString(R.string.roots_ui_enable_roots_x_accessibility_first),android.widget.Toast.LENGTH_LONG).show();return;
            }
            XAccessibilityInspector.arm();
            android.widget.Toast.makeText(this,getString(R.string.roots_ui_scroll_x_normally_then_return_to),android.widget.Toast.LENGTH_LONG).show();
        }).show();
    }

    private void copyInspectorReport(String label,String report){
        android.content.ClipboardManager clipboard=(android.content.ClipboardManager)getSystemService(CLIPBOARD_SERVICE);
        if(clipboard==null||report.isEmpty())return;
        try{
            // Diagnostic reports are plain text, not password/secret clips.
            clipboard.setPrimaryClip(android.content.ClipData.newPlainText(label,report));
            android.widget.Toast.makeText(this,getString(R.string.roots_ui_report_copied),android.widget.Toast.LENGTH_SHORT).show();
        }catch(RuntimeException error){
            android.widget.Toast.makeText(this,getString(R.string.roots_ui_could_not_copy_the_report),android.widget.Toast.LENGTH_LONG).show();
        }
    }

    private boolean accessibilityEnabled() {
        AccessibilityManager am = (AccessibilityManager) getSystemService(ACCESSIBILITY_SERVICE);
        if (am == null) return false;
        for (AccessibilityServiceInfo info :
                am.getEnabledAccessibilityServiceList(AccessibilityServiceInfo.FEEDBACK_ALL_MASK)) {
            if (info.getId() != null &&
                    info.getId().contains("XTranslationAccessibilityService")) return true;
        }
        return false;
    }

    private TextView text(String content, int sp, int color) {
        TextView view = new TextView(this);
        view.setText(content);
        view.setTextColor(color);
        view.setTextSize(sp);
        view.setPadding(0, dp(8), 0, dp(8));
        return view;
    }

    private Button button(String label) {
        Button button = new Button(this);
        button.setText(label);
        button.setAllCaps(false);
        button.setTextColor(Color.WHITE);
        button.setBackground(RootsUi.rounded(this,0xFF164B50,10,0xFF2A7779));
        button.setPadding(dp(12),dp(10),dp(12),dp(10));
        button.setMinHeight(dp(48));
        LinearLayout.LayoutParams layout = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        layout.bottomMargin = dp(8);
        button.setLayoutParams(layout);
        return button;
    }

    private int dp(int px) {
        return Math.round(px * getResources().getDisplayMetrics().density);
    }
}
