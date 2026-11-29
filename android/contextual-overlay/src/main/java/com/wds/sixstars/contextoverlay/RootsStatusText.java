package com.wds.sixstars.contextoverlay;

import android.content.Context;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/** Render known application-owned status values at the UI boundary.
 * Never translate protocol fields, identifiers, user text, or stored knowledge.
 * Unknown provider/diagnostic text remains verbatim. */
final class RootsStatusText {
    private RootsStatusText() {}
    static String fixed(Context c,String value){
        if(value==null)return "";
        return switch(value){
            case "Waiting to start" -> c.getString(R.string.roots_ui_waiting_to_start);
            case "No encounter yet" -> c.getString(R.string.roots_ui_no_encounter_yet);
            case "Wi-Fi Axon exchange" -> c.getString(R.string.roots_ui_wifi_axon_exchange);
            case "On · discovering Axons" -> c.getString(R.string.roots_ui_discovering_axons);
            case "Start deferred by Android · resumes when Roots opens" -> c.getString(R.string.roots_ui_android_deferred_start);
            case "Could not start nearby exchange" -> c.getString(R.string.roots_ui_nearby_start_failed);
            case "On · waiting for Bluetooth" -> c.getString(R.string.roots_ui_waiting_bluetooth);
            case "Starting nearby discovery" -> c.getString(R.string.roots_ui_starting_discovery);
            case "On · discovering and publishing" -> c.getString(R.string.roots_ui_discovering_publishing);
            case "On · discovering (publisher unavailable)" -> c.getString(R.string.roots_ui_discovering_no_publisher);
            case "On · publishing" -> c.getString(R.string.roots_ui_publishing_on);
            case "Nearby attempt interrupted · retrying automatically" -> c.getString(R.string.roots_ui_nearby_retry);
            case "Authenticating nearby Axon" -> c.getString(R.string.roots_ui_authenticating_axon);
            case "Exchanging published Axons" -> c.getString(R.string.roots_ui_exchanging_axons);
            case "On · waiting for Android to resume service" -> c.getString(R.string.roots_ui_waiting_android_service);
            case "Waiting to restore listener" -> c.getString(R.string.roots_ui_listener_waiting_restore);
            case "Starting listener" -> c.getString(R.string.roots_ui_listener_starting);
            case "Restoring listener" -> c.getString(R.string.roots_ui_listener_restoring);
            case "Waiting for direct Wi-Fi" -> c.getString(R.string.roots_ui_listener_waiting_wifi);
            case "Listening on Wi-Fi" -> c.getString(R.string.roots_ui_listener_listening_wifi);
            case "Sharing Tree graph on Wi-Fi" -> c.getString(R.string.roots_ui_sharing_tree_wifi);
            case "Not serving" -> c.getString(R.string.roots_ui_not_serving);
            case "Direct Wi-Fi is the active network." -> c.getString(R.string.roots_ui_network_wifi_active);
            case "Android network information is unavailable." -> c.getString(R.string.roots_ui_network_android_unavailable);
            case "There is no active network." -> c.getString(R.string.roots_ui_network_none);
            case "The active network is a VPN; Mesh requires a direct Wi-Fi route." -> c.getString(R.string.roots_ui_network_vpn);
            case "Wi-Fi is not the active network used by Roots Mesh." -> c.getString(R.string.roots_ui_network_wifi_inactive);
            case "No desktop intelligence connection test yet." -> c.getString(R.string.roots_ui_intelligence_no_test);
            case "Connection settings changed; test the saved desktop connection." -> c.getString(R.string.roots_ui_intelligence_connection_changed);
            case "On-device PLaMo" -> c.getString(R.string.roots_ui_plamo_on_device);
            case "Paired desktop PLaMo" -> c.getString(R.string.roots_ui_plamo_paired_desktop);
            case "Desktop route unavailable" -> c.getString(R.string.roots_ui_desktop_route_unavailable);
            case "falling back to phone" -> c.getString(R.string.roots_ui_fallback_phone);
            case "Desktop permission off" -> c.getString(R.string.roots_ui_desktop_permission_off);
            case "No active Wi-Fi" -> c.getString(R.string.roots_ui_no_wifi);
            case "Desktop TLS connection key required" -> c.getString(R.string.roots_ui_desktop_tls_key_required);
            case "Network not remembered" -> c.getString(R.string.roots_ui_network_not_remembered);
            case "Paired desktop preferred" -> c.getString(R.string.roots_ui_desktop_preferred);
            case "Desktop" -> c.getString(R.string.roots_ui_desktop_device);
            case "Phone" -> c.getString(R.string.roots_ui_phone_device);
            case "Desktop · LLM" -> c.getString(R.string.roots_ui_desktop_llm);
            case "Phone · CPU" -> c.getString(R.string.roots_ui_phone_cpu);
            case "Phone · Vulkan" -> c.getString(R.string.roots_ui_phone_vulkan);
            case "Completed" -> c.getString(R.string.roots_ui_history_completed);
            case "Failed" -> c.getString(R.string.roots_ui_history_failed);
            case "Interrupted" -> c.getString(R.string.roots_ui_history_interrupted);
            case "Running" -> c.getString(R.string.roots_ui_history_running);
            case "Queued" -> c.getString(R.string.roots_ui_history_queued);
            case "Translation" -> c.getString(R.string.roots_ui_history_translation);
            case "Intelligence sample" -> c.getString(R.string.roots_ui_history_intelligence_sample);
            case "General intelligence · paired desktop" -> c.getString(R.string.roots_ui_history_paired_intelligence);
            case "Waiting for desktop" -> c.getString(R.string.roots_ui_history_waiting_desktop);
            case "Desktop intelligence completed" -> c.getString(R.string.roots_ui_history_desktop_completed);
            case "Desktop intelligence failed" -> c.getString(R.string.roots_ui_history_desktop_failed);
            case "Local generation completed" -> c.getString(R.string.roots_ui_history_generation_completed);
            case "Local generation failed" -> c.getString(R.string.roots_ui_history_generation_failed);
            case "Off" -> c.getString(R.string.roots_ui_off);
            case "Sharing off" -> c.getString(R.string.roots_ui_sharing_off);
            case "Outside X; overlays hidden" -> c.getString(R.string.roots_ui_scan_outside_x);
            case "In-app consent OFF" -> c.getString(R.string.roots_ui_scan_consent_off);
            case "X active; post detail heading found, no body text" -> c.getString(R.string.roots_ui_scan_heading_only);
            case "X active; no eligible visible text found" -> c.getString(R.string.roots_ui_scan_no_text);
            case "X active; post detail text found" -> c.getString(R.string.roots_ui_scan_post_detail);
            case "X active; candidate text found" -> c.getString(R.string.roots_ui_scan_candidate);
            case "Accessibility service stopped" -> c.getString(R.string.roots_ui_scan_service_stopped);
            case "unknown" -> c.getString(R.string.roots_ui_unknown_status);
            case "TLS" -> c.getString(R.string.roots_ui_tls_label);
            case "New binding" -> c.getString(R.string.roots_ui_new_binding);
            case "Binding refreshed" -> c.getString(R.string.roots_ui_binding_refreshed);
            default -> value;
        };
    }
    static String transport(Context c,String value){
        if(value==null)return "";
        // Exact status segments, not a general text translation mechanism.
        String[] parts=value.split(" · ",-1);
        for(int i=0;i<parts.length;i++)parts[i]=fixed(c,parts[i]);
        return String.join(" · ",parts);
    }
    private static final Pattern INVENTORY=Pattern.compile("^(Wi-Fi TLS|Bluetooth|Wi-Fi|New binding · Bluetooth|Binding refreshed · Bluetooth|New binding · Wi-Fi|Binding refreshed · Wi-Fi) · Inventory current · ([0-9]+) unchanged partitions skipped · peer offers ([0-9]+) · local offers ([0-9]+) · ([0-9]+) (received|sent) · ([0-9]+) (sent|received)$");
    static String encounterResult(Context c,String value){
        if(value==null)return "";
        Matcher m=INVENTORY.matcher(value);
        if(m.matches()&&!m.group(6).equals(m.group(8))){
            try{
                return transport(c,m.group(1))+" · "+c.getString(m.group(6).equals("received")?R.string.roots_ui_inventory_current_summary:R.string.roots_ui_inventory_current_summary_reverse,
                    Long.parseLong(m.group(2)),Long.parseLong(m.group(3)),Long.parseLong(m.group(4)),Long.parseLong(m.group(5)),Long.parseLong(m.group(7)));
            }catch(NumberFormatException ignored){}
        }
        return fixed(c,value);
    }
    private static final Pattern TLS=Pattern.compile("^Pinned TLS loopback handshake passed: ([A-Za-z0-9., _-]+)\\. Persistent identity ([0-9a-fA-F]{12})…\\.( TLS identity upgraded\\. Share the new invitation and update the receiver's Axon binding once\\.)?$");
    static String tls(Context c,String value){
        if(value==null)return "";
        Matcher m=TLS.matcher(value);
        if(!m.matches())return fixed(c,value);
        return c.getString(R.string.roots_ui_tls_identity_verified,m.group(1),m.group(2))+(m.group(3)==null?"":" "+c.getString(R.string.roots_ui_tls_identity_upgraded));
    }
}
