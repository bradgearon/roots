package com.wds.sixstars.contextoverlay;

import java.io.EOFException;
import java.io.IOException;
import java.net.ConnectException;
import java.net.NoRouteToHostException;
import java.net.SocketTimeoutException;
import java.security.cert.CertificateException;
import java.security.cert.CertificateExpiredException;
import java.security.cert.CertificateNotYetValidException;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Consumer;
import javax.net.ssl.SSLException;

/** Safe, immutable connection evidence. Never put invitation credentials,
 * arbitrary peer text or exception messages into these records. */
final class MeshConnectionDiagnostics {
    static final String PASS="PASS", FAIL="FAIL", WARN="WARN", SKIP="SKIP";
    static final String[] CONNECTION_STAGES={"Subnet","TCP","TLS","Protocol","Authentication","Inventory"};
    record Check(String stage,String state,String detail,String nextStep,long elapsedMs) {
        Check { elapsedMs=Math.max(0,elapsedMs); }
    }
    record PeerReport(String endpoint,String identity,List<Check> checks) {
        PeerReport { checks=immutable(checks); }
    }
    record Report(long checkedAtMillis,List<Check> localChecks,List<PeerReport> peers) {
        Report { localChecks=immutable(localChecks);peers=immutable(peers); }
    }
    private MeshConnectionDiagnostics(){}
    private static <T> List<T> immutable(List<T> items){return Collections.unmodifiableList(new ArrayList<>(items));}
    static Check check(String stage,String state,String detail,String nextStep){return new Check(stage,state,detail,nextStep,0);}

    /** Only fixed local descriptions are used to construct a failure. Its
     * original cause is deliberately not retained in a user-facing report. */
    static final class Failure extends IOException {
        final Check check;
        Failure(String stage,String detail,String nextStep){
            super(detail);check=new Check(stage,FAIL,detail,nextStep,0);
        }
    }
    static Failure protocolFailure(String code){
        switch(code){
            case "unauthorized": return new Failure("Authentication","The peer rejected the invitation access token.",
                "Copy the current invitation from the intended source. Stable member grants survive listener restarts; older session tokens do not.");
            case "member_required": return new Failure("Authentication","The source requires member-bound network access.","Update Roots on the receiving device.");
            case "member_proof_failed": return new Failure("Authentication","The receiving device could not prove possession of its bound identity.","Check the receiving device identity; do not replace the source certificate.");
            case "unsupported_version": return new Failure("Protocol","The peer does not support this Mesh protocol version.","Update both Roots installations to compatible versions.");
            case "unsupported_operation": return new Failure("Protocol","The peer does not support this request.","Update both Roots installations to compatible versions.");
            case "invalid_request": return new Failure("Protocol","The peer rejected the request format.","Update both Roots installations and test again.");
            case "lotus_encounter_binding_required": return new Failure("Authorization","The leader no longer recognizes your Encounter Axon identity or has blocked it.","Check the existing Roots Encounters connection on both devices; no legacy .axon invitation is required.");
            case "lotus_participant_unbound": return new Failure("Authorization","A selected Axon is not bound on the Lotus leader.","Choose Axons that are already bound on both devices, or reconnect the missing participant.");
            case "lotus_private_binding_required": return new Failure("Authorization","The leader has not bound this phone as a private Axon.","On the leader, open Mesh setup and bind the phone's own Mesh invitation. Do not share its private token publicly.");
            case "lotus_astro_unavailable": return new Failure("Intelligence","The leader's Astro runtime is unavailable.","Start or restart the Roots host on the leader.");
            case "lotus_astro_disabled": return new Failure("Authorization","The leader has not recognized an existing intelligence pairing for this Axon.","Update both Roots installations and check the saved desktop key. A verified existing pairing does not need a separate Astro sharing grant.");
            case "lotus_astro_reciprocal_only": return new Failure("Authorization","The leader is using the old translation-only reciprocity policy.","Update the leader. Cognitive authorization is now independent of translation credit.");
            case "lotus_astro_gpu_headroom": return new Failure("Astro","The selected model does not currently fit in available GPU memory.","Astro will retry; eligible single-node paired work can use the experimental CPU fallback if RAM permits.");
            case "lotus_astro_gpu_memory_unknown": return new Failure("Astro","The leader could not read available GPU memory.","Astro will retry the NVIDIA measurement. Eligible paired work can use native CPU fallback if RAM permits.");
            case "lotus_astro_gpu_utilization": return new Failure("Astro","The shared GPU is busy.","Opportunistic sharing waits for the configured utilization limit; already-paired work does not require an idle GPU.");
            case "lotus_astro_cpu_headroom": case "lotus_astro_ram_headroom": return new Failure("Astro","Waiting for CPU or RAM capacity.","The queued desire retries when resources become available.");
            case "lotus_astro_resource_limit": return new Failure("Astro","Waiting for an available compute slot.","The queued desire retries when the current work finishes.");
            case "lotus_astro_foreground_busy": case "lotus_astro_foreground_unknown": return new Failure("Astro","The leader is protecting foreground work.","The queued desire will retry when the leader admits background work.");
            case "lotus_astro_hardware_stale": return new Failure("Astro","Waiting for a fresh hardware sample.","Check the leader’s Astro hardware monitor if this persists.");
            case "lotus_worker_unbound": return new Failure("Authorization","The selected worker is no longer bound to the leader.","Bind the worker to the leader again before execution.");
            case "lotus_leader_busy": return new Failure("Intelligence","The leader's native inference slot is busy.","The queued work can start when that slot becomes free.");
            case "lotus_invalid_creation": return new Failure("Protocol","The leader rejected the Lotus details or selected participants.","Check the title, objective and mutually bound Axons; retry with the leader alone if needed.");
            case "lotus_creation_capacity": return new Failure("Storage","The leader's Lotus creation limit was reached.","Use an existing Lotus or ask the leader to manage its local journals.");
            case "expression_compute_not_granted": return new Failure("Authorization","The selected Axon has not authorized expression compute.","Use an owner-paired desktop or an explicitly granted private Axon.");
            case "expression_subject_unknown": return new Failure("Expression","Subject not found in the selected dictionary.","Enter a base-form English noun.");
            case "expression_action_unknown": return new Failure("Expression","Action not found in the selected dictionary.","Enter a base-form English verb.");
            case "expression_object_unknown": return new Failure("Expression","Object not found in the selected dictionary.","Enter a base-form English noun.");
            case "expression_invalid_request": return new Failure("Expression","The peer rejected the recipe, input or resource version.","Check the recipe and use the same resource version on both devices.");
            case "expression_unavailable_or_budget": return new Failure("Expression","Expression runtime unavailable or its work budget was exceeded.","Install the expression native library beside the host, or simplify the recipe.");
            case "lotus_compute_not_granted": return new Failure("Authorization","The primary has not granted Lotus compute to this device.","Check your saved intelligence pairing. A knowledge-only binding is not a compute credential; explicitly revoked peers remain denied.");
            case "lotus_model_not_configured": return new Failure("Intelligence","The primary has no configured Lotus model.","Update the leader to the automatic experimental provider resolver.");
            case "lotus_intelligence_need_unmapped": return new Failure("Intelligence","The leader has no local model mapped to this intelligence need.","Set the model in the leader’s intelligence-models.json. The node loads it automatically when work arrives.");
            case "lotus_intelligence_mapping_invalid": return new Failure("Intelligence","The leader’s local intelligence mapping is invalid.","Check intelligence-models.json on that node. Existing Lotus instructions remain queued.");
            case "lotus_native_worker_requires_kv": return new Failure("Intelligence","The selected native-state worker requires a compatible custom KV model.","Map cognitive and native-state needs to matching patched engine/model profiles.");
            case "lotus_resident_unavailable": return new Failure("Intelligence","The configured resident model is unavailable to this node or identity.","Use the local native model mapping or an explicitly authorized resident provider.");
            case "lotus_resident_waiting": return new Failure("Intelligence","Checking the existing Six Stars intelligence provider.","The Lotus stays queued while the local model is starting or temporarily unavailable. No second model is loaded.");
            case "lotus_experimental_engine_missing": return new Failure("Intelligence","The configured engine is missing on the leader.","Set enginePath to the local llama-server executable. Sparse paging requires the patched engine.");
            case "lotus_experimental_model_missing": return new Failure("Intelligence","No compatible native cache model is installed on the leader.","Install or map a Llama, Qwen2, Qwen3 or Gemma 4 text GGUF in the shared AI runtime. Gemma 4 uses exact native slots.");
            case "lotus_cache_mode_unsupported": return new Failure("Intelligence","The mapped model does not support the requested cache mode.","Set cacheMode to auto or exact in the leader intelligence mapping. Gemma 4 does not support experimental sparse paging yet.");
            case "lotus_state_profile_required": return new Failure("Intelligence","Numerical exchange needs a shared state profile.","Set the same stateProfile on both locally configured compatible deployments. Local-only inference does not require it.");
            case "lotus_experimental_provider_invalid": return new Failure("Intelligence","The installed experimental provider could not be resolved.","Check that the locally configured engine/model files still exist and are compatible.");
            case "lotus_unavailable_or_not_authorized": return new Failure("Authorization","This Lotus is unavailable to your authenticated identity.","Check the shared address and private Axon binding.");
            case "unavailable": return new Failure("Receive","The requested published item is no longer available.","Refresh the peer inventory and receive again.");
            default: return new Failure("Protocol","The peer returned an unrecognized error response.","Update both Roots installations and test again.");
        }
    }
    static Check failure(String stage,Throwable error,long elapsedMs){
        if(error instanceof Failure){Check c=((Failure)error).check;return new Check(c.stage(),FAIL,c.detail(),c.nextStep(),elapsedMs);}
        String detail,next;
        if(has(error,CertificateExpiredException.class)){
            detail="The peer certificate has expired according to this device's clock.";
            next="Check the date and time on both devices; renew the peer certificate if it has expired, then copy a new invitation.";
        }else if(has(error,CertificateNotYetValidException.class)){
            detail="The peer certificate is not yet valid according to this device's clock.";
            next="Correct the date and time on both devices and test again.";
        }else if(has(error,CertificateException.class)){
            detail="The peer certificate could not be verified against the invitation identity.";
            next="Copy a fresh invitation directly from the intended peer. Keep certificate verification enabled.";
        }else if(has(error,SocketTimeoutException.class)){
            detail="The connection timed out during "+stage+".";
            next="Keep the other Roots app listening on the same Wi-Fi. Check guest-network isolation and retry.";
        }else if(has(error,NoRouteToHostException.class)){
            detail="No network route to the invited peer is available.";
            next="Connect both devices to the same Wi-Fi subnet and check client isolation or firewall rules.";
        }else if(has(error,ConnectException.class)){
            detail="The TCP connection was rejected or could not be opened.";
            next="Start listening on the other device and copy its current invitation. Check access to TCP port 8233.";
        }else if(has(error,SecurityException.class)){
            detail="Android denied this network operation.";
            next="Check the app's network permissions and device network restrictions, then retry.";
        }else if(has(error,EOFException.class)&&stage.equals("Authentication")){
            detail="Access unconfirmed: the peer closed after TLS without a protocol response.";
            next="An old peer may silently reject an expired invitation; a busy or stopped peer can also close. Copy a fresh invitation and update both devices.";
        }else if(has(error,SSLException.class)){
            detail=stage.equals("TLS")?"The TLS handshake did not complete; invitation-token authentication has not started. "+tlsAlert(error):"The TLS connection ended before the exchange completed.";
            next="Update Roots on the listening peer and check its Local TLS identity result. Restart listening, copy its current invitation, and rebind only if the peer identity changed.";
        }else if(stage.equals("Receive")){
            detail="Published content could not be validated or stored locally.";
            next="Refresh the peer inventory and retry. If this persists, check local storage space and Native Tree availability.";
        }else{
            detail="The connection failed during "+stage+".";
            next=stage.equals("Inventory")||stage.equals("Protocol")?"The peer response was incomplete or incompatible. Update both devices and test again.":
                "Keep the intended peer listening on the same Wi-Fi and test a freshly copied invitation.";
        }
        return new Check(stage,FAIL,detail,next,elapsedMs);
    }
    // Classify known provider alerts without exposing arbitrary exception text.
    private static String tlsAlert(Throwable error){
        for(int depth=0;error!=null&&depth<12;depth++,error=error.getCause()){
            String value=error.getMessage();if(value==null)continue;value=value.toLowerCase(java.util.Locale.ROOT);
            if(value.contains("no suitable certificate")||value.contains("no available authentication scheme")||value.contains("no certificate assigned"))return "TLS provider could not select a server certificate.";
            if(value.contains("signature")||value.contains("private key")||value.contains("keystore"))return "TLS provider reported a certificate-signing or key error.";
            if(value.contains("unknown ca")||value.contains("unknown_ca")||value.contains("bad certificate")||value.contains("bad_certificate")||value.contains("certificate unknown"))return "TLS peer reported a certificate alert.";
            if(value.contains("protocol_version")||value.contains("protocol version")||value.contains("no shared cipher")||value.contains("no cipher suites"))return "TLS provider reported a protocol or cipher negotiation error.";
            if(value.contains("handshake_failure")||value.contains("handshake failure"))return "TLS peer reported a handshake-failure alert.";
            if(value.contains("closed")||value.contains("eof"))return "The peer closed during TLS negotiation.";
        }
        return "No specific provider alert was classified.";
    }
    /** Only retry negotiation failures before token transmission. Never retry a rejected certificate. */
    static boolean canRetryTls12(Throwable error){
        return has(error,SSLException.class)&&!has(error,CertificateException.class)&&!has(error,SocketTimeoutException.class);
    }
    private static boolean has(Throwable error,Class<? extends Throwable> type){
        for(int depth=0;error!=null&&depth<12;depth++,error=error.getCause())if(type.isInstance(error))return true;
        return false;
    }

    /** Mutable only inside one request. Snapshots contain no network objects or
     * credentials; passed elapsed values use a monotonic clock. */
    static final class Trace {
        private final String endpoint,identity;
        private final Map<String,Check> checks=new LinkedHashMap<>();
        private final Consumer<String> progress;
        private String current="Invitation";
        private long started;
        Trace(String endpoint,String identity,Consumer<String> progress){this.endpoint=endpoint;this.identity=identity;this.progress=progress;}
        void add(Check check){checks.put(check.stage(),check);}
        void prepare(){for(String stage:CONNECTION_STAGES)checks.putIfAbsent(stage,check(stage,SKIP,"Not attempted.",""));}
        void begin(String stage,long now){current=stage;started=now;if(progress!=null)progress.accept(endpoint+" · "+stage+"…");}
        void pass(String stage,String detail,long now){
            Check prior=checks.get(stage);long elapsed=(stage.equals(current)?Math.max(0,now-started):0)+(prior==null?0:prior.elapsedMs());
            if(prior!=null&&prior.state().equals(FAIL)){
                add(new Check(stage,WARN,"A later attempt succeeded after: "+prior.detail(),"An earlier failure was observed during this receive. Test again if problems continue.",elapsed));return;
            }
            if(prior!=null&&prior.state().equals(WARN)){add(new Check(stage,WARN,prior.detail(),prior.nextStep(),elapsed));return;}
            add(new Check(stage,PASS,detail,"",elapsed));
        }
        void fail(Throwable error,long now){
            Check c=failure(current,error,Math.max(0,now-started));add(c);
            for(String stage:CONNECTION_STAGES){Check existing=checks.get(stage);if(existing!=null&&existing.state().equals(SKIP))add(check(stage,SKIP,"Not attempted after an earlier failure.",""));}
        }
        boolean failed(){for(Check check:checks.values())if(check.state().equals(FAIL))return true;return false;}
        String currentStage(){return current;}
        PeerReport snapshot(){return new PeerReport(endpoint,identity,new ArrayList<>(checks.values()));}
    }
    /** A saved binding or an open TCP socket alone is not a live Axon. */
    static int connectedPeers(Report report){
        int count=0;
        for(PeerReport peer:report.peers()){
            java.util.Set<String> confirmed=new java.util.HashSet<>();boolean failed=false;
            for(Check check:peer.checks()){
                if(FAIL.equals(check.state()))failed=true;
                if(PASS.equals(check.state())||WARN.equals(check.state()))confirmed.add(check.stage());
            }
            if(!failed&&confirmed.containsAll(java.util.Arrays.asList("TCP","TLS","Protocol","Authentication","Inventory")))count++;
        }
        return count;
    }
    static String failureSummary(Report report){
        for(Check c:report.localChecks())if(c.state().equals(FAIL))return c.stage()+": "+c.detail();
        for(PeerReport p:report.peers())for(Check c:p.checks())if(c.state().equals(FAIL))return p.endpoint()+" · "+c.stage()+": "+c.detail();
        return "No peer inventory was reachable. Run Test connections for details.";
    }
}
