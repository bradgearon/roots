// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
"use strict";
(() => {
  const button = document.getElementById("lotusRefresh");
  const details = document.getElementById("lotusDetails");
  const message = document.getElementById("lotusStatus");
  if (!button || !details || !message) return;
  const peers = document.getElementById("astroPeers");
  async function treeRequest(path, token, body) {
    const response = await fetch("http://127.0.0.1:8224/api/tree/v1/mesh/astro" + path, {
      method: body === undefined ? "GET" : "POST",
      headers: {"X-SixStars-Token":token,"Content-Type":"application/json"},
      cache:"no-store",credentials:"omit",redirect:"error",
      body:body===undefined?undefined:JSON.stringify(body),signal:AbortSignal.timeout(20000)
    });
    if (!response.ok) throw new Error("Peer unavailable or grant denied");
    return await response.json();
  }
  async function showPeers(token) {
    if (!peers) return;
    peers.textContent="";
    try {
      const data=await treeRequest("",token);
      for (const peer of data.items || []) {
        if(typeof peer.pin!=="string" || !/^[a-f0-9]{64}$/i.test(peer.pin))continue;
        const row=document.createElement("div");
        row.className="screen-card";
        const title=document.createElement("div");
        title.textContent="Private Axon "+peer.pin.slice(0,12);
        row.append(title);
        const label=document.createElement("label"), checkbox=document.createElement("input");
        checkbox.type="checkbox";checkbox.checked=peer.shareStatus===true;
        label.append(checkbox," Share local Astro model and performance status (not compute)");
        checkbox.addEventListener("change",async()=>{
          checkbox.disabled=true;
          try{await treeRequest("/grant",token,{pin:peer.pin,enabled:checkbox.checked});}
          catch{checkbox.checked=!checkbox.checked;message.textContent="Unable to change Astro grant.";}
          finally{checkbox.disabled=false;}
        });
        row.append(label,document.createElement("br"));
        const probe=document.createElement("button");probe.type="button";probe.textContent="Refresh peer status";
        probe.addEventListener("click",async()=>{
          probe.disabled=true;
          try{await treeRequest("/probe",token,{invitation:peer.pin});await showPeers(token);}
          catch{message.textContent="Peer unavailable, unsupported, or status grant denied.";probe.disabled=false;}
        });
        row.append(probe);
        const report=document.createElement("div"), r=peer.report;
        if(r){
          const fmt=n=>Number.isFinite(n)?n.toFixed(1):"unknown";
          report.textContent="Peer-reported (signed) · "+r.model+" · slots "+(r.backendSlots??"unknown")+
            " · prefill "+fmt(r.performance?.promptTokensPerSecond)+" tok/s · decode "+fmt(r.performance?.outputTokensPerSecond)+
            " tok/s · exchange "+peer.exchangeMs+" ms · expires "+new Date(r.expiresUnixMs).toLocaleTimeString()+" · status only";
        }else report.textContent="No fresh peer report.";
        row.append(report);peers.append(row);
      }
      if(!peers.children.length)peers.textContent="No private Axons bound.";
    }catch{peers.textContent="Private Mesh unavailable.";}
  }
  const byId=id=>document.getElementById(id);
  let computeToken, computePolicy, computeAbort;
  async function computeRequest(path,body,signal){
    const response=await fetch("http://127.0.0.1:8224/api/tree/v1/mesh/"+path,{
      method:body===undefined?"GET":"POST",headers:{"X-SixStars-Token":computeToken,"Content-Type":"application/json"},
      cache:"no-store",credentials:"omit",redirect:"error",
      body:body===undefined?undefined:JSON.stringify(body),signal:signal||AbortSignal.timeout(5000)
    });
    if(!response.ok)throw new Error("Request unavailable ("+response.status+")");
    return await response.json();
  }
  async function showCompute(token){
    computeToken=token;
    try{
      const state=await computeRequest("compute"), presence=await computeRequest("presence");
      await showLive(state.peers||[]);
      const capacity=state.capacity;
      computePolicy=capacity?.policy;
      byId("computeEnabled").checked=computePolicy?.enabled===true;
      byId("computeHeadless").checked=computePolicy?.allowHeadless===true;
      byId("computeReciprocal").checked=computePolicy?.reciprocalOnly===true;
      byId("computeStarter").value=computePolicy?.starterOperations??4;
      byId("computePolicySave").disabled=!computePolicy;
      byId("computeStatus").textContent=(state.available?"Verified translation profile":"No verified remote profile")+
        " · "+(capacity?.reason||"capacity available")+" · incoming "+(capacity?.active??0)+" · durable accepted receipts "+state.retainedReceipts+(state.ledgerWritable?"":" · ledger not writable");
      const list=byId("computePeers");
      const selected=new Set(Array.from(list.querySelectorAll("input[data-recipient]:checked")).map(x=>x.dataset.recipient));
      list.replaceChildren();
      for(const peer of state.peers||[]){
        if(!/^[a-f0-9]{64}$/.test(peer.pin))continue;
        const row=document.createElement("div");row.className="screen-card";
        const p=(presence.items||[]).find(x=>x.pin===peer.pin);
        const title=document.createElement("div");
        title.textContent=peer.pin.slice(0,12)+" · "+(p?.fresh&&p.listening?"fresh signed presence":"presence unknown or expired");
        const allow=document.createElement("input");allow.type="checkbox";allow.checked=peer.grant;
        const label=document.createElement("label");label.append(allow," Let this Axon request compute");
        allow.addEventListener("change",async()=>{
          allow.disabled=true;
          try{await computeRequest("compute/grant",{pin:peer.pin,enabled:allow.checked});}
          catch{allow.checked=!allow.checked;byId("computeStatus").textContent="Unable to change compute grant.";}
          finally{allow.disabled=false;}
        });
        const recipient=document.createElement("input");recipient.type="checkbox";recipient.dataset.recipient=peer.pin;recipient.checked=selected.has(peer.pin);
        const send=document.createElement("label");send.append(recipient," Allow this explicit batch to send text to this Axon");
        const credit=document.createElement("div");const counts=peer.contribution||{};
        credit.textContent="Provided "+(counts.provided??0)+" · received "+(counts.received??0)+" · local reciprocal balance "+(counts.balance??0)+(peer.reciprocalEligible?"":" · incoming reciprocity unavailable");
        row.append(title,credit,label,document.createElement("br"),send);list.append(row);
      }
    }catch{byId("computeStatus").textContent="Private compute controls unavailable.";}
  }
  async function showLive(peers){
    try{
      const state=await computeRequest("lotus/live");
      byId("liveEnabled").checked=state.policy.enabled;
      byId("livePreferRemote").checked=state.policy.preferRemote;
      byId("liveBudget").value=state.policy.remoteBudgetMs;
      const list=byId("livePeers");list.replaceChildren();
      for(const p of peers){
        if(!/^[0-9a-f]{64}$/.test(p.pin))continue;
        const row=document.createElement("label"),cb=document.createElement("input");
        cb.type="checkbox";cb.dataset.livePeer=p.pin;cb.checked=(state.policy.peers||[]).includes(p.pin);
        row.append(cb," Allow live text to "+p.pin.slice(0,12));list.append(row,document.createElement("br"));
      }
      byId("liveStatus").textContent=state.address+" · "+(state.active?"active":"dormant")+" · "+state.outstanding+" needs · "+
        state.routes.length+" warm peers · "+state.remoteAccepted+" remote / "+state.localAccepted+" local";
      const history=byId("liveHistory");history.replaceChildren();
      for(const h of state.history||[]){
        const row=document.createElement("div");
        row.textContent=h.peer.slice(0,12)+" · observed "+h.accepted+" accepted / "+h.failed+" failed · "+
          h.observedMs.toFixed(1)+" ms rolling result latency · advertised "+h.decode.toFixed(1)+" tok/s";
        history.append(row);
      }
      for(const p of state.incoming||[]){
        const row=document.createElement("div");row.textContent="Incoming Lotus "+p.lotus+" · "+p.demand+" outstanding needs";history.append(row);
      }
    }catch{byId("liveStatus").textContent="Live Lotus unavailable.";}
  }
  byId("liveSave")?.addEventListener("click",async()=>{
    const button=byId("liveSave");button.disabled=true;
    try{
      const peers=Array.from(byId("livePeers").querySelectorAll("input[data-live-peer]:checked")).map(x=>x.dataset.livePeer);
      await computeRequest("lotus/live",{enabled:byId("liveEnabled").checked,peers,remoteBudgetMs:Number(byId("liveBudget").value),preferRemote:byId("livePreferRemote").checked});
      await showCompute(computeToken);
    }catch{byId("liveStatus").textContent="Unable to apply live policy. Select bound private Axons and a valid budget.";}
    finally{button.disabled=false;}
  });
  byId("computePolicySave")?.addEventListener("click",async()=>{
    if(!computePolicy)return;
    const save=byId("computePolicySave");save.disabled=true;
    try{
      await computeRequest("compute/policy",{...computePolicy,enabled:byId("computeEnabled").checked,allowHeadless:byId("computeHeadless").checked,reciprocalOnly:byId("computeReciprocal").checked,starterOperations:Number(byId("computeStarter").value)});
      await showCompute(computeToken);
    }catch{byId("computeStatus").textContent="Unable to apply policy.";save.disabled=false;}
  });
  byId("computeBrowse")?.addEventListener("click",async()=>{
    if(!computeToken)return;
    const button=byId("computeBrowse");button.disabled=true;
    try{
      const peers=Array.from(byId("computePeers").querySelectorAll("input[data-recipient]:checked")).map(x=>x.dataset.recipient);
      const offers=await computeRequest("compute/offers",{peers},AbortSignal.timeout(12000));
      byId("computeOffers").replaceChildren();
      for(const offer of offers.items||[]){
        const row=document.createElement("div");row.textContent=offer.pin.slice(0,12)+": "+
          (offer.eligible?offer.available+" conditional slots · prefill "+(offer.prefill??0).toFixed(1)+" · decode "+(offer.decode??0).toFixed(1)+" tok/s · exchange "+(offer.exchangeMs??0).toFixed(0)+" ms":"No authorized compatible offer");
        byId("computeOffers").append(row);
      }
    }catch{byId("computeOffers").textContent="Offers unavailable.";}finally{button.disabled=false;}
  });
  byId("directoryRelay")?.addEventListener("change",async()=>{
    const toggle=byId("directoryRelay");toggle.disabled=true;
    try{await computeRequest("public-footprints/relay",{enabled:toggle.checked});}
    catch{toggle.checked=!toggle.checked;message.textContent="Unable to change public relay preference.";}
    finally{toggle.disabled=false;}
  });
  byId("computeRun")?.addEventListener("click",async()=>{
    if(computeAbort||!computeToken)return;
    const texts=byId("computeInput").value.split(/\\r?\\n/).filter(x=>x.trim());
    const peers=Array.from(byId("computePeers").querySelectorAll("input[data-recipient]:checked")).map(x=>x.dataset.recipient);
    const ms=Number(byId("computeDeadline").value)*1000;
    if(!texts.length||texts.length>32||!Number.isInteger(ms)||ms<1000||ms>60000){
      byId("computeResult").textContent="Enter 1–32 nonempty texts and a 1–60 second deadline.";return;
    }
    const controller=new AbortController();computeAbort=controller;
    byId("computeRun").disabled=true;byId("computeCancel").disabled=false;
    byId("computeResult").textContent="Executing explicit batch…";
    try{
      const result=await computeRequest("lotus/translate",{texts,peers,sourceLang:byId("computeSource").value.trim().toLowerCase(),
        targetLang:byId("computeTarget").value.trim().toLowerCase(),maxTokens:128,deadlineMs:ms,
        localFallback:byId("computeFallback").checked},AbortSignal.any([controller.signal,AbortSignal.timeout(ms+5000)]));
      byId("computeResult").textContent=result.remoteAccepted+" remote / "+result.localAccepted+" local accepted\\n"+
        result.items.map(i=>(i.index+1)+". "+(i.translation??i.error)+" ["+(i.provider==="local"?"local":i.provider?.slice(0,12)??"none")+", attempt "+i.attempt+"]").join("\\n");
    }catch(e){byId("computeResult").textContent=controller.signal.aborted?"Cancelled.":"Batch unavailable or deadline reached.";}
    finally{computeAbort=null;byId("computeRun").disabled=false;byId("computeCancel").disabled=true;}
  });
  byId("computeCancel")?.addEventListener("click",()=>computeAbort?.abort());
  async function refresh() {
    if (location.href.split(/[?#]/)[0] !== chrome.runtime.getURL("tree.html")) return;
    button.disabled = true;
    details.textContent = "";
    message.textContent = "Reading local Lotus…";
    try {
      const {token} = await chrome.storage.local.get(["token"]);
      if (typeof token !== "string" || !/^[0-9a-f]{64}$/i.test(token)) {
        message.textContent = "Configure the desktop key in Roots first.";
        return;
      }
      const response = await fetch("http://127.0.0.1:8224/api/lotus/v1/local", {
        headers: {"X-SixStars-Token": token}, cache: "no-store", credentials: "omit",
        redirect: "error", signal: AbortSignal.timeout(5000)
      });
      if (!response.ok) throw new Error("HTTP " + response.status);
      const data = await response.json();
      const s = data.lotus;
      if (!s || s.scope !== "local") throw new Error("Unexpected Lotus status");
      message.textContent = "Local Surface translation · runtime observations since host start";
      const line = (label, value) => {
        const row = document.createElement("div");
        row.textContent = label + ": " + value;
        details.append(row);
      };
      line("Address", s.address);
      line("Capability", s.capability);
      line("Active requests", s.active + " / " + s.maxInFlight);
      line("Completed", s.completed);
      line("Failed / cancelled / capacity rejected", [s.failed,s.cancelled,s.rejected].join(" / "));
      line("Last completion", s.lastCompletedUnixMs > 0 ? new Date(s.lastCompletedUnixMs).toLocaleString() : "None yet");
      if (Array.isArray(s.latencyUpperMs) && Array.isArray(s.latencyCounts)) {
        const counts = s.latencyCounts;
        const total = counts.reduce((a,b)=>a+b,0);
        if (total > 0) {
          let sum=0;
          let i=counts.findIndex(n=>(sum+=n)>=Math.ceil(total*0.95));
          line("Approximate p95 provider duration", i >= s.latencyUpperMs.length ? "> 5000 ms" : "≤ " + s.latencyUpperMs[i] + " ms (bucket)");
        }
      }
      const astro=data.astro;
      if(astro){
        const p=astro.profile, perf=astro.performance, hw=astro.hardware;
        const fmt=n=>Number.isFinite(n)?n.toFixed(1):"unknown";
        line("Model profile",p.model+" · "+p.backend+" · "+p.runtime);
        line("Reported backend slots",p.backendSlots??"unknown");
        if(astro.operationCapacity){
          const slots=astro.operationCapacity;
          line("Shared operation capacity",slots.active+" / "+slots.capacity+"; "+slots.reservedRealtime+" reserved for live translation");
          line("Live / ordinary / remote active",slots.realtimeActive+" / "+slots.standardActive+" / "+(slots.remoteActive??0));
        }
        line("Prefill / decode",fmt(perf.promptTokensPerSecond)+" / "+fmt(perf.outputTokensPerSecond)+" tok/s");
        line("Timing sample weight",perf.samples+" (bounded rolling aggregate)");
        line("Timing last observed",perf.observedUnixMs?new Date(perf.observedUnixMs).toLocaleString():"not reported");
        line("Retained exact-profile history",astro.retained?"Enabled":"Unavailable for unverified profile");
        const fresh=hw&&Date.now()-hw.observedUnixMs>=-5000&&Date.now()-hw.observedUnixMs<30000;
        if(fresh){
          line("CPU logical processors",hw.logicalCpuCount);
          line("Available physical RAM",Number.isFinite(hw.availableRamBytes)?fmt(hw.availableRamBytes/1073741824)+" GiB":"unknown");
          for(const g of hw.gpus||[])line("GPU "+g.index,g.freeMiB+" / "+g.totalMiB+" MiB free · "+g.utilizationPercent+"% utilization");
          if(!hw.gpus?.length)line("GPU memory / utilization","unknown");
        }else line("Hardware sample","unavailable or stale");
      }
      line("Private remote serving policy",data.remoteEnabled?"Enabled (individual grants and resource admission required)":"Off");
      line("Public remote compute","Not enabled");
      await showPeers(token);
      await showCompute(token);
      try {
        const directory=await fetch("http://127.0.0.1:8224/api/tree/v1/mesh/public-footprints",{
          headers:{"X-SixStars-Token":token},cache:"no-store",credentials:"omit",redirect:"error",signal:AbortSignal.timeout(5000)
        });
        if(directory.ok){
          const publicDirectory=await directory.json();
          const cards=publicDirectory.items||[];byId("directoryRelay").checked=publicDirectory.relayEnabled===true;
          line("Fresh signed public Axon samples",cards.length);
          for(const card of cards)line((card.relayed?"Relayed public ":"Direct public ")+card.owner.slice(0,12),card.links.map(id=>id.slice(0,12)).join(", ")||"No links in sample");
        }
      }catch{/* local-only view remains available */}
    } catch (e) {
      message.textContent = "Local Lotus unavailable. Restart the updated desktop host and refresh.";
    } finally { button.disabled = false; }
  }
  button.addEventListener("click", refresh);
  void refresh();
})();
