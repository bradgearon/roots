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
            " tok/s · exchange "+peer.exchangeMs+" ms · expires "+new Date(r.expiresUnixMs).toLocaleTimeString()+" · compute disabled";
        }else report.textContent="No fresh peer report.";
        row.append(report);peers.append(row);
      }
      if(!peers.children.length)peers.textContent="No private Axons bound.";
    }catch{peers.textContent="Private Mesh unavailable.";}
  }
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
          line("Live / ordinary active",slots.realtimeActive+" / "+slots.standardActive);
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
      line("Remote compute / public listings", "Not enabled");
      await showPeers(token);
      try {
        const directory=await fetch("http://127.0.0.1:8224/api/tree/v1/mesh/public-footprints",{
          headers:{"X-SixStars-Token":token},cache:"no-store",credentials:"omit",redirect:"error",signal:AbortSignal.timeout(5000)
        });
        if(directory.ok){
          const cards=(await directory.json()).items||[];
          line("Fresh signed public Axon samples",cards.length);
          for(const card of cards)line("Public "+card.owner.slice(0,12),card.links.map(id=>id.slice(0,12)).join(", ")||"No links in sample");
        }
      }catch{/* local-only view remains available */}
    } catch (e) {
      message.textContent = "Local Lotus unavailable. Restart the updated desktop host and refresh.";
    } finally { button.disabled = false; }
  }
  button.addEventListener("click", refresh);
  void refresh();
})();
