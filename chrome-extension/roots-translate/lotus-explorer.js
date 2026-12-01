// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
"use strict";
(() => {
  const button = document.getElementById("lotusRefresh");
  const details = document.getElementById("lotusDetails");
  const message = document.getElementById("lotusStatus");
  if (!button || !details || !message) return;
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
      line("Remote compute / public listings", "Not enabled");
    } catch (e) {
      message.textContent = "Local Lotus unavailable. Restart the updated desktop host and refresh.";
    } finally { button.disabled = false; }
  }
  button.addEventListener("click", refresh);
  void refresh();
})();
