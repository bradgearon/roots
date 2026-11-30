const el = id => document.getElementById(id);
const status = message => { el("status").textContent = message; };
function validKey(key){return /^[a-f0-9]{64}(?::[a-f0-9]{64})?$/i.test(key);}
async function refreshConnection(force=false){
  status("Finding Roots with your saved key…");
  el("ping").disabled=true;
  try{
    const answer=await chrome.runtime.sendMessage({type:"sixStarsHealth",force});
    if(answer?.ok){
      status(answer.transport==="lan-webtransport"
        ? "Bound to "+answer.host+" · secure LAN"+(answer.treeAvailable?"":" · translation only")
        : "Connected to Roots on this PC.");
    }else{
      const errors={
        configure_token:"Enter your Roots key.",
        browser_transport_unavailable:"This browser does not support the secure LAN transport. Update Chrome or Edge.",
        invalid_host_identity:"The discovered desktop does not match your saved key or identity.",
        roots_host_not_found:"No matching Roots desktop found. Start Roots and check both PCs are on the same private network.",
        multiple_matching_hosts:"Several hosts use this key. Paste the combined key from get-key.cmd to select the desktop.",
        roots_discovery_timeout:"Discovery timed out. Check the desktop and Private-network firewall.",
        roots_auth_rejected:"The discovered desktop rejected this key."
      };
      status(errors[answer?.error]||"Roots unavailable. Check the desktop, local-network permission and Private-network firewall.");
    }
  }catch{status("Roots connection unavailable.");}
  finally{el("ping").disabled=false;}
}
chrome.storage.local.get(["token","targetLang","autoTranslate"], settings => {
  el("token").value = settings.token || "";
  el("target").value = settings.targetLang || "en";
  el("auto").checked = settings.autoTranslate !== false;
  if(validKey(settings.token||""))void refreshConnection();
});
el("save").addEventListener("click", async () => {
  const token = el("token").value.trim().toLowerCase();
  if (!validKey(token)) return status("Paste the 64-character key or combined key from get-key.cmd.");
  const before=await chrome.storage.local.get("token");
  if(before.token?.toLowerCase()!==token)await chrome.storage.local.remove("hostBinding");
  await chrome.storage.local.set({
    token, targetLang:el("target").value, autoTranslate:el("auto").checked
  });
  await refreshConnection(true);
  refreshTree();
});
el("ping").addEventListener("click", async()=>{await refreshConnection(true);refreshTree();});
el("forget").addEventListener("click",async()=>{
  await chrome.storage.local.remove("hostBinding");
  status("Saved desktop identity removed. Your key is retained. Select Discover / reconnect.");
});

async function treeCommand(operation, values={}) {
  try{return await chrome.runtime.sendMessage({type:"rootsTreeCommand",operation,...values});}
  catch{return {ok:false,error:"Tree unavailable"};}
}
async function refreshTree(){
  const answer=await treeCommand("status");
  el("capture").disabled=!answer?.ok;
  el("capture").checked=answer?.ok&&answer.capture===true;
  el("treeStatus").textContent=answer?.ok
    ? answer.count+" fragments · "+(answer.mesh?.listening?"Mesh listening":"Mesh off")
    : answer?.error==="tree_lan_disabled"
      ? "The desktop Tree is unavailable. Check that Roots started normally."
      : "Tree unavailable. Check the Roots connection.";
}
el("capture").addEventListener("change",async()=>{
  const enabled=el("capture").checked;
  el("capture").disabled=true;
  const answer=await treeCommand("capture",{enabled});
  if(!answer?.ok)status("Could not change capture. Check the host connection.");
  await refreshTree();
});
el("tree").addEventListener("click",()=>chrome.tabs.create({url:chrome.runtime.getURL("tree.html")}));
refreshTree();
