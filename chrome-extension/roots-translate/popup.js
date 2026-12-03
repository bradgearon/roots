const el = id => document.getElementById(id);
const status = message => { el("status").textContent = message; };
function keyRoutes(key){
  if(typeof key!=="string"||key.length>256)return null;
  const [identity,hints,...extra]=key.toLowerCase().split("@");
  if(extra.length||!/^[0-9a-f]{64}(?::[0-9a-f]{64})?$/.test(identity))return null;
  const routes=hints===undefined?[]:hints.split(",");
  if(routes.length>4||routes.length&&!identity.includes(":"))return null;
  for(const host of routes){
    if(!/^\d{1,3}(\.\d{1,3}){3}$/.test(host))return null;
    const a=host.split(".").map(Number);
    if(a.some((n,i)=>n>255||String(n)!==host.split(".")[i])||
      !(a[0]===10||a[0]===172&&a[1]>=16&&a[1]<=31||a[0]===192&&a[1]===168))return null;
  }
  return [...new Set(routes)];
}
function validKey(key){return keyRoutes(key)!==null;}
function authorizeRoutes(routes){
  // Chrome requires an explicit click to grant optional host permissions.
  if(!routes.length)return Promise.resolve(true);
  return chrome.permissions.request({origins:routes.map(ip=>"http://"+ip+"/*")}).catch(()=>false);
}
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
        roots_host_not_found:"No matching Roots desktop found. Check the private network and mDNS. If multicast is blocked, copy get-key.cmd --surface on the desktop and save it here.",
        multiple_matching_hosts:"Several hosts use this key. Paste the combined key from get-key.cmd to select the desktop.",
        roots_discovery_timeout:"Discovery timed out. Check the desktop and Private-network firewall.",
        roots_auth_rejected:"The discovered desktop rejected this key.",
        roots_local_network_denied:"Local-network access is blocked. Allow it in Chrome or Edge for Roots and retry.",
        roots_browser_quic_unavailable:"The desktop answered, but its secure browser transport could not start. Check the Roots host console.",
        roots_browser_tls_unreachable:"Desktop identity verified, but QUIC/TLS is unreachable. Allow UDP 8226 on the desktop Private network."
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
  const routes=keyRoutes(token);
  if(routes===null)return status("Paste the Roots key from get-key.cmd (or get-key.cmd --surface).");
  const permission=await authorizeRoutes(routes);
  const before=await chrome.storage.local.get("token");
  if(before.token?.toLowerCase().split("@")[0]!==token.split("@")[0])await chrome.storage.local.remove("hostBinding");
  await chrome.storage.local.set({
    token, targetLang:el("target").value, autoTranslate:el("auto").checked
  });
  await refreshConnection(true);
  if(!permission)status(el("status").textContent+" Direct-route permission was not granted; automatic name discovery remains enabled.");
  refreshTree();
});
el("ping").addEventListener("click", async()=>{
  const routes=keyRoutes(el("token").value.trim());
  if(routes)await authorizeRoutes(routes);
  await refreshConnection(true);refreshTree();
});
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
