// The X page/content script never receives the key. Only this extension
// service worker talks to the desktop translation gateway.
chrome.storage.local.setAccessLevel({ accessLevel: "TRUSTED_CONTEXTS" }).catch(console.warn);

const HTTP_BASE = "http://127.0.0.1:8224/api/translation/v1";
const SOCKET_URL = "ws://127.0.0.1:8224/api/translation/v1/socket";
const ALLOWED_HOSTS = new Set(["x.com", "twitter.com"]);
const REQUEST_TIMEOUT_MS = 95000;
const HANDSHAKE_TIMEOUT_MS = 2500;
const PING_INTERVAL_MS = 20000; // Chrome 116+: keeps the MV3 worker active.

const activeRequests = new Map();       // tab/frame/request -> AbortController
const pendingSocketCalls = new Map();   // multiplexed socket id -> callbacks
let socket = null;
let socketToken = null;
let socketAuthenticated = false;
let socketConnection = null;
let heartbeat = null;
let socketSequence = 0;

function requestKey(sender, requestId) {
  return String(sender.tab?.id ?? -1) + ":" + String(sender.frameId ?? 0) + ":" + requestId;
}
function isAllowedXSender(sender) {
  try { return ALLOWED_HOSTS.has(new URL(sender.url).hostname); }
  catch { return false; }
}
function keyParts(value) {
  if (typeof value !== "string" || !/^[0-9a-f]{64}(?::[0-9a-f]{64})?$/i.test(value)) return null;
  const [token,pin] = value.toLowerCase().split(":");
  return {token,pin:pin||null};
}
function validToken(value) { return keyParts(value)!==null; }
async function keyHash(key) {
  const hash=await crypto.subtle.digest("SHA-256",new TextEncoder().encode(key.toLowerCase()));
  return Array.from(new Uint8Array(hash),b=>b.toString(16).padStart(2,"0")).join("");
}
async function bindingFor(key) {
  const {hostBinding}=await chrome.storage.local.get("hostBinding");
  return hostBinding?.keyHash===await keyHash(key) && /^[0-9a-f]{64}$/.test(hostBinding.pin||"")
    ? hostBinding : null;
}

// Browser workers cannot perform UDP/mDNS or pin a self-signed LAN cert.
// Native messaging carries the same socket frames to the Windows helper;
// only that helper opens the authenticated, pinned TLS connection.
class NativeRootsSocket {
  constructor(config) {
    this.nativeBridge=true;
    this.readyState=WebSocket.CONNECTING;
    this.config=config;
    this.treeCalls=new Map();
    this.sequence=0;
    this.port=chrome.runtime.connectNative("io.roots.browser_bridge");
    this.port.onMessage.addListener(message=>{
      if(message?.type==="treeResult") {
        const pending=this.treeCalls.get(message.id);
        if(pending) {
          this.treeCalls.delete(message.id);
          clearTimeout(pending.timer);
          const result=message.result||{};
          pending.resolve({...result,ok:message.httpOk!==false&&result.ok!==false,
            error:result.error||(message.httpOk===false?"tree_request_failed":undefined)});
        }
        return;
      }
      this.onmessage?.({data:JSON.stringify(message)});
    });
    this.port.onDisconnect.addListener(()=>{
      const detail=chrome.runtime.lastError?.message||"";
      this.error=/not found|not registered|access.*forbidden/i.test(detail)
        ?"browser_bridge_not_installed":"roots_bridge_disconnected";
      this.closed();
    });
    queueMicrotask(()=>{
      if(this.readyState!==WebSocket.CONNECTING)return;
      this.readyState=WebSocket.OPEN;
      this.onopen?.();
    });
  }
  send(data) {
    if(this.readyState!==WebSocket.OPEN)throw new Error("roots_bridge_disconnected");
    const message=JSON.parse(data);
    this.port.postMessage(message.type==="auth"
      ? {...message,...this.config}:message);
  }
  closed() {
    if(this.readyState===WebSocket.CLOSED)return;
    this.readyState=WebSocket.CLOSED;
    for(const pending of this.treeCalls.values()) {
      clearTimeout(pending.timer);
      pending.resolve({ok:false,error:"tree_service_unavailable"});
    }
    this.treeCalls.clear();
    this.onclose?.();
  }
  close() {
    try{this.port.disconnect();}catch{}
    this.closed();
  }
  callTree(path,method,body,timeout) {
    if(this.readyState!==WebSocket.OPEN)return Promise.resolve({ok:false,error:"tree_service_unavailable"});
    return new Promise(resolve=>{
      const id="tree-"+(++this.sequence);
      const timer=setTimeout(()=>{
        this.treeCalls.delete(id);
        resolve({ok:false,error:"tree_query_timeout"});
      },timeout+500);
      this.treeCalls.set(id,{resolve,timer});
      try{this.port.postMessage({type:"tree",id,path,method,body,timeout});}
      catch{clearTimeout(timer);this.treeCalls.delete(id);resolve({ok:false,error:"tree_service_unavailable"});}
    });
  }
}
let routeConnection=null,routeKey=null,routeGeneration=0,routeError=null;
function resetRoute() {
  ++routeGeneration;routeConnection=null;routeKey=null;routeError=null;
  closeSocket("translation_binding_changed");
}
async function getSocket(key,force=false) {
  const parts=keyParts(key);
  if(!parts)throw new Error("invalid_token");
  key=key.toLowerCase();
  if(routeKey===key&&socketAuthenticated&&socket?.readyState===WebSocket.OPEN)return socket;
  if(routeKey===key&&routeConnection)return routeConnection;
  if(!force&&routeError?.key===key&&Date.now()<routeError.until)throw new Error(routeError.message);
  closeSocket();
  routeKey=key;routeError=null;
  const generation=++routeGeneration;
  const current=()=>{
    if(generation!==routeGeneration)throw new Error("translation_binding_changed");
  };
  const promise=(async()=>{
    const bound=await bindingFor(key);
    current();
    if(!bound) {
      try {const ws=await openSocket(parts.token);current();return ws;}
      catch {current();}
    }
    const ws=await openSocket(parts.token,{pin:parts.pin||bound?.pin||null,address:bound?.address||null});
    current();
    const info=ws.hostInfo;
    if(!info?.pin||!/^[0-9a-f]{64}$/.test(info.pin)) {closeSocket();throw new Error("invalid_host_identity");}
    const hash=await keyHash(key);
    current();
    await chrome.storage.local.set({hostBinding:{pin:info.pin,address:info.address,host:info.host,keyHash:hash}});
    current();
    return ws;
  })();
  routeConnection=promise;
  try{return await promise;}
  catch(e){
    if(generation===routeGeneration)routeError={key,message:e.message,until:Date.now()+15000};
    throw e;
  }
  finally{if(routeConnection===promise)routeConnection=null;}
}

function stopHeartbeat() {
  if (heartbeat !== null) clearInterval(heartbeat);
  heartbeat = null;
}
function onSocketLost(ws, reason) {
  if (socket === ws) {
    socket = null;
    socketToken = null;
    socketAuthenticated = false;
    socketConnection = null;
    stopHeartbeat();
  }
  for (const [id, operation] of pendingSocketCalls) {
    if (operation.ws !== ws) continue;
    pendingSocketCalls.delete(id);
    operation.finish(new Error(reason || "socket_closed"), null);
  }
}
function closeSocket(reason = "connection_changed") {
  const previous = socket;
  if (!previous) return;
  onSocketLost(previous, reason);
  try { previous.close(); } catch { /* Already disconnected. */ }
}
function startHeartbeat(ws) {
  stopHeartbeat();
  heartbeat = setInterval(() => {
    if (socket !== ws || ws.readyState !== WebSocket.OPEN) return;
    try { ws.send(JSON.stringify({type:"ping"})); }
    catch { closeSocket("heartbeat_failed"); }
  }, PING_INTERVAL_MS);
}

// Only the authenticated background worker owns this connection.
// Chrome may suspend/restart the worker; reconnect automatically on the next
// translation, or use the existing HTTP endpoint if no socket is available.
async function openSocket(token,nativeConfig=null) {
  if (typeof WebSocket === "undefined") throw new Error("websocket_unavailable");
  closeSocket();
  const ws = nativeConfig ? new NativeRootsSocket(nativeConfig) : new WebSocket(SOCKET_URL);
  socket = ws;
  socketToken = token;
  socketAuthenticated = false;

  const connection = new Promise((resolve, reject) => {
    let settled = false;
    const timer = setTimeout(() => {
      fail(new Error("websocket_handshake_timeout"));
    }, nativeConfig ? 38000 : HANDSHAKE_TIMEOUT_MS);

    function fail(error) {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      onSocketLost(ws, error.message);
      try { ws.close(); } catch { }
      reject(error);
    }
    function success() {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      socketAuthenticated = true;
      startHeartbeat(ws);
      resolve(ws);
    }

    ws.onopen = () => {
      try { ws.send(JSON.stringify({type:"auth", token})); }
      catch { fail(new Error("websocket_auth_send_failed")); }
    };
    ws.onmessage = event => {
      let message;
      try { message = JSON.parse(event.data); }
      catch { return; }

      if (message?.type === "auth") {
        if (message.ok === true) {ws.hostInfo=message;success();}
        else fail(new Error(message.error||"websocket_auth_rejected"));
        return;
      }
      if (!settled || !socketAuthenticated) return;
      if (message?.type !== "result" || typeof message.id !== "string") return;

      const pending = pendingSocketCalls.get(message.id);
      if (!pending || pending.ws !== ws) return;
      pendingSocketCalls.delete(message.id);
      pending.finish(null, message);
    };
    ws.onerror = () => {
      if (!settled) fail(new Error("websocket_connect_failed"));
    };
    ws.onclose = () => {
      if (!settled) fail(new Error(ws.error||"websocket_closed_before_auth"));
      else onSocketLost(ws, "websocket_disconnected");
    };
  });

  socketConnection = connection;
  return connection;
}

function translateOverSocket(ws, body, signal, operation = "translate") {
  return new Promise((resolve, reject) => {
    const id = "tr-" + (++socketSequence) + "-" +
      Math.random().toString(36).slice(2, 10);
    let finished = false;
    let timer = null;

    function finish(error, message) {
      if (finished) return;
      finished = true;
      if (timer !== null) clearTimeout(timer);
      signal.removeEventListener("abort", cancel);
      pendingSocketCalls.delete(id);
      if (error) reject(error);
      else resolve(message);
    }
    function cancel() {
      if (ws.readyState === WebSocket.OPEN) {
        try { ws.send(JSON.stringify({type:"cancel",id})); } catch { }
      }
      finish(new DOMException("cancelled", "AbortError"), null);
    }

    if (signal.aborted) { reject(new DOMException("cancelled", "AbortError")); return; }
    if (ws.readyState !== WebSocket.OPEN) {
      reject(new Error("websocket_disconnected"));
      return;
    }

    pendingSocketCalls.set(id, {ws, finish});
    signal.addEventListener("abort", cancel, {once:true});
    timer = setTimeout(() => {
      if (ws.readyState === WebSocket.OPEN) {
        try { ws.send(JSON.stringify({type:"cancel",id})); } catch { }
      }
      finish(new Error("translation_timeout"), null);
    }, operation === "detect" ? 5000 : REQUEST_TIMEOUT_MS);

    try { ws.send(JSON.stringify({type:operation,id,...body})); }
    catch { finish(new Error("websocket_send_failed"), null); }
  });
}

async function translateOverHttp(body, token, signal, operation = "translate") {
  const response = await fetch(HTTP_BASE + "/" + operation, {
    method:"POST",
    headers:{"Content-Type":"application/json","X-SixStars-Token":keyParts(token).token},
    body:JSON.stringify(body),
    signal:AbortSignal.any([signal, AbortSignal.timeout(operation === "detect" ? 5000 : REQUEST_TIMEOUT_MS)])
  });
  if (!response.ok) throw new Error("Local translation returned HTTP " + response.status);
  return {ok:true,...await response.json(), transport:"http-fallback"};
}

async function translate(body, token, signal, operation = "translate") {
  // Fall back to HTTP only if a socket could not be established. Once a
  // request is sent over the socket, do not duplicate GPU work on disconnect.
  let ws;
  try { ws = await getSocket(token); }
  catch (error) {
    // Never silently fall back to another machine after binding.
    if(await bindingFor(token))throw error;
    try{return await translateOverHttp(body, token, signal, operation);}
    catch{throw error;}
  }
  const result = await translateOverSocket(ws, body, signal, operation);
  return result.ok === true
    ? {ok:true, ...result, transport:ws.nativeBridge?"lan-websocket":"websocket"}
    : {ok:false,error:result.error || "translation_unavailable"};
}

// Secret rotation invalidates the old connection. Content scripts receive
// only booleans, never the token or arbitrary settings.
chrome.storage.onChanged.addListener((changes, area) => {
  if (area === "local" && (changes.token||(changes.hostBinding&&!changes.hostBinding.newValue))) resetRoute();
});

// The browser worker owns the existing local token. Capturing DOM data
// must never grant a page access to Tree queries, peer credentials or controls.
const TREE_BASE = "http://127.0.0.1:8224/api/tree/v1";
async function treeCall(path, method="GET", body, timeout=10000) {
  const settings=await chrome.storage.local.get(["token"]);
  if(!validToken(settings.token))return {ok:false,error:"configure_token"};
  try{
    let ws;
    try{ws=await getSocket(settings.token);}
    catch(e){if(await bindingFor(settings.token))return {ok:false,error:e.message};}
    if(ws?.nativeBridge)return ws.callTree(path,method,body,timeout);
    const signal=AbortSignal.timeout(timeout);
    const response=await fetch(TREE_BASE+path,{
      method,headers:{"Content-Type":"application/json","X-SixStars-Token":keyParts(settings.token).token},
      body:body===undefined?undefined:JSON.stringify(body),signal
    });
    const result=await response.json().catch(()=>({}));
    return {...result,ok:response.ok&&result.ok!==false,error:response.ok?result.error:(result.error||"HTTP "+response.status)};
  }catch(e){return {ok:false,error:e?.name==="TimeoutError"?"tree_query_timeout":"tree_service_unavailable"};}
}
function allowedTreePage(sender) {
  return sender.id===chrome.runtime.id&&
    [chrome.runtime.getURL("popup.html"),chrome.runtime.getURL("tree.html")].includes(sender.url);
}
async function foregroundTreeSender(sender) {
  if(sender.id!==chrome.runtime.id||!isAllowedXSender(sender)||sender.frameId!==0||
    sender.documentLifecycle&&sender.documentLifecycle!=="active"||!Number.isInteger(sender.tab?.id))return false;
  try {
    const url=new URL(sender.url);
    if(url.protocol!=="https:"||/^\/(?:messages|compose|settings|i\/flow|i\/chat)(?:\/|$)/i.test(url.pathname))return false;
    const tab=await chrome.tabs.get(sender.tab.id);
    const win=await chrome.windows.get(tab.windowId);
    return tab.active&&win.focused;
  }catch{return false;}
}
function cleanTreePost(raw) {
  if(!raw||typeof raw.text!=="string"||!raw.text.trim()||raw.text.length>12000)return null;
  const out={text:raw.text};
  for(const [key,max] of Object.entries({author:240,handle:16,url:512,language:3,time:80,
    replyCount:48,repostCount:48,likeCount:48,viewCount:48,translation:12000,target:3})){
    if(typeof raw[key]==="string")out[key]=raw[key].slice(0,max);
  }
  for(const [key,max,count] of [["media",1000,8],["context",2000,8],["poll",300,8]])
    if(Array.isArray(raw[key]))out[key]=raw[key].filter(v=>typeof v==="string").slice(0,count).map(v=>v.slice(0,max));
  out.localized=raw.localized===true;
  // Bound the full UTF-8 envelope, not just JavaScript string lengths.
  return new TextEncoder().encode(JSON.stringify(out)).length<=90*1024?out:null;
}
const experienceDomOrigins=["http://*/*","https://*/*"];
const experienceDomId="roots-experience-dom-v1";
async function browserExperienceEnabled(){
  const settings=await chrome.storage.local.get(["experienceDom"]);
  return settings.experienceDom===true&&await chrome.permissions.contains({origins:experienceDomOrigins});
}
async function configureExperienceDom(enabled){
  if(enabled&&!await chrome.permissions.contains({origins:experienceDomOrigins}))
    return {ok:false,error:"site_permission_required"};
  await chrome.storage.local.set({experienceDom:enabled});
  const scripts=await chrome.scripting.getRegisteredContentScripts({ids:[experienceDomId]});
  if(!enabled){
    if(scripts.length)await chrome.scripting.unregisterContentScripts({ids:[experienceDomId]});
    return {ok:true,enabled:false};
  }
  if(!scripts.length)await chrome.scripting.registerContentScripts([{
    id:experienceDomId,matches:experienceDomOrigins,js:["experience-dom.js"],
    allFrames:false,runAt:"document_idle",persistAcrossSessions:true
  }]);
  // Pick up the current page without waiting for a reload. Restricted pages
  // and incognito tabs remain untouched; normal navigation uses registration.
  const tabs=await chrome.tabs.query({active:true,lastFocusedWindow:true});
  const tab=tabs[0];
  if(tab?.id&&!tab.incognito&&/^https?:\/\//.test(tab.url||""))
    await chrome.scripting.executeScript({target:{tabId:tab.id},files:["experience-dom.js"]}).catch(()=>{});
  return {ok:true,enabled:true};
}
async function experienceForeground(sender){
  if(sender.id!==chrome.runtime.id||sender.frameId!==0||sender.tab?.incognito||
     sender.documentLifecycle&&sender.documentLifecycle!=="active"||!Number.isInteger(sender.tab?.id))return false;
  try{
    const url=new URL(sender.url);
    if(!["http:","https:"].includes(url.protocol))return false;
    const tab=await chrome.tabs.get(sender.tab.id),win=await chrome.windows.get(tab.windowId);
    return tab.active&&!tab.incognito&&win.focused&&tab.url===sender.url;
  }catch{return false;}
}
function cleanExperienceSnapshot(raw,sender){
  if(!raw||typeof raw.documentKey!=="string"||!/^[0-9a-f-]{36}$/i.test(raw.documentKey)||
     !Array.isArray(raw.rows)||raw.rows.length<1||raw.rows.length>80)return null;
  let host;
  try{host=new URL(sender.url).hostname;}catch{return null;}
  if(!host||host.length>253)return null;
  let total=0;const rows=[];
  for(const r of raw.rows){
    if(typeof r?.text!=="string"||!r.text.trim()||r.text.includes("\0")||r.text.length>1800||
       !Array.isArray(r.bounds)||r.bounds.length!==4||!r.bounds.every(n=>Number.isSafeInteger(n)&&n>=0&&n<=32768)||
       r.bounds[0]>=r.bounds[2]||r.bounds[1]>=r.bounds[3])return null;
    total+=r.text.length;if(total>16000)return null;
    const row={text:r.text,bounds:r.bounds};
    // Accept legacy extension snapshots, but do not invent their page order.
    const fields=["anchor","start","end","pageX","pageY","order"];
    if(fields.some(k=>r[k]!==undefined)){
      if(!fields.every(k=>Number.isSafeInteger(r[k]))||
         r.anchor<1||r.anchor>1000000000||r.start<0||r.end<=r.start||r.end>1000000000||
         Math.abs(r.pageX)>1000000000||Math.abs(r.pageY)>1000000000||r.order<0||r.order>1000000000)return null;
      for(const k of fields)row[k]=r[k];
    }
    rows.push(row);
  }
  // Carry only the generation issued by the local capture settings route.
  if(typeof raw.captureEpoch!=="string"||!/^[0-9a-f]{32}$/i.test(raw.captureEpoch)||
     typeof raw.captureRun!=="string"||!/^[0-9a-f]{32}$/i.test(raw.captureRun))return null;
  const snapshot={documentKey:raw.documentKey,host,rows,captureEpoch:raw.captureEpoch,captureRun:raw.captureRun};
  return new TextEncoder().encode(JSON.stringify(snapshot)).length<=96*1024?snapshot:null;
}
async function injectFocusedExperience(){
  if(!await browserExperienceEnabled())return;
  const tabs=await chrome.tabs.query({active:true,lastFocusedWindow:true});
  const tab=tabs[0];if(!tab?.id||tab.incognito||!/^https?:\/\//.test(tab.url||""))return;
  const win=await chrome.windows.get(tab.windowId);
  if(win.focused)await chrome.scripting.executeScript({target:{tabId:tab.id},files:["experience-dom.js"]}).catch(()=>{});
}
chrome.tabs.onActivated.addListener(()=>{void injectFocusedExperience().catch(()=>{});});
chrome.windows.onFocusChanged.addListener(()=>{void injectFocusedExperience().catch(()=>{});});
chrome.permissions.onRemoved.addListener(()=>{
  void (async()=>{if(!await chrome.permissions.contains({origins:experienceDomOrigins}))await configureExperienceDom(false);})().catch(()=>{});
});

async function treeCommand(request){
  switch(request.operation){
    case "experienceCaptureStatus":return treeCall("/experience/capture","GET",undefined,2500);
    case "experienceCaptureSet":
      return typeof request.enabled==="boolean"?treeCall("/experience/capture","POST",{enabled:request.enabled},20000):{ok:false,error:"invalid_setting"};
    case "experienceDomStatus":return {ok:true,enabled:await browserExperienceEnabled()};
    case "experienceDomEnable":return configureExperienceDom(request.enabled===true);
    case "viewStatus":case "viewRecords":case "viewFeed":case "viewScreens":case "viewPage":case "viewWeights":
    case "viewBranches":case "viewAddBranch":case "viewRemoveBranch":case "viewCompile":{
      const source=request.source;
      if(source!=="experience"&&source!=="knowledge")return {ok:false,error:"invalid_source"};
      const path="/view/"+source;
      const positive=v=>Number.isSafeInteger(v)&&v>0?v:0;
      switch(request.operation){
        case "viewStatus":return treeCall(path+"/status");
        case "viewRecords":case "viewFeed":case "viewScreens":{
          if(request.operation==="viewScreens"&&source!=="experience")return {ok:false,error:"invalid_source"};
          const params=new URLSearchParams({term:String(request.term||"").slice(0,512),
            beforeMs:String(positive(request.beforeMs)),beforeSequence:String(positive(request.beforeSequence)),
            agent:String(positive(request.agent)),limit:request.operation==="viewScreens"?"12":"30"});
          const endpoint=request.operation==="viewScreens"?"/screens":request.operation==="viewRecords"?"/records":"/feed";
          return treeCall(path+endpoint+"?"+params,"GET",undefined,20000);
        }
        case "viewPage":{
          if(source!=="experience"||typeof request.parent!=="string"||!request.parent.startsWith("local:experience:browser:")||request.parent.length>512)
            return {ok:false,error:"invalid_page"};
          const params=new URLSearchParams({parent:request.parent,afterOrder:String(request.afterOrder||"").slice(0,128),
            afterSequence:String(positive(request.afterSequence)),limit:"100"});
          return treeCall(path+"/page?"+params,"GET",undefined,20000);
        }
        case "viewWeights":return positive(request.sequence)?treeCall(path+"/weights/"+request.sequence):{ok:false,error:"invalid_sequence"};
        case "viewCompile":return treeCall(path+"/compile","POST",{language:String(request.language||"en").slice(0,3)},60000);
        case "viewBranches":return treeCall(path+"/branches");
        case "viewAddBranch":return treeCall(path+"/branches","POST",{name:String(request.name||"").slice(0,160),term:String(request.term||"").slice(0,512)});
        case "viewRemoveBranch":return positive(request.id)?treeCall(path+"/branches/"+request.id,"DELETE"):{ok:false,error:"invalid_branch"};
      }
      break;
    }
    case "status":return treeCall("/status");
    case "capture":return treeCall("/capture","POST",{enabled:request.enabled===true});
    case "listen":return treeCall("/mesh/listen","POST",{enabled:request.enabled===true});
    case "invitations":return treeCall("/mesh/invitations");
    case "bind":return treeCall("/mesh/bind","POST",{invitation:String(request.invitation||"").slice(0,1024)});
    case "unbind":return treeCall("/mesh/unbind","POST",{pin:String(request.pin||"")});
    case "public-block":return treeCall("/mesh/public-block","POST",{pin:String(request.pin||""),blocked:request.blocked===true});
    case "receive":return treeCall("/mesh/receive","POST",{},1800000);
    case "records":case "feed":{
      const params=new URLSearchParams({term:String(request.term||"").slice(0,512),
        before:String(Math.max(0,Number.isSafeInteger(request.before)?request.before:0)),limit:"30"});
      return treeCall("/"+request.operation+"?"+params);
    }
    case "branches":return treeCall("/branches");
    case "addBranch":return treeCall("/branches","POST",{name:String(request.name||"").slice(0,160),term:String(request.term||"").slice(0,512)});
    case "removeBranch":{
      if(!Number.isSafeInteger(request.id)||request.id<1)return {ok:false,error:"invalid_branch"};
      return treeCall("/branches/"+request.id,"DELETE");
    }
    case "compile":return treeCall("/compile","POST",{language:String(request.language||"en").slice(0,3)},60000);
    default:return {ok:false,error:"invalid_operation"};
  }
}
chrome.runtime.onMessage.addListener((request, sender, sendResponse) => {
  if(request?.type==="rootsExperienceSettings"||request?.type==="rootsExperienceObserve"){
    (async()=>{
      if(!await browserExperienceEnabled()||!await experienceForeground(sender)){
        sendResponse({ok:false,error:"capture_off"});return;
      }
      if(request.type==="rootsExperienceSettings"){
        sendResponse(await treeCall("/experience/browser/status","GET",undefined,2500));return;
      }
      const snapshot=cleanExperienceSnapshot(request.snapshot,sender);
      if(!snapshot){sendResponse({ok:false,error:"invalid_snapshot"});return;}
      sendResponse(await treeCall("/experience/browser/observe","POST",snapshot));
    })().catch(()=>sendResponse({ok:false,error:"tree_service_unavailable"}));
    return true;
  }
  if(request?.type==="rootsTreeSettings"||request?.type==="rootsTreeObserve"){
    (async()=>{
      if(!await foregroundTreeSender(sender)){sendResponse({ok:false,error:"not_foreground"});return;}
      if(request.type==="rootsTreeSettings"){
        const status=await treeCall("/status");
        sendResponse({ok:status.ok,capture:status.ok&&status.capture===true,error:status.error});
      }else{
        const post=cleanTreePost(request.post);
        sendResponse(post?await treeCall("/observe","POST",post):{ok:false,error:"invalid_post"});
      }
    })().catch(()=>sendResponse({ok:false,error:"tree_service_unavailable"}));
    return true;
  }
  if(request?.type==="rootsTreeCommand"){
    if(!allowedTreePage(sender)){sendResponse({ok:false,error:"untrusted_sender"});return false;}
    treeCommand(request).then(sendResponse,()=>sendResponse({ok:false,error:"tree_service_unavailable"}));
    return true;
  }

  if (request?.type === "sixStarsCancel") {
    if (!isAllowedXSender(sender) || typeof request.requestId !== "string") {
      sendResponse({ok:false,error:"untrusted_sender"}); return false;
    }
    const controller = activeRequests.get(requestKey(sender, request.requestId));
    if (controller) controller.abort();
    sendResponse({ok:true,cancelled:!!controller});
    return false;
  }

  if (request?.type === "sixStarsTranslate" || request?.type === "sixStarsDetect") {
    if (!isAllowedXSender(sender)) {
      sendResponse({ok:false,error:"untrusted_sender"}); return false;
    }
    (async () => {
      const text = request.text;
      if (typeof text !== "string" || !text.trim() || text.length > 12000) {
        sendResponse({ok:false,error:"invalid_text"}); return;
      }
      const settings = await chrome.storage.local.get(["token","targetLang"]);
      if (!validToken(settings.token)) {
        sendResponse({ok:false,error:"Configure a valid local token in the Roots extension popup."});
        return;
      }
      const target = typeof settings.targetLang === "string" ? settings.targetLang : "en";
      const body = {
        text, targetLang:target,
        sourceLang: /^[a-z]{2,3}$/.test(request.sourceLang || "") ? request.sourceLang : undefined,
        maxTokens:512
      };
      const requestId = typeof request.requestId === "string"
        && /^[a-z0-9-]{1,60}$/i.test(request.requestId)
        ? request.requestId : "single";
      const key = requestKey(sender, requestId);

      const controller = new AbortController();
      activeRequests.get(key)?.abort(); // Reissued request replaces prior one.
      activeRequests.set(key, controller);
      try {
        if (request.auto === true || request.type === "sixStarsDetect") {
          const detected = await translate({text}, settings.token, controller.signal, "detect");
          if (!detected.ok || request.type === "sixStarsDetect") { sendResponse(detected); return; }
          if (!detected.reliable || detected.language === target.toLowerCase().split(/[-_]/)[0]) {
            sendResponse({ok:true, skipped:true, detection:detected}); return;
          }
          body.sourceLang = /^[a-z]{2,3}$/.test(detected.language) ? detected.language : undefined;
        }
        const result = await translate(body, settings.token, controller.signal);
        sendResponse(result);
      } catch (error) {
        sendResponse({ok:false,error:error?.name === "AbortError"
          ? "cancelled" : "Local translation unavailable: " + (error?.message || "unknown error")});
      } finally {
        if (activeRequests.get(key) === controller) activeRequests.delete(key);
      }
    })();
    return true;
  }

  if (request?.type === "sixStarsSettings") {
    if (!isAllowedXSender(sender)) {
      sendResponse({ok:false,error:"untrusted_sender"}); return false;
    }
    chrome.storage.local.get(["autoTranslate","targetLang"]).then(settings => {
      sendResponse({
        ok:true,
        autoTranslate:settings.autoTranslate !== false,
        targetLang:settings.targetLang || "en"
      });
    }, error => sendResponse({ok:false,error:String(error)}));
    return true;
  }

  if (request?.type === "sixStarsHealth") {
    if(!allowedTreePage(sender)){sendResponse({ok:false,error:"untrusted_sender"});return false;}
    (async()=>{
      try{
        const settings=await chrome.storage.local.get(["token"]);
        if(!validToken(settings.token)){sendResponse({ok:false,error:"configure_token"});return;}
        const ws=await getSocket(settings.token,request.force===true);
        sendResponse(ws.nativeBridge
          ? {ok:true,transport:"lan-websocket",host:ws.hostInfo.host,address:ws.hostInfo.address,treeAvailable:ws.hostInfo.treeAvailable}
          : {ok:true,transport:"websocket"});
      }catch(error){sendResponse({ok:false,error:error.message});}
    })();
    return true;
  }
  return false;
});
