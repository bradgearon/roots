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
  if (typeof value !== "string" || value.length>256) return null;
  const [identity,routeHints,...extra]=value.toLowerCase().split("@");
  if(extra.length||!/^[0-9a-f]{64}(?::[0-9a-f]{64})?$/.test(identity))return null;
  const [token,pin]=identity.split(":");
  const hints=routeHints===undefined?[]:routeHints.split(",");
  if(hints.length>4||hints.some(h=>!privateIPv4(h)||h.split(".").some(n=>String(Number(n))!==n))||
    (hints.length&&!pin))return null;
  return {token,pin:pin||null,hints:[...new Set(hints)]};
}
function validToken(value) { return keyParts(value)!==null; }
async function keyHash(key) {
  // Route hints can change without changing the bound identity.
  const hash=await crypto.subtle.digest("SHA-256",new TextEncoder().encode(key.toLowerCase().split("@")[0]));
  return Array.from(new Uint8Array(hash),b=>b.toString(16).padStart(2,"0")).join("");
}
async function bindingFor(key) {
  const {hostBinding}=await chrome.storage.local.get("hostBinding");
  return hostBinding?.keyHash===await keyHash(key) && /^[0-9a-f]{64}$/.test(hostBinding.pin||"")
    ? hostBinding : null;
}

// Only the Chrome extension worker owns the key. A deterministic local
// name removes the need to enumerate the Surface's IP addresses. The HTTP
// bootstrap is untrusted: verify both HMAC and the persistent identity's
// signature before using a short-lived TLS certificate pin in WebTransport.
const bytesHex=bytes=>Array.from(new Uint8Array(bytes),b=>b.toString(16).padStart(2,"0")).join("");
const fromHex=hex=>Uint8Array.from(hex.match(/../g),h=>parseInt(h,16));
const fromBase64=value=>Uint8Array.from(atob(value),c=>c.charCodeAt(0));
const isHex=value=>typeof value==="string"&&/^[a-f0-9]{64}$/.test(value);
const utf8=value=>new TextEncoder().encode(value);
async function mac(key,value){
  const hmac=await crypto.subtle.importKey("raw",fromHex(key),{name:"HMAC",hash:"SHA-256"},false,["sign"]);
  return bytesHex(await crypto.subtle.sign("HMAC",hmac,utf8(value)));
}
function privateIPv4(value){
  if(typeof value!=="string"||!/^\d{1,3}(\.\d{1,3}){3}$/.test(value))return false;
  const a=value.split(".").map(Number);
  return a.every(v=>v>=0&&v<=255)&&(a[0]===10||a[0]===172&&a[1]>=16&&a[1]<=31||a[0]===192&&a[1]===168);
}
function derPart(bytes,start){
  if(start+2>bytes.length)throw new Error("invalid_host_certificate");
  const tag=bytes[start],first=bytes[start+1];let p=start+2,length=first;
  if(first&128){
    const count=first&127;if(!count||count>4||p+count>bytes.length)throw new Error("invalid_host_certificate");
    length=0;for(let n=0;n<count;n++)length=length*256+bytes[p++];
  }
  if(length>bytes.length-p)throw new Error("invalid_host_certificate");
  return {tag,start,body:p,end:p+length};
}
function certificateSpki(bytes){
  const cert=derPart(bytes,0),tbs=derPart(bytes,cert.body);
  if(cert.tag!==48||cert.end!==bytes.length||tbs.tag!==48)throw new Error("invalid_host_certificate");
  let p=tbs.body;
  if(derPart(bytes,p).tag===160)p=derPart(bytes,p).end; // optional version
  for(let i=0;i<5;i++)p=derPart(bytes,p).end; // serial, algorithm, issuer, validity, subject
  const spki=derPart(bytes,p);
  if(spki.tag!==48||spki.end>tbs.end)throw new Error("invalid_host_certificate");
  return bytes.slice(spki.start,spki.end);
}
async function localPermissionDenied(){
  try{return (await navigator.permissions.query({name:"local-network"})).state==="denied";}
  catch{return false;}
}
async function verifyDiscovery(key,requiredPin,nonce,reply,hostname){
  if(!reply||!isHex(reply.pin)||!isHex(reply.tls)||!isHex(reply.proof)||
    (requiredPin&&requiredPin!==reply.pin)||typeof reply.name!=="string"||
    !reply.name||reply.name.length>253||/[\r\n]/.test(reply.name)||
    typeof reply.treeAvailable!=="boolean"||!privateIPv4(reply.address)||
    typeof reply.certificate!=="string"||reply.certificate.length>8192||
    typeof reply.signature!=="string"||reply.signature.length>1024)
    throw new Error("invalid_host_identity");
  const transcript="roots.browser.host.v2\n"+nonce+"\n"+reply.pin+"\n"+reply.tls+"\n"+
    reply.name+"\n"+(reply.treeAvailable?"1":"0")+"\n"+reply.address;
  if(await mac(key,transcript)!==reply.proof)throw new Error("invalid_host_identity");
  const certificate=fromBase64(reply.certificate);
  if(bytesHex(await crypto.subtle.digest("SHA-256",certificate))!==reply.pin)
    throw new Error("invalid_host_identity");
  const publicKey=await crypto.subtle.importKey("spki",certificateSpki(certificate),
    {name:"RSASSA-PKCS1-v1_5",hash:"SHA-256"},false,["verify"]);
  if(!await crypto.subtle.verify("RSASSA-PKCS1-v1_5",publicKey,fromBase64(reply.signature),utf8(transcript)))
    throw new Error("invalid_host_identity");
  return {...reply,hostname};
}
async function discoverAt(key,requiredPin,host,hostname,signal){
  const nonce=bytesHex(crypto.getRandomValues(new Uint8Array(32)));
  const proof=await mac(key,"roots.browser.query.v2\n"+nonce);
  // No bearer key or content is sent to an untrusted locator. A fresh
  // challenge is required for every candidate, and identity is verified.
  const url="http://"+host+":8225/roots/browser/v2/discover?nonce="+nonce+"&proof="+proof;
  let reply;
  try{
    const response=await fetch(url,{cache:"no-store",credentials:"omit",redirect:"error",signal,
      targetAddressSpace:"local"});
    if(response.status===401)throw new Error("roots_auth_rejected");
    if(response.status===503)throw new Error("roots_browser_quic_unavailable");
    if(!response.ok)throw new Error("roots_host_not_found");
    reply=await response.json();
  }catch(e){
    if(["roots_auth_rejected","roots_browser_quic_unavailable"].includes(e.message))throw e;
    if(signal.aborted)throw new Error("roots_discovery_timeout");
    throw new Error("roots_host_not_found");
  }
  return verifyDiscovery(key,requiredPin,nonce,reply,hostname);
}
async function discoverHost(key,requiredPin,previousAddress,routeHints,signal){
  const hostname="roots-"+(await mac(key,"roots.browser.name.v2")).slice(0,32)+".local";
  const candidates=[hostname];
  for(const host of [...new Set([previousAddress,...(routeHints||[])])]){
    if(!privateIPv4(host))continue;
    // A direct bootstrap uses only a specifically granted host permission.
    // The signed last-known address can also be used for pinned QUIC below.
    try{if(await chrome.permissions.contains({origins:["http://"+host+"/*"]}))candidates.push(host);}catch{}
  }
  const stop=new AbortController();
  const budget=AbortSignal.any([signal,stop.signal,AbortSignal.timeout(6500)]);
  try{
    return await Promise.any(candidates.map(host=>discoverAt(key,requiredPin,host,hostname,budget)));
  }catch(e){
    if(await localPermissionDenied())throw new Error("roots_local_network_denied");
    const reasons=(e.errors||[e]).map(x=>x?.message);
    for(const code of ["invalid_host_identity","roots_auth_rejected","roots_browser_quic_unavailable","roots_discovery_timeout"])
      if(reasons.includes(code))throw new Error(code);
    throw new Error("roots_host_not_found");
  }finally{stop.abort();}
}
class BrowserRootsSocket {
  constructor(config) {
    this.browserLan=true;
    this.readyState=WebSocket.CONNECTING;
    this.config=config;
    this.treeCalls=new Map();this.sequence=0;
    this.abort=new AbortController();
    queueMicrotask(()=>void this.connect());
  }
  async connect(){
    try{
      if(typeof WebTransport==="undefined")throw new Error("browser_transport_unavailable");
      // Last authenticated QUIC pin is safe to reuse until rotation.
      // No DNS dependency and no token disclosure until TLS is verified.
      const cached=this.config.cached;
      let stream=null,host=null;
      if(cached&&cached.pin===this.config.pin&&privateIPv4(cached.address)&&isHex(cached.tls)){
        try{stream=await this.dial(cached,cached.address,4000);host=cached;}catch{}
      }
      if(!stream){
        host=await discoverHost(this.config.token,this.config.pin,this.config.address,this.config.hints,this.abort.signal);
        if(this.readyState===WebSocket.CLOSED)return;
        // The address is bound by HMAC + the stable certificate signature.
        // A second .local lookup is unnecessary, but retain the hostname
        // alternative for browser/network implementations that need it.
        for(const target of [...new Set([host.address,host.hostname])]){
          try{stream=await this.dial(host,target,4500);break;}catch{}
        }
        if(!stream){
          if(await localPermissionDenied())throw new Error("roots_local_network_denied");
          throw new Error("roots_browser_tls_unreachable");
        }
      }
      if(this.readyState===WebSocket.CLOSED)return;
      this.host=host;
      this.writer=stream.writable.getWriter();this.reader=stream.readable.getReader();
      this.readyState=WebSocket.OPEN;this.onopen?.();
      await this.read();
    }catch(e){this.error=e?.message||"roots_browser_connection_failed";this.close();}
  }
  async dial(host,target,timeout){
    if(this.abort.signal.aborted)throw new Error("cancelled");
    const transport=new WebTransport("https://"+target+":8226/roots/browser/v2/socket",{
      allowPooling:false,serverCertificateHashes:[{algorithm:"sha-256",value:fromHex(host.tls)}]});
    transport.closed.catch(()=>{});
    let timer,aborted;
    const stop=new Promise((_,reject)=>{
      timer=setTimeout(()=>reject(new Error("roots_browser_tls_unreachable")),timeout);
      aborted=()=>reject(new Error("cancelled"));
      this.abort.signal.addEventListener("abort",aborted,{once:true});
    });
    try{
      await Promise.race([transport.ready,stop]);
      const stream=await Promise.race([transport.createBidirectionalStream(),stop]);
      if(this.abort.signal.aborted)throw new Error("cancelled");
      this.transport=transport;
      transport.closed.then(()=>this.closed(),()=>this.closed());
      return stream;
    }catch(e){try{transport.close();}catch{}throw e;}
    finally{clearTimeout(timer);this.abort.signal.removeEventListener("abort",aborted);}
  }
  async read(){
    let buffered=new Uint8Array(0);
    while(this.readyState===WebSocket.OPEN){
      const {value,done}=await this.reader.read();if(done)break;
      const joined=new Uint8Array(buffered.length+value.length);
      joined.set(buffered);joined.set(value,buffered.length);buffered=joined;
      let pos=0;
      while(buffered.length-pos>=4){
        const n=new DataView(buffered.buffer,buffered.byteOffset+pos,4).getUint32(0,true);
        if(n===0||n>900*1024)throw new Error("invalid_browser_frame");
        if(buffered.length-pos<4+n)break;
        const message=JSON.parse(new TextDecoder("utf-8",{fatal:true}).decode(buffered.subarray(pos+4,pos+4+n)));
        pos+=4+n;
        if(message?.type==="treeResult"){
          const pending=this.treeCalls.get(message.id);
          if(pending){
            const result=message.result||{};
            pending.finish({...result,ok:message.httpOk!==false&&result.ok!==false,
              error:result.error||(message.httpOk===false?"tree_request_failed":undefined)});
          }
        }else{
          if(message?.type==="auth"&&message.ok===true){
            if(message.pin!==this.host.pin)throw new Error("invalid_host_identity");
            message.address=this.host.address;
            message.tls=this.host.tls;
          }
          this.onmessage?.({data:JSON.stringify(message)});
        }
      }
      buffered=buffered.slice(pos);
      if(buffered.length>900*1024+4)throw new Error("invalid_browser_frame");
    }
    this.close();
  }
  send(data){
    if(this.readyState!==WebSocket.OPEN)throw new Error("roots_browser_disconnected");
    const body=utf8(data);if(body.length>256*1024)throw new Error("browser_frame_too_large");
    const frame=new Uint8Array(body.length+4);
    new DataView(frame.buffer).setUint32(0,body.length,true);frame.set(body,4);
    this.writer.write(frame).catch(()=>this.close());
  }
  closed(){
    if(this.readyState===WebSocket.CLOSED)return;
    this.readyState=WebSocket.CLOSED;this.abort.abort();
    for(const pending of this.treeCalls.values()){
      pending.finish({ok:false,error:"tree_service_unavailable"});
    }
    this.treeCalls.clear();this.onclose?.();
  }
  close(){
    this.closed();
    try{this.transport?.close();}catch{}
    this.reader?.cancel().catch(()=>{});
    this.writer?.abort().catch(()=>{});
  }
  callTree(path,method,body,timeout,signal){
    if(signal?.aborted)return Promise.resolve({ok:false,error:"cancelled"});
    if(this.readyState!==WebSocket.OPEN)return Promise.resolve({ok:false,error:"tree_service_unavailable"});
    return new Promise(resolve=>{
      const id="tree-"+(++this.sequence);
      const finish=result=>{
        if(!this.treeCalls.delete(id))return;
        clearTimeout(timer);signal?.removeEventListener("abort",cancel);resolve(result);
      };
      const cancel=()=>{
        if(!this.treeCalls.has(id))return;
        try{this.send(JSON.stringify({type:"treeCancel",id}));}catch{}
        finish({ok:false,error:"cancelled"});
      };
      const timer=setTimeout(()=>{
        try{this.send(JSON.stringify({type:"treeCancel",id}));}catch{}
        finish({ok:false,error:"tree_query_timeout"});
      },timeout+500);
      this.treeCalls.set(id,{finish});
      signal?.addEventListener("abort",cancel,{once:true});
      try{this.send(JSON.stringify({type:"tree",id,path,method,body,timeout}));}
      catch{finish({ok:false,error:"tree_service_unavailable"});}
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
    if(!bound&&!parts.pin) {
      try {const ws=await openSocket(parts.token);current();return ws;}
      catch {current();}
    }
    const ws=await openSocket(parts.token,{token:parts.token,pin:parts.pin||bound?.pin||null,address:bound?.address||null,hints:parts.hints,cached:bound});
    current();
    const info=ws.hostInfo;
    if(!info?.pin||!/^[0-9a-f]{64}$/.test(info.pin)) {closeSocket();throw new Error("invalid_host_identity");}
    const hash=await keyHash(key);
    current();
    await chrome.storage.local.set({hostBinding:{pin:info.pin,address:info.address,host:info.host,tls:info.tls,
      treeAvailable:info.treeAvailable,keyHash:hash}});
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

// A suspended MV3 worker must reconnect even when no tab has a pending
// translation. Alarms survive worker suspension; never rely on a timer alone.
let maintainingConnection=false;
async function maintainConnection(force=false){
  if(maintainingConnection)return;
  maintainingConnection=true;
  try{
    const {token}=await chrome.storage.local.get("token");
    if(validToken(token))await getSocket(token,force);
  }catch{}finally{maintainingConnection=false;}
}
const CONNECTION_ALARM="roots-device-connect";
async function ensureConnectionAlarm(){
  try{
    if(!await chrome.alarms.get(CONNECTION_ALARM))await chrome.alarms.create(CONNECTION_ALARM,{periodInMinutes:0.5});
  }catch{}
}
chrome.alarms.onAlarm.addListener(a=>{if(a.name===CONNECTION_ALARM)void maintainConnection();});
chrome.runtime.onStartup.addListener(()=>{void ensureConnectionAlarm();void maintainConnection();});
chrome.runtime.onInstalled.addListener(()=>{void ensureConnectionAlarm();void maintainConnection();});
void ensureConnectionAlarm();void maintainConnection();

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
async function openSocket(token,lanConfig=null) {
  if (typeof WebSocket === "undefined") throw new Error("websocket_unavailable");
  closeSocket();
  const ws = lanConfig ? new BrowserRootsSocket(lanConfig) : new WebSocket(SOCKET_URL);
  socket = ws;
  socketToken = token;
  socketAuthenticated = false;

  const connection = new Promise((resolve, reject) => {
    let settled = false;
    const timer = setTimeout(() => {
      fail(new Error("websocket_handshake_timeout"));
    }, lanConfig ? 26000 : HANDSHAKE_TIMEOUT_MS);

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
      if(socket!==ws||ws.readyState!==WebSocket.OPEN){fail(new Error("translation_binding_changed"));return;}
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
    if(keyParts(token).pin||await bindingFor(token))throw error;
    try{return await translateOverHttp(body, token, signal, operation);}
    catch{throw error;}
  }
  const result = await translateOverSocket(ws, body, signal, operation);
  return result.ok === true
    ? {ok:true, ...result, transport:ws.browserLan?"lan-webtransport":"websocket"}
    : {ok:false,error:result.error || "translation_unavailable"};
}

// Secret rotation invalidates the old connection. Content scripts receive
// only booleans, never the token or arbitrary settings.
chrome.storage.onChanged.addListener((changes, area) => {
  if (area === "local" && (changes.token||(changes.hostBinding&&!changes.hostBinding.newValue))) {
    // A delayed storage notification must not cancel a connection already
    // started for the exact newly saved key.
    const next=changes.token?.newValue?.toLowerCase();
    if(changes.token&&next!==routeKey||changes.hostBinding&&!changes.hostBinding.newValue)resetRoute();
    void maintainConnection(true);
  }
});

// The browser worker owns the existing local token. Capturing DOM data
// must never grant a page access to Tree queries, peer credentials or controls.
const TREE_BASE = "http://127.0.0.1:8224/api/tree/v1";
async function treeCall(path, method="GET", body, timeout=10000, cancellation) {
  const settings=await chrome.storage.local.get(["token"]);
  if(!validToken(settings.token))return {ok:false,error:"configure_token"};
  try{
    let ws;
    try{ws=await getSocket(settings.token);}
    catch(e){if(keyParts(settings.token).pin||await bindingFor(settings.token))return {ok:false,error:e.message};}
    if(cancellation?.aborted)return {ok:false,error:"cancelled"};
    if(ws?.browserLan)return ws.callTree(path,method,body,timeout,cancellation);
    const limit=AbortSignal.timeout(timeout);
    const signal=cancellation?AbortSignal.any([limit,cancellation]):limit;
    const response=await fetch(TREE_BASE+path,{
      method,headers:{"Content-Type":"application/json","X-SixStars-Token":keyParts(settings.token).token},
      body:body===undefined?undefined:JSON.stringify(body),signal,cache:"no-store",credentials:"omit",redirect:"error"
    });
    const result=await response.json().catch(()=>({}));
    return {...result,ok:response.ok&&result.ok!==false,error:response.ok?result.error:(result.error||"HTTP "+response.status)};
  }catch(e){return {ok:false,error:cancellation?.aborted?"cancelled":e?.name==="TimeoutError"?"tree_query_timeout":"tree_service_unavailable"};}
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

// Explicit allowlist; only the trusted extension Tree page can use
// these controls. No arbitrary proxy path from content scripts.
const lotusRoutes=new Map([
  ["GET /lotus/local",5000],["GET /mesh/astro",5000],
  ["POST /mesh/astro/grant",5000],["POST /mesh/astro/probe",20000],
  ["GET /mesh/compute",5000],["POST /mesh/compute/grant",5000],
  ["POST /mesh/compute/policy",5000],["POST /mesh/compute/offers",12000],
  ["GET /mesh/presence",5000],["GET /mesh/lotus/live",5000],
  ["POST /mesh/lotus/live",5000],["POST /mesh/lotus/translate",65000],
  ["GET /mesh/public-footprints",5000],["POST /mesh/public-footprints/relay",5000]
]);
const lotusRequests=new Map();
async function lotusCommand(request,sender){
  if(sender.url!==chrome.runtime.getURL("tree.html")||typeof request.requestId!=="string"||
    !/^[a-f0-9-]{36}$/i.test(request.requestId))return {ok:false,error:"invalid_lotus_request"};
  const id=requestKey(sender,request.requestId);
  if(request.operation==="lotusCancel"){
    const active=lotusRequests.get(id);active?.abort();return {ok:true,cancelled:!!active};
  }
  const method=request.body===undefined?"GET":"POST",timeout=lotusRoutes.get(method+" "+request.path);
  if(!timeout||lotusRequests.size>=16||lotusRequests.has(id))return {ok:false,error:"invalid_lotus_request"};
  const controller=new AbortController();lotusRequests.set(id,controller);
  try{return await treeCall(request.path,method,request.body,timeout,controller.signal);}
  finally{lotusRequests.delete(id);}
}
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
    const work=request.operation==="lotusRequest"||request.operation==="lotusCancel"?lotusCommand(request,sender):treeCommand(request);
    work.then(sendResponse,()=>sendResponse({ok:false,error:"tree_service_unavailable"}));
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
        sendResponse(ws.browserLan
          ? {ok:true,transport:"lan-webtransport",host:ws.hostInfo.host,address:ws.hostInfo.address,treeAvailable:ws.hostInfo.treeAvailable}
          : {ok:true,transport:"websocket"});
      }catch(error){sendResponse({ok:false,error:error.message});}
    })();
    return true;
  }
  return false;
});
