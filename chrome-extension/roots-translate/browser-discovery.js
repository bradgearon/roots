// Shared key parsing and authenticated desktop discovery. Used only by trusted extension contexts.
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
