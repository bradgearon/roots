// Model-free tests of the actual extension discovery and reconnect functions.
const test=require("node:test");
const assert=require("node:assert/strict");
const vm=require("node:vm");
const fs=require("node:fs");
const os=require("node:os");
const path=require("node:path");
const {execFileSync}=require("node:child_process");
const crypto=require("node:crypto");
const base=path.join(__dirname,"../chrome-extension/roots-translate");
const source=fs.readFileSync(path.join(base,"background.js"),"utf8");
const discovery=fs.readFileSync(path.join(base,"browser-discovery.js"),"utf8");
const event=()=>({addListener(){}});
function load(fetch,allowed=[],store={}){
  const sandbox={
    console,crypto:crypto.webcrypto,TextEncoder,TextDecoder,URL,URLSearchParams,AbortController,AbortSignal,
    DOMException,atob,setTimeout,clearTimeout,setInterval,clearInterval,queueMicrotask,fetch,
    navigator:{permissions:{query:async()=>({state:"granted"})}},
    chrome:{
      storage:{local:{setAccessLevel:async()=>{},get:async keys=>typeof keys==="string"?{[keys]:store[keys]}:{},set:async v=>Object.assign(store,v)},onChanged:event()},
      permissions:{contains:async ({origins})=>origins.every(o=>allowed.includes(o)),onRemoved:event()},
      alarms:{get:async()=>({}),create:async()=>{},onAlarm:event()},
      runtime:{onStartup:event(),onInstalled:event(),onMessage:event()},
      tabs:{onActivated:event()},windows:{onFocusChanged:event()}
    }
  };
  vm.createContext(sandbox);
  sandbox.importScripts=name=>{assert.equal(name,"browser-discovery.js");vm.runInContext(discovery,sandbox);};
  vm.runInContext(source+"\n;globalThis.api={keyParts,keyHash,verifyDiscovery,discoverHost,BrowserRootsSocket};",sandbox);
  return sandbox;
}
const secret="a".repeat(64),other="b".repeat(64),tls="c".repeat(64),address="192.168.1.20";
const nonce="d".repeat(64);
function hmac(key,value){return crypto.createHmac("sha256",Buffer.from(key,"hex")).update(value).digest("hex");}
function fixture(){
  const folder=fs.mkdtempSync(path.join(os.tmpdir(),"roots-browser-"));
  try{
    const pem=path.join(folder,"key.pem"),crt=path.join(folder,"cert.der");
    execFileSync("openssl",["req","-x509","-newkey","rsa:2048","-keyout",pem,"-out",crt,
      "-outform","DER","-nodes","-subj","/CN=Roots fixture","-days","1"],{stdio:"ignore"});
    const certificate=fs.readFileSync(crt),key=fs.readFileSync(pem);
    const pin=crypto.createHash("sha256").update(certificate).digest("hex");
    return {pin,reply(nonce){
      const name="Desktop";
      const transcript="roots.browser.host.v2\n"+nonce+"\n"+pin+"\n"+tls+"\n"+name+"\n1\n"+address;
      return {pin,tls,proof:hmac(secret,transcript),name,treeAvailable:true,address,
        certificate:certificate.toString("base64"),signature:crypto.sign("sha256",Buffer.from(transcript),key).toString("base64")};
    }};
  }finally{fs.rmSync(folder,{recursive:true,force:true});}
}
test("legacy saved keys and one-key route hints",async()=>{
  const {api}=load(async()=>{throw new Error("no network");});
  assert.equal(api.keyParts(secret).token,secret);
  assert.equal(api.keyParts(secret+":"+other).pin,other);
  const hinted=secret+":"+other+"@192.168.1.20,10.0.0.2";
  assert.equal(JSON.stringify(api.keyParts(hinted).hints),JSON.stringify([address,"10.0.0.2"]));
  assert.equal(await api.keyHash(hinted),await api.keyHash(secret+":"+other));
  for(const input of [secret+"@"+address,secret+":"+other+"@8.8.8.8",secret+":"+other+"@127.0.0.1",
    secret+":"+other+"@192.168.001.2",secret+":"+other+"@","invalid"])
    assert.equal(api.keyParts(input),null);
});
test("signed discovery verifies identity, nonce, address and certificate",async()=>{
  const f=fixture(),{api}=load(async()=>{throw new Error("no network");});
  const reply=f.reply(nonce);
  assert.equal((await api.verifyDiscovery(secret,f.pin,nonce,reply,"roots-test.local")).address,address);
  for(const [pin,n,r] of [[other,nonce,reply],[f.pin,other,reply],[f.pin,nonce,{...reply,address:"192.168.1.21"}],
    [f.pin,nonce,{...reply,tls:other}],[f.pin,nonce,{...reply,signature:Buffer.from("invalid").toString("base64")}]]){
    await assert.rejects(api.verifyDiscovery(secret,pin,n,r,"roots-test.local"),/invalid_host_identity/);
  }
});
test("mDNS failure resolves a specifically permitted route without sending the key",async()=>{
  const f=fixture(),calls=[];
  const fetch=async url=>{
    const u=new URL(url);calls.push(u);
    if(u.hostname.endsWith(".local"))throw new TypeError("DNS unavailable");
    assert.equal(u.hostname,address);
    assert.equal(u.searchParams.get("proof"),hmac(secret,"roots.browser.query.v2\n"+u.searchParams.get("nonce")));
    assert(!url.includes(secret));
    return {ok:true,status:200,json:async()=>f.reply(u.searchParams.get("nonce"))};
  };
  const {api}=load(fetch,["http://"+address+"/*"]);
  const host=await api.discoverHost(secret,f.pin,null,[address],new AbortController().signal);
  assert.equal(host.address,address);assert.equal(calls.length,2);
  const denied=load(fetch).api;
  await assert.rejects(denied.discoverHost(secret,f.pin,null,[address],new AbortController().signal),/roots_host_not_found/);
});
test("diagnostic distinguishes missing QUIC from failed discovery",async()=>{
  const {api}=load(async()=>({status:503,ok:false}));
  await assert.rejects(api.discoverHost(secret,other,null,[],new AbortController().signal),/roots_browser_quic_unavailable/);
});
test("a verified cached certificate is dialed directly after browser restart",async()=>{
  const context=load(async()=>{throw new Error("DNS should not be used");});
  let called="";
  context.WebSocket={CONNECTING:0,OPEN:1,CLOSED:3};
  let closedResolve;
  context.WebTransport=class{
    constructor(url,options){
      called=url;
      assert.equal(Buffer.from(options.serverCertificateHashes[0].value).toString("hex"),tls);
      this.ready=Promise.resolve();this.closed=new Promise(r=>closedResolve=r);
    }
    async createBidirectionalStream(){
      return {writable:{getWriter:()=>({abort:async()=>{}})},readable:{getReader:()=>({read:()=>new Promise(()=>{}),cancel:async()=>{}})}};
    }
    close(){closedResolve();}
  };
  const ws=new context.api.BrowserRootsSocket({token:secret,pin:other,cached:{pin:other,tls,address}});
  await new Promise((resolve,reject)=>{const timer=setTimeout(()=>reject(new Error("cached connect timeout")),1000);ws.onopen=()=>{clearTimeout(timer);resolve();};});
  assert.equal(called,"https://"+address+":8226/roots/browser/v2/socket");
  ws.close();
});
