import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { webcrypto, createHmac } from "node:crypto";
import vm from "node:vm";
const key="a".repeat(64),pin="b".repeat(64),tls="c".repeat(64);
const state={token:key},connections=[],locals=[],sent=[];
let localEnabled=false,lanEnabled=true,fetchUrl="";
const event=()=>({addListener(fn){this.listener=fn;}});
class WS {
  static CONNECTING=0;static OPEN=1;static CLOSED=3;
  constructor(){locals.push(this);this.readyState=0;queueMicrotask(()=>{
    if(this.readyState===3)return;
    if(localEnabled){this.readyState=1;this.onopen?.();}
    else{this.readyState=3;this.onclose?.();}
  });}
  send(value){if(JSON.parse(value).type==="auth")queueMicrotask(()=>this.onmessage?.({data:'{"type":"auth","ok":true}'}));}
  close(){this.readyState=3;this.onclose?.();}
}
class WT {
  constructor(url,options){
    this.url=url;this.options=options;connections.push(this);
    this.ready=Promise.resolve();this.closed=new Promise(resolve=>this.finish=resolve);
  }
  async createBidirectionalStream(){
    let controller;
    const readable=new ReadableStream({start(c){controller=c;}});
    this.controller=controller;
    const writable=new WritableStream({write(frame){
      const message=JSON.parse(new TextDecoder().decode(frame.subarray(4)));sent.push(message);
      const reply=message.type==="auth"?{type:"auth",ok:true,pin,host:"DESKTOP",treeAvailable:true}:
        message.type==="invoke"&&message.capability==="language.translate"?{type:"result",id:message.id,ok:true,capability:message.capability,output:{translation:"hello"}}:
        message.type==="tree"&&message.path!=="/mesh/lotus/translate"?{type:"treeResult",id:message.id,httpOk:true,result:{ok:true,count:42}}:null;
      if(!reply)return;
      const data=new TextEncoder().encode(JSON.stringify(reply)),bytes=new Uint8Array(data.length+4);
      new DataView(bytes.buffer).setUint32(0,data.length,true);bytes.set(data,4);
      controller.enqueue(bytes.subarray(0,2));controller.enqueue(bytes.subarray(2));
    }});
    return {readable,writable};
  }
  close(){this.finish();try{this.controller?.close();}catch{}}
}
const chrome={
  storage:{local:{setAccessLevel:async()=>{},get:async keys=>Object.fromEntries((Array.isArray(keys)?keys:[keys]).map(k=>[k,state[k]])),set:async values=>Object.assign(state,values)},onChanged:event()},
  tabs:{onActivated:event()},windows:{onFocusChanged:event()},permissions:{onRemoved:event()},
  runtime:{id:"test-extension",getURL:path=>"chrome-extension://test-extension/"+path,onMessage:event()}
};
const context=vm.createContext({chrome,WebSocket:WS,WebTransport:WT,crypto:webcrypto,TextEncoder,TextDecoder,
  ReadableStream,WritableStream,atob,console,queueMicrotask,setTimeout,clearTimeout,setInterval,clearInterval,AbortController,AbortSignal,DOMException,
  fetch:async url=>{fetchUrl=url;return {ok:true,json:async()=>({pin:"not-valid"})};}});
vm.runInContext(readFileSync(new URL("../../chrome-extension/roots-translate/background.js",import.meta.url),"utf8"),context);
const run=source=>vm.runInContext(source,context);
try {
  assert.equal(await run('mac("'+key+'","roots.browser.name.v2")'),createHmac("sha256",Buffer.from(key,"hex")).update("roots.browser.name.v2").digest("hex"));
  await assert.rejects(run("discoverHost('"+key+"',null,null,AbortSignal.timeout(1000))"),/invalid_host_identity/);
  assert.ok(fetchUrl.startsWith("http://roots-"));
  assert.ok(fetchUrl.includes(".local:8225/"));
  assert.ok(!fetchUrl.includes(key),"discovery must not transmit the key");
  context.stateTokenForTest=key;
  context.fakeDiscover=async(_key,expectedPin)=>{
    if(!lanEnabled)throw new Error("roots_host_not_found");
    if(expectedPin&&expectedPin!==pin)throw new Error("invalid_host_identity");
    return {pin,tls,name:"DESKTOP",hostname:"roots-example.local",address:"192.168.1.20",treeAvailable:true};
  };
  run("discoverHost=fakeDiscover");
  const [one,two]=await Promise.all([run("getSocket('"+key+"')"),run("getSocket('"+key+"')")]);
  assert.equal(one,two);
  assert.equal(connections.length,1);
  assert.equal(state.hostBinding.pin,pin);
  assert.equal(connections[0].options.serverCertificateHashes[0].value.length,32);
  assert.equal((await run('treeCall("/status")')).count,42);
  assert.equal((await run('translate({text:"bonjour",targetLang:"en"},stateTokenForTest,AbortSignal.timeout(1000))')).translation,"hello");
  assert.ok(sent.some(m=>m.type==="invoke"&&m.capability==="language.translate"),"Translation uses the shared Axon envelope");
  const sender={id:"test-extension",url:"chrome-extension://test-extension/tree.html"};
  context.sender=sender;
  const id="12345678-1234-1234-1234-123456789abc";
  const request={operation:"lotusRequest",requestId:id,path:"/lotus/local"};
  context.lotusRequest=request;
  assert.equal((await run("lotusCommand(lotusRequest,sender)")).count,42);
  assert.ok(sent.some(m=>m.type==="tree"&&m.path==="/lotus/local"));
  context.lotusRequest={...request,path:"/not-authorized"};
  assert.equal((await run("lotusCommand(lotusRequest,sender)")).ok,false);
  context.lotusRequest={...request,path:"/mesh/lotus/translate",body:{texts:["test"]}};
  const pending=run("lotusCommand(lotusRequest,sender)");
  while(!sent.some(m=>m.type==="tree"&&m.path==="/mesh/lotus/translate"))await new Promise(r=>setTimeout(r,1));
  context.cancelRequest={operation:"lotusCancel",requestId:id};
  assert.equal((await run("lotusCommand(cancelRequest,sender)")).cancelled,true);
  assert.equal((await pending).error,"cancelled");
  await new Promise(r=>setTimeout(r,1));
  assert.ok(sent.some(m=>m.type==="treeCancel"),"Remote cancel routed to same authenticated stream.");
  run("resetRoute()");localEnabled=true;
  await run("getSocket('"+key+"')");
  assert.equal(connections.length,2);assert.equal(locals.length,1);
  run("resetRoute()");lanEnabled=false;
  await assert.rejects(run("getSocket('"+key+"')"),/roots_host_not_found/);
  assert.equal(locals.length,1,"bound desktop must not silently switch");
  run("resetRoute()");delete state.hostBinding;
  assert.equal((await run("getSocket('"+key+"')")).browserLan,undefined);
  assert.equal(locals.length,2);
  run("resetRoute()");delete state.hostBinding;state.token=key+":"+pin;
  await assert.rejects(run("getSocket(\'"+state.token+"\')"),/roots_host_not_found/);
  assert.equal(locals.length,2,"Explicit host pin never silently routes to localhost.");
  console.log("Browser-only LAN routing checks passed.");
} finally {run("resetRoute()");}
