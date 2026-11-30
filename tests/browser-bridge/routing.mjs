import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { webcrypto } from "node:crypto";
import vm from "node:vm";
const key="a".repeat(64),pin="b".repeat(64);
const state={token:key},native=[],locals=[];
let localEnabled=false,nativeEnabled=true;
const event=()=>({addListener(fn){this.listener=fn;}});
class WS {
  static CONNECTING=0;static OPEN=1;static CLOSED=3;
  constructor(){
    locals.push(this);this.readyState=0;
    queueMicrotask(()=>{
      if(this.readyState===3)return;
      if(localEnabled){this.readyState=1;this.onopen?.();}
      else{this.readyState=3;this.onclose?.();}
    });
  }
  send(value){
    const message=JSON.parse(value);
    if(message.type==="auth")queueMicrotask(()=>this.onmessage?.({data:JSON.stringify({type:"auth",ok:true})}));
  }
  close(){this.readyState=3;this.onclose?.();}
}
const chrome={
  storage:{local:{
    setAccessLevel:async()=>{},
    get:async(keys)=>Object.fromEntries((Array.isArray(keys)?keys:[keys]).map(k=>[k,state[k]])),
    set:async(values)=>Object.assign(state,values)
  },onChanged:event()},
  tabs:{onActivated:event()},windows:{onFocusChanged:event()},permissions:{onRemoved:event()},
  runtime:{onMessage:event(),connectNative(name){
    assert.equal(name,"io.roots.browser_bridge");
    const port={onMessage:event(),onDisconnect:event(),frames:[],disconnect(){},postMessage(message){
      this.frames.push(message);
      if(message.type==="auth")queueMicrotask(()=>this.onMessage.listener(nativeEnabled
        ? {type:"auth",ok:true,pin,host:"DESKTOP",address:"192.168.1.20",treeAvailable:true}
        : {type:"auth",ok:false,error:"roots_host_not_found"}));
      if(message.type==="tree")queueMicrotask(()=>this.onMessage.listener({type:"treeResult",id:message.id,httpOk:true,result:{ok:true,count:42}}));
    }};
    native.push(port);return port;
  }}
};
const context=vm.createContext({chrome,WebSocket:WS,crypto:webcrypto,TextEncoder,console,queueMicrotask,
  setTimeout,clearTimeout,setInterval,clearInterval,AbortController,AbortSignal,DOMException});
vm.runInContext(readFileSync(new URL("../../chrome-extension/roots-translate/background.js",import.meta.url),"utf8"),context);
const run=source=>vm.runInContext(source,context);
try{
  assert.equal(run('validToken("'+key+':'+pin+'")'),true);
  const [one,two]=await Promise.all([run("getSocket('"+key+"')"),run("getSocket('"+key+"')")]);
  assert.equal(one,two,"parallel requests should share the discovery");
  assert.equal(native.length,1);
  assert.equal(state.hostBinding.pin,pin);
  assert.equal((await run('treeCall("/status")')).count,42);
  run("resetRoute()");
  localEnabled=true;
  await run("getSocket('"+key+"')");
  assert.equal(native.length,2);
  assert.equal(native[1].frames[0].pin,pin,"reconnect must pin the bound identity");
  assert.equal(native[1].frames[0].address,"192.168.1.20");
  assert.equal(locals.length,1,"bound identity must not silently select a local service");
  run("resetRoute()");
  nativeEnabled=false;
  await assert.rejects(run("getSocket('"+key+"')"),/roots_host_not_found/);
  assert.equal(locals.length,1,"failed binding must not switch hosts");
  run("resetRoute()");
  delete state.hostBinding;
  assert.equal((await run("getSocket('"+key+"')")).nativeBridge,undefined);
  assert.equal(locals.length,2,"unbound local service remains preferred");
  console.log("Browser LAN discovery routing checks passed.");
}finally{run("resetRoute()");}
