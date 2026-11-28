// Shared control on trusted extension popup and Tree page. The host's persisted
// state is authoritative; closing this page never changes capture.
(() => {
  "use strict";
  const button=document.getElementById("experienceCaptureToggle");
  const label=document.getElementById("experienceCaptureStatus");
  if(!button||!label)return;
  let state=null,busy=false,reading=false,generation=0;
  async function send(operation,values={}){
    const result=await chrome.runtime.sendMessage({type:"rootsTreeCommand",operation,...values});
    if(!result?.ok||!result.state)throw new Error(result?.error||"Host unavailable");
    return result.state;
  }
  function render(s){
    state=s;
    button.textContent=!s.watcherRunning
      ? (s.enabled?"Disable Experience on next launch":"Enable Experience on next launch")
      : (s.enabled?"Pause Experience capture":"Resume Experience capture");
    button.disabled=busy;
    if(s.watcherRunning&&!s.supportsPause){
      label.textContent="Older Surface watcher: stop it with Ctrl+C and restart the updated watcher. Setting is saved, but pause is not verified.";
    }else if(!s.watcherRunning){
      label.textContent=s.enabled
        ?"Off — Surface is not running. Capture resumes on the next Surface launch."
        :"Off — Surface is not running and automatic capture is disabled.";
    }else if(!s.enabled){
      label.textContent=s.translationActive?"Paused — Experience recording off; live translation remains on.":
        s.workerActive?"Pausing — new Experience writes blocked; stopping observation-only reader…":"Paused — Experience recording off.";
    }else if(s.captureActive??(s.workerActive&&s.currentEpoch)){
      label.textContent=s.translationActive?"Active — Experience recording and live translation on.":"Active — Experience recording available.";
    }else{
      label.textContent=s.translationActive?"Resuming Experience recording — live translation stays on.":"Starting Experience recording…";
    }
  }
  function unavailable(){
    state=null;button.textContent="Pause Experience capture";button.disabled=busy;
    label.textContent="Experience status unavailable. Use launch-surface.cmd --pause to stop recording; Ctrl+C stops both recording and live translation.";
  }
  async function refresh(){
    if(busy||reading)return;
    reading=true;const version=++generation;
    try{
      const result=await send("experienceCaptureStatus");
      if(version===generation&&!busy)render(result);
    }catch{
      if(version===generation&&!busy)unavailable();
    }finally{reading=false;}
  }
  button.addEventListener("click",async()=>{
    if(busy)return;
    const enabled=state?.enabled===false;
    busy=true;++generation;button.disabled=true;
    label.textContent=state&&!state.watcherRunning?"Saving next-launch preference…":enabled?"Resuming…":"Pausing…";
    try{
      const result=await send("experienceCaptureSet",{enabled});
      busy=false;render(result);
    }catch{busy=false;unavailable();}
    finally{void refresh();}
  });
  void refresh();
  document.addEventListener("visibilitychange",()=>{if(!document.hidden)void refresh();});
  window.addEventListener("focus",()=>void refresh());
  setInterval(()=>{if(!document.hidden)void refresh();},1500);
})();
