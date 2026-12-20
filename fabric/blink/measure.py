"""Read-only local CDP sampling of a manually navigated Content Shell page.
pip install websocket-client
"""
import argparse, json, statistics, time, urllib.request
import websocket

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=9225)
    p.add_argument("--seconds", type=int, default=15)
    p.add_argument("--output", default="roots-blink-sample.json")
    p.add_argument("--match", default="")
    a = p.parse_args()
    if not 1 <= a.seconds <= 300:
        p.error("seconds must be 1..300")
    with urllib.request.urlopen(f"http://127.0.0.1:{a.port}/json/list", timeout=5) as r:
        pages = [t for t in json.load(r) if t.get("type") == "page" and a.match in t.get("url","")]
    if len(pages) != 1:
        raise SystemExit("Select exactly one page with --match; available: " + str([t.get("url") for t in pages]))
    page = pages[0]
    ws = websocket.create_connection(page["webSocketDebuggerUrl"], timeout=max(15,a.seconds+10), suppress_origin=True)
    seq = 0
    def call(method, params=None):
        nonlocal seq
        seq += 1
        ws.send(json.dumps({"id":seq,"method":method,"params":params or {}}))
        while True:
            msg=json.loads(ws.recv())
            if msg.get("id")==seq:
                if "error" in msg: raise RuntimeError(msg["error"])
                return msg["result"]
    def metrics():
        return {m["name"]:m["value"] for m in call("Performance.getMetrics")["metrics"]}
    try:
        call("Performance.enable")
        start=metrics()
        # Sample callbacks in a visible page; no artificial DOM changes.
        expr = """new Promise(resolve => {
          const t0=performance.now(), intervals=[]; let last=null, done=false;
          function finish(){if(done)return;done=true;resolve({intervals,elapsed:performance.now()-t0,visibility:document.visibilityState,url:location.href});}
          function tick(t){if(done)return;if(last!==null) intervals.push(t-last);last=t;requestAnimationFrame(tick);}
          requestAnimationFrame(tick);setTimeout(finish,SECONDS*1000);
        })""".replace("SECONDS",str(a.seconds))
        result=call("Runtime.evaluate",{"expression":expr,"awaitPromise":True,"returnByValue":True})
        if "exceptionDetails" in result: raise RuntimeError(result["exceptionDetails"])
        sample=result["result"]["value"]
        end=metrics()
        vals=sorted(sample.pop("intervals"))
        duration=sample["elapsed"]/1000
        sample.update(callbacks=len(vals)+1 if vals else 0,
          callback_hz=(len(vals)+1)/duration if vals else 0,
          p95_interval_ms=vals[min(len(vals)-1,int(.95*(len(vals)-1)))] if vals else None,
          median_interval_ms=statistics.median(vals) if vals else None,
          interval_samples_ms=vals)
        counters=["LayoutCount","RecalcStyleCount","LayoutDuration","RecalcStyleDuration","ScriptDuration","TaskDuration"]
        sample["metric_deltas"]={k:end[k]-start[k] for k in counters if k in start and k in end}
        sample["end_metrics"]=end
        sample["target_url"]=page.get("url")
        with open(a.output,"w",encoding="utf-8") as f: json.dump(sample,f,indent=2)
        print(json.dumps({k:v for k,v in sample.items() if k not in ("interval_samples_ms","end_metrics")},indent=2))
    finally:
        ws.close()

if __name__=="__main__":
    main()
