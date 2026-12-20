"""Query actual browser GPU feature status via local CDP."""
import argparse,json,urllib.request
from urllib.parse import urlsplit
import websocket
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--port",type=int,default=9225)
    p.add_argument("--output")
    a=p.parse_args()
    with urllib.request.urlopen(f"http://127.0.0.1:{a.port}/json/version",timeout=5) as r: version=json.load(r)
    url=version["webSocketDebuggerUrl"]
    if urlsplit(url).hostname not in ("localhost","127.0.0.1","::1"):raise SystemExit("Non-loopback CDP refused")
    ws=websocket.create_connection(url,timeout=20,suppress_origin=True)
    try:
        ws.send(json.dumps({"id":1,"method":"SystemInfo.getInfo"}))
        while True:
            msg=json.loads(ws.recv())
            if msg.get("id")==1:break
        if "error" in msg:raise RuntimeError(msg["error"])
        report=msg["result"]
        if a.output:
            with open(a.output,"w",encoding="utf-8") as f:json.dump(report,f,indent=2)
        gpu=report.get("gpu",{})
        print(json.dumps({"devices":gpu.get("devices"),"featureStatus":gpu.get("featureStatus"),"auxAttributes":gpu.get("auxAttributes"),"commandLine":report.get("commandLine")},indent=2))
    finally:ws.close()
if __name__=="__main__":main()
