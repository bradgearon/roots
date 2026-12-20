"""Public SSE adapter. Emits one sanitized metadata record per line."""
import argparse
import json
import sys
import time
import urllib.request

# Explicit UTF-8 even when stdout is redirected into Windows PowerShell.
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

p = argparse.ArgumentParser()
p.add_argument("--contact", required=True, help="Contact identifier for Wikimedia User-Agent")
p.add_argument("--limit", type=int, default=0)
args = p.parse_args()
url = "https://stream.wikimedia.org/v2/stream/recentchange"
count = 0
while not args.limit or count < args.limit:
    try:
        req = urllib.request.Request(url, headers={
            "Accept": "text/event-stream",
            "User-Agent": f"RootsCurrent/0.1 ({args.contact})",
        })
        with urllib.request.urlopen(req, timeout=60) as response:
            data = []
            for raw in response:
                line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                if line.startswith("data:"):
                    data.append(line[5:].lstrip())
                elif not line and data:
                    try:
                        event = json.loads("\n".join(data))
                        fields = [event.get(k, "") for k in ("wiki", "title", "type", "comment")]
                        text = " ".join(str(v) for v in fields)
                        print(" ".join(text.split()), flush=True)
                        count += 1
                    except (ValueError, TypeError):
                        pass
                    data.clear()
                    if args.limit and count >= args.limit:
                        break
    except BrokenPipeError:
        sys.exit(0)
    except (OSError, TimeoutError) as e:
        print(f"stream reconnect: {e}", file=sys.stderr)
        time.sleep(3)
