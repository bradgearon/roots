"""Local MEOW web service. Public HTTP GET, optional reader mode, optional GPU ranking.
One request at a time, atomic request/result files, no executable commands in requests.
"""
import argparse
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import time
from web_ingress import fetch_page, search, records, clip, clean, public_url, PROVIDERS
from file_reader import local_file
import ketch_provider

ID = re.compile(r"[a-f0-9]{32}")
WORD = re.compile(r"[a-z0-9]{3,32}")
MAX_RESULT = 3200

def terms(query):
    return list(dict.fromkeys(WORD.findall(query.lower())))[:16]

def retrieve(op, value, provider, file_root=None):
    if op == "read":
        return [local_file(value,file_root)]
    if op == "fetch":
        public_url(value)
        return [fetch_page(value)]
    if op != "search":
        raise ValueError("unknown operation")
    return list(search(value, provider, 5, False))

def rank(items, query, exe=None):
    keys = terms(query)
    passages = []
    for url, title, body in items:
        # Source URLs are retained separately; extract at most 12 passages/source.
        for text in records(url, title, body, 40 if len(items)==1 else 12):
            passages.append((url, title, text))
    if not passages:
        raise ValueError("no readable passages")
    if exe:
        with tempfile.TemporaryDirectory(prefix="roots-web-") as tmp:
            root = pathlib.Path(tmp)
            obs = root / "observations.jsonl"
            args = [str(exe), "--event-bus", "--preserve-case", "--observe", str(obs),
                    "--observe-all", "--quiet", "--slots", "1"]
            if keys:
                interests = root / "interests.txt"
                interests.write_text("\n".join(keys) + "\n", encoding="ascii")
                args += ["--filter-file", str(interests)]
            data = ("\n".join(p[2] for p in passages) + "\n").encode("utf-8")
            proc = subprocess.run(args, input=data, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, timeout=30, check=True)
            rows = [json.loads(s) for s in obs.read_text(encoding="utf-8").splitlines() if s]
            if len(rows) != len(passages):
                raise ValueError("Fabric observation count differs from submitted passages")
            scores = {}
            for row in rows:
                seq = row["sequence"]
                if not 1 <= seq <= len(passages) or seq in scores or row["text"] != passages[seq-1][2]:
                    raise ValueError("Fabric passage correlation failed")
                scores[seq] = row["score"]
            print("web_gpu_ranked=%d" % len(scores), flush=True)
            ranked = sorted(range(len(passages)), key=lambda i: (-scores[i+1], i))
    else:
        ranked = sorted(range(len(passages)), key=lambda i:
                        (-sum(passages[i][2].lower().count(k) for k in keys), i))
    # Source diversity first, then additional useful passages. Preserve URLs
    # even if the 512-byte Fabric record used a shorter source identifier.
    order, seen = [], set()
    for i in ranked:
        if passages[i][0] not in seen:
            seen.add(passages[i][0])
            order.append(i)
    order += [i for i in ranked if i not in order]
    result = ""
    for i in order[:8]:
        url, title, text = passages[i]
        block = "Source: " + clip(url, 500) + "\n" + text + "\n"
        if len((result + block).encode()) > MAX_RESULT:
            break
        result += block
    if not result:
        raise ValueError("no passages within result budget")
    return result

def process(path, provider, exe, file_root=None, ketch=None):
    job = path.stem
    if not ID.fullmatch(job):
        return
    work = path.with_suffix(".work")
    try:
        path.rename(work)
    except FileNotFoundError:
        return
    try:
        with work.open("rb") as f:
            data = f.read(4097)
        if len(data) > 4096:
            raise ValueError("request too large")
        op, value = data.decode("utf-8").split("\n", 1)
        value = value.strip()
        if not value or len(value.encode()) > 2048:
            raise ValueError("invalid request extent")
        if op == "search" and provider == "ketch":
            if ketch is None:
                raise ValueError("Ketch provider is not configured")
            result = "OK\n" + ketch_provider.search(
                ketch["exe"], value, ketch["mode"], ketch["timeout"],
                ketch["archive"], job, MAX_RESULT)
        else:
            result = "OK\n" + rank(retrieve(op, value, provider, file_root), value, exe)
    except Exception as e:
        # No traceback or provider credentials passed back into model context.
        result = "ERROR\n" + type(e).__name__
        if isinstance(e, ValueError):
            result += ": " + clip(str(e), 180)
    tmp = path.with_suffix(".tmp-result")
    tmp.write_bytes(result.encode("utf-8"))
    os.replace(tmp, path.with_suffix(".res"))
    work.unlink(missing_ok=True)
    print("web_request=" + job + " " + result.split("\n", 1)[0], flush=True)

def self_test():
    from web_ingress import SearchHTML, Page
    p = SearchHTML()
    p.feed('<a class="result__a" href="https://example.com/Case">Example</a><a class="result__snippet">GPU text</a>')
    assert p.rows[0] == ["https://example.com/Case", "Example ", "GPU text "]
    out = rank([("https://example.com/Case", "GPU", "CUDA warp shuffle " * 30)], "warp")
    assert "https://example.com/Case" in out and len(out.encode()) <= MAX_RESULT
    print("web_service_self_test=yes")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--spool", type=pathlib.Path)
    p.add_argument("--provider", choices=PROVIDERS + ["ketch"], default="ketch")
    p.add_argument("--ketch-exe", default=os.environ.get("ROOTS_KETCH_EXE", "ketch"))
    p.add_argument("--ketch-mode", choices=ketch_provider.MODES, default="search")
    p.add_argument("--ketch-timeout", type=int, default=45)
    p.add_argument("--ketch-output-dir", type=pathlib.Path, help="owner-local raw stdout/stderr archive; defaults to spool/ketch-output")
    p.add_argument("--fabric-exe", type=pathlib.Path)
    p.add_argument("--file-root", type=pathlib.Path, help="explicit root for operator-requested /read files")
    p.add_argument("--once", action="store_true")
    p.add_argument("--self-test", action="store_true")
    a = p.parse_args()
    if a.self_test:
        self_test()
        return
    if not a.spool:
        p.error("--spool required")
    a.spool.mkdir(parents=True, exist_ok=True)
    exe = a.fabric_exe.resolve(strict=True) if a.fabric_exe else None
    file_root=a.file_root.resolve(strict=True) if a.file_root else None
    if file_root is not None and not file_root.is_dir():
        p.error("--file-root must be a directory")
    ketch = None
    if a.provider == "ketch":
        if not 1 <= a.ketch_timeout <= 180:
            p.error("--ketch-timeout must be 1..180 seconds")
        try:
            ketch = {"exe": ketch_provider.resolve_exe(a.ketch_exe),
                     "mode": a.ketch_mode, "timeout": a.ketch_timeout,
                     "archive": (a.ketch_output_dir or (a.spool / "ketch-output")).resolve()}
        except (OSError, ValueError) as e:
            p.error(str(e))
        print("web_search_provider=ketch mode=" + a.ketch_mode +
              " raw_output=" + str(ketch["archive"]), flush=True)
    print("web_service_ready=" + str(a.spool.resolve()), flush=True)
    while True:
        for path in sorted(a.spool.glob("*.req"))[:8]:
            process(path, a.provider, exe, file_root, ketch)
        if a.once:
            return
        time.sleep(.1)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
