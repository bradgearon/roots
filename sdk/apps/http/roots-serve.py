"""Installed raw GGUF API front end. Only transport is Python."""
import argparse
import importlib.util
import os
from pathlib import Path
import sys

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--installed-host", type=Path, required=True, help=argparse.SUPPRESS)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--host", type=Path)
    p.add_argument("--port", type=int, default=18083)
    p.add_argument("--auth", choices=("none", "key"))
    p.add_argument("--prompt-mode", choices=("raw", "chat", "formatted"), default="chat")
    p.add_argument("--attention", choices=("stock", "recursive", "mesh"))
    p.add_argument("--selection")
    p.add_argument("--tokens")
    for name in ("gpu-layers", "context", "threads", "threads-batch", "operation-memo-mib", "partial-memo-mib"):
        p.add_argument("--" + name, type=int)
    p.add_argument("--elastic-kv", action="store_true")
    p.add_argument("--verbose", "-v", action="store_true")
    a = p.parse_args()
    host = (a.host or a.installed_host).resolve()
    if not host.is_file():
        p.error("installed RAX host not found; repair installation or use --host")
    if not a.model.is_file():
        p.error("model file not found")
    if not 1024 <= a.port <= 65535:
        p.error("port outside 1024..65535")
    if a.auth == "key" and not os.environ.get("ROOTS_RESIDENT_API_KEY"):
        p.error("set ROOTS_RESIDENT_API_KEY before using --auth key")
    if a.auth == "none":
        os.environ.pop("ROOTS_RESIDENT_API_KEY", None)
    script = Path(__file__).with_name("serve-gemma-native.py")
    args = [str(script), "--backend", "rax", "--exe", str(host), "--gguf",
            str(a.model.resolve()), "--port", str(a.port), "--prompt-mode", a.prompt_mode]
    for name in ("attention", "selection", "tokens", "gpu_layers", "context", "threads", "threads_batch", "operation_memo_mib", "partial_memo_mib"):
        v = getattr(a, name)
        if v is not None:
            args.extend(("--" + name.replace("_", "-"), str(v)))
    if a.elastic_kv:
        args.append("--elastic-kv")
    if a.verbose:
        args.append("--verbose")
    spec = importlib.util.spec_from_file_location("roots_installed_http", script)
    transport = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(transport)
    sys.argv = args
    transport.main()

if __name__ == "__main__":
    main()
