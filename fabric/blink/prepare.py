"""Install reversible native Blink trace probes, with strict source anchors."""
import argparse
from pathlib import Path
import re

PROBES = [
    ("third_party/blink/renderer/core/frame/local_frame_view.cc",
     r"void LocalFrameView::UpdateLayout\(\)\s*\{",
     'TRACE_EVENT0("blink", "RootsFabric.Layout");'),
    ("third_party/blink/renderer/core/frame/local_frame_view.cc",
     r"bool LocalFrameView::RunStyleAndLayoutLifecyclePhases\s*\([^{}]*?\)\s*\{",
     'TRACE_EVENT0("blink", "RootsFabric.StyleAndLayout");'),
]

def transform(text, pattern, probe, remove):
    line = "\n  " + probe
    count = text.count(line)
    matches = list(re.finditer(pattern, text))
    if len(matches) != 1:
        raise ValueError(f"Expected one source anchor for {probe}; got {len(matches)}")
    pos = matches[0].end()
    if count and (count != 1 or not text[pos:].startswith(line)):
        raise ValueError(f"Unexpected existing probe placement: {probe}")
    if remove:
        return text[:pos] + text[pos+len(line):] if count else text
    return text if count else text[:pos] + line + text[pos:]

def main():
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("--remove", action="store_true")
    a = p.parse_args()
    staged = {}
    for rel, pattern, probe in PROBES:
        path = a.src / rel
        text = staged[path] if path in staged else path.read_bytes().decode("utf-8")
        if 'TRACE_EVENT0(' not in text:
            raise ValueError("Trace macro unavailable at " + str(path))
        staged[path] = transform(text, pattern, probe, a.remove)
    for path, text in staged.items():
        data = text.encode("utf-8")
        if data != path.read_bytes():
            path.write_bytes(data)
        print(path)
    print("Native trace probes removed" if a.remove else "Native trace probes installed (instrumentation only)")

if __name__ == "__main__":
    main()
