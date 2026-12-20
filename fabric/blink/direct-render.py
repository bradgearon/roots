"""Install a switchable native GPU-rendering baseline and raster probe.
This selects existing Chromium GPU/Graphite backends; not a CUDA renderer.
"""
import argparse
from pathlib import Path
import re

SHELL = Path("content/shell/app/shell_main_delegate.cc")
RASTER = Path("cc/raster/gpu_raster_buffer_provider.cc")
START = r"ShellMainDelegate::BasicStartupComplete\s*\([^{}]*\)\s*\{"
PLAY = r'TRACE_EVENT0\("cc",\s*"GpuRasterBuffer::Playback"\);'
SHELL_BLOCK = '''  // BEGIN ROOTS DIRECT RENDER
  auto* roots_command_line = base::CommandLine::ForCurrentProcess();
  if (!roots_command_line->HasSwitch("type")) {
    const auto roots_render =
        roots_command_line->GetSwitchValueASCII("roots-render");
    if (roots_render == "gpu" || roots_render == "graphite") {
      // Preserve explicitly requested software/disabled backends.
      if (!roots_command_line->HasSwitch("disable-gpu") &&
          !roots_command_line->HasSwitch("disable-gpu-rasterization")) {
        if (!roots_command_line->HasSwitch("enable-gpu-rasterization"))
          roots_command_line->AppendSwitch("enable-gpu-rasterization");
        if (roots_render == "graphite" &&
            !roots_command_line->HasSwitch("disable-skia-graphite") &&
            !roots_command_line->HasSwitch("enable-skia-graphite")) {
          roots_command_line->AppendSwitch("enable-skia-graphite");
        }
      }
    }
  }
  // END ROOTS DIRECT RENDER'''
RASTER_BLOCK = '''  // BEGIN ROOTS DIRECT RENDER
  TRACE_EVENT0("cc", "RootsRender.GpuTilePlayback");
  // END ROOTS DIRECT RENDER'''

def transform(data, anchor, block, remove=False):
    nl = b"\r\n" if b"\r\n" in data else b"\n"
    insert = nl + block.encode().replace(b"\n", nl)
    matches = list(re.finditer(anchor.encode(), data))
    if len(matches) != 1:
        raise ValueError(f"Expected one anchor, found {len(matches)}: {anchor}")
    pos = matches[0].end()
    count = data.count(b"// BEGIN ROOTS DIRECT RENDER")
    if count and (count != 1 or not data[pos:].startswith(insert)):
        raise ValueError("Unexpected existing patch; inspect manually")
    if remove:
        return data[:pos] + data[pos+len(insert):] if count else data
    return data if count else data[:pos] + insert + data[pos:]

def main():
    p=argparse.ArgumentParser()
    p.add_argument("src",type=Path)
    p.add_argument("--remove",action="store_true")
    a=p.parse_args()
    shell=a.src/SHELL
    raster=a.src/RASTER
    s=shell.read_bytes()
    r=raster.read_bytes()
    if b'#include "base/command_line.h"' not in s:
        raise ValueError("Missing CommandLine include; inspect local revision")
    if b'#include "base/trace_event/trace_event.h"' not in r:
        raise ValueError("Missing trace include; inspect local revision")
    patches=[(shell,s,transform(s,START,SHELL_BLOCK,a.remove)),
             (raster,r,transform(r,PLAY,RASTER_BLOCK,a.remove))]
    for path,before,after in patches:
        if before!=after:path.write_bytes(after)
        print(path, "changed" if before!=after else "unchanged")
    print("Removed" if a.remove else "Installed", "native rendering baseline")

if __name__=="__main__":main()
