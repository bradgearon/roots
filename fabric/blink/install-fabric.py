"""Install reversible GPU service paint compiler. No GN regeneration needed.
Checks all anchors before writing. Does not replace other local edits.
"""
import argparse
from pathlib import Path
import re
import sys
SHELL = Path("content/shell/app/shell_main_delegate.cc")
HOST = Path("content/browser/gpu/gpu_process_host.cc")
DECODER = Path("gpu/command_buffer/service/raster_decoder.cc")
HEADER = DECODER.parent / "roots_fabric_rects.h"
HERE = Path(__file__).resolve().parent
BEGIN = "// ROOTS FABRIC BEGIN "
END = "// ROOTS FABRIC END "

def edit(text, pattern, tag, replacement, remove=False, flags=0):
    marker = BEGIN + tag
    end = END + tag
    if marker in text or end in text:
        if text.count(marker) != 1 or text.count(end) != 1:
            raise ValueError("Malformed existing marker: " + tag)
        a=text.index(marker); b=text.index(end,a)+len(end)
        # In the installed block the original source is encoded as a comment.
        block=text[a:b]
        m=re.search(r"// ROOTS ORIGINAL ([0-9a-f]+)\n",block)
        if not m: raise ValueError("Missing original: "+tag)
        old=bytes.fromhex(m[1]).decode("utf-8")
        return text[:a]+old+text[b:] if remove else text
    if remove: return text
    matches=list(re.finditer(pattern,text,flags))
    if len(matches)!=1: raise ValueError(f"{tag}: expected one anchor, got {len(matches)}")
    m=matches[0]
    old=m[0]
    block=marker+"\n// ROOTS ORIGINAL "+old.encode().hex()+"\n"+replacement(old)+"\n"+end
    return text[:m.start()]+block+text[m.end():]

def patch_host(s, remove):
    return edit(s,r"(?m)^([ \t]*(?:static )?const char\* const kSwitchNames\[\]\s*=\s*\{)[ \t]*$", "GPU_SWITCH",
                lambda old:old+'\n    "roots-render",',remove)

DEFINITIONS = """
// ROOTS FABRIC BEGIN DEFINITIONS
namespace roots_fabric {
RectCompiler::RectCompiler(bool enabled) : enabled_(enabled) {}
RectCompiler::~RectCompiler() = default;
}  // namespace roots_fabric
// ROOTS FABRIC END DEFINITIONS
"""

def patch_definitions(s, remove):
    marker = BEGIN + "DEFINITIONS"
    end = END + "DEFINITIONS"
    if marker in s or end in s:
        if s.count(marker) != 1 or s.count(end) != 1 or not s.endswith(DEFINITIONS):
            raise ValueError("Unexpected existing RectCompiler definitions")
        return s[:-len(DEFINITIONS)] if remove else s
    return s if remove else s + DEFINITIONS

def patch_decoder(s, remove, deferred_color):
    s=edit(s,r'(?m)^#include "gpu/command_buffer/service/raster_decoder.h"$',"HEADER",
           lambda old:old+'\n#include "gpu/command_buffer/service/roots_fabric_rects.h"',remove)
    s=edit(s,r"(?m)^  while \(!paint_buffer.empty\(\)\) \{$","LOOP",
           lambda old:'''  static const bool roots_enabled =
      base::CommandLine::ForCurrentProcess()->GetSwitchValueASCII("roots-render") ==
      "fabric";
  roots_fabric::RectCompiler roots_compiler(roots_enabled);
'''+old,remove)
    s=edit(s,r"(?m)^([ \t]*)deserialized_op->Raster\(raster_canvas_, playback_params\);$","SUBMIT",
           lambda old:re.match(r"[ \t]*",old)[0]+"roots_compiler.Submit(*deserialized_op, raster_canvas_, playback_params);",remove)
    # Flush before both error exits within the loop; do not change the checks.
    for tag,pattern in [
      ("BAD_OP",r"(?m)^([ \t]*)if \(!deserialized_op\) \{[ \t]*$"),
      ("SAVE_LIMIT",r"(?m)^([ \t]*)if \(raster_canvas_->getSaveCount\(\) >= kMaxRasterSaveCount\) \{[ \t]*$")
    ]:
        # Older revisions lack the save-depth check.
        if tag=="SAVE_LIMIT" and "kMaxRasterSaveCount" not in s and BEGIN+tag not in s:
            continue
        s=edit(s,pattern,tag,lambda old:old+"\n"+re.match(r"[ \t]*",old)[0]+"  roots_compiler.Finish(raster_canvas_, playback_params);",remove)
    s=edit(s,r"(?m)^    paint_buffer = paint_buffer.subspan\(skip\);\n  \}\n\}","FINISH",
           lambda old:old[:-1]+"  roots_compiler.Finish(raster_canvas_, playback_params);\n}",remove)
    return patch_definitions(s, remove)

def patch_shell(s, remove):
    # The earlier direct-render.py baseline is optional. Fabric uses the
    # regular backend; request GPU raster if it isn't explicitly disabled.
    return edit(s,r"(?m)^([^\n]*ShellMainDelegate::BasicStartupComplete\s*\([^{}]*?\)\s*\{)[ \t]*$","SHELL",
      lambda old:old+'''
  auto* roots_fabric_cmd = base::CommandLine::ForCurrentProcess();
  if (!roots_fabric_cmd->HasSwitch("type") &&
      roots_fabric_cmd->GetSwitchValueASCII("roots-render") == "fabric" &&
      !roots_fabric_cmd->HasSwitch("disable-gpu") &&
      !roots_fabric_cmd->HasSwitch("disable-gpu-rasterization") &&
      !roots_fabric_cmd->HasSwitch("enable-gpu-rasterization")) {
    roots_fabric_cmd->AppendSwitch("enable-gpu-rasterization");
  }''',remove)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("src",type=Path)
    p.add_argument("--remove",action="store_true")
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    files={}
    for rel in (SHELL,HOST,DECODER):
        data=(a.src/rel).read_bytes()
        nl="\r\n" if b"\r\n" in data else "\n"
        text=data.decode("utf-8").replace("\r\n","\n")
        files[rel]=(data,nl,text)
    shell,host,decoder=[files[r][2] for r in (SHELL,HOST,DECODER)]
    if not a.remove:
        if '#include "base/command_line.h"' not in shell or '#include "base/command_line.h"' not in decoder:
            raise ValueError("Missing command_line include in local revision")
    flags=(a.src/"cc/paint/paint_flags.h").read_text(encoding="utf-8")
    header=(HERE/"roots_fabric_rects.h").read_text(encoding="utf-8")
    if "getPaintColor()" in flags:
        header=header.replace("f.getPathEffect())","f.getPathEffect() || f.getPaintColor().has_deferred_color())")
    # The style enum has varied across revisions. Use SkPaint's enum via cast
    # instead of relying on a Chromium enum spelling.
    header=header.replace("f.getStyle() != cc::PaintFlags::kFill_Style","static_cast<SkPaint::Style>(f.getStyle()) != SkPaint::kFill_Style")
    for api in ("getColor4f","getStyle","getBlendMode","isAntiAlias","isDither","getLooper","getShader","getColorFilter","getImageFilter","getPathEffect"):
        if not a.remove and api not in flags:raise ValueError("PaintFlags API unavailable: "+api)
    hpath=a.src/HEADER
    if hpath.exists():
        installed = hpath.read_text(encoding="utf-8")
        previous = header.replace(
            "  explicit RectCompiler(bool enabled);\n  ~RectCompiler();",
            "  explicit RectCompiler(bool enabled) : enabled_(enabled) {}")
        if installed not in (header, previous):
            raise ValueError("Existing Roots header differs; inspect manually: "+str(hpath))
    patched={SHELL:patch_shell(shell,a.remove),HOST:patch_host(host,a.remove),
             DECODER:patch_decoder(decoder,a.remove,"getPaintColor()" in flags)}
    if a.check:
        for rel,s in patched.items():print("would change" if s!=files[rel][2] else "unchanged",rel)
        return
    if not a.remove and (not hpath.exists() or hpath.read_bytes()!=header.encode("utf-8")):
        hpath.write_bytes(header.encode("utf-8"))
    for rel,s in patched.items():
        data,nl,old=files[rel]
        if s!=old:(a.src/rel).write_bytes(s.replace("\n",nl).encode("utf-8"))
        print(rel,"changed" if s!=old else "unchanged")
    if a.remove and hpath.exists():hpath.unlink()
    print("Roots Fabric rectangle compiler", "removed" if a.remove else "installed")
if __name__=="__main__":
    try: main()
    except (ValueError,OSError) as e:sys.exit(str(e))
