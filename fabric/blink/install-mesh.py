"""Reversible native Blink invalidation/lifecycle tracing for the document mesh.
These are observation hooks; they do not substitute the GPU layout prototype.
"""
import argparse
from pathlib import Path
import re
import sys

ROOT=Path("third_party/blink/renderer/core")
HOST=Path("content/browser/renderer_host/render_process_host_impl.cc")
NODE=ROOT/"dom/node.cc"
VIEW=ROOT/"frame/local_frame_view.cc"
BEGIN="// ROOTS MESH BEGIN "
END="// ROOTS MESH END "

def patch(s,pattern,tag,add,remove=False):
    start=BEGIN+tag+"\n"
    end=END+tag+"\n"
    if start in s or end in s:
        if s.count(start)!=1 or s.count(end)!=1:
            raise ValueError("Unexpected markers: "+tag)
        a=s.index(start);b=s.index(end,a)+len(end)
        if s[a:b]!=start+add+end:
            if tag=="FORWARD" and s[a:b]==start+LEGACY_FORWARD+end:
                if remove:return s[:a]+s[b:]
                return s[:a]+start+add+end+s[b:]
            raise ValueError("Modified mesh hook: "+tag)
        return s[:a]+s[b:] if remove else s
    if remove:return s
    matches=list(re.finditer(pattern,s,re.M))
    if len(matches)!=1:raise ValueError(f"{tag}: expected one anchor, got {len(matches)}")
    pos=matches[0].end()
    return s[:pos]+start+add+end+s[pos:]

def includes(s,tag,remove):
    own_header={
        "NODE_INCLUDE":"third_party/blink/renderer/core/dom/node.h",
        "VIEW_INCLUDE":"third_party/blink/renderer/core/frame/local_frame_view.h",
    }[tag]
    include='#include "base/command_line.h"\n'
    pattern=r'^#include "'+re.escape(own_header)+r'"[ \t]*\n'
    if BEGIN+tag in s or END+tag in s or (include not in s and not remove):
        return patch(s,pattern,tag,include,remove)
    return s

MODE='''  static const bool roots_mesh_enabled =
      base::CommandLine::ForCurrentProcess()->HasSwitch("roots-mesh") ||
      base::CommandLine::ForCurrentProcess()->GetSwitchValueASCII(
          "roots-render") == "fabric";
'''
def node(s,remove):
    if not remove and "Node::GetDomNodeId()" not in s:
        raise ValueError("Local Blink DOM ID API differs")
    s=includes(s,"NODE_INCLUDE",remove)
    return patch(s,r'^  StyleChangeType existing_change_type = GetStyleChangeType\(\);\n',"DIRTY",MODE+'''  if (roots_mesh_enabled) {
    TRACE_EVENT_INSTANT("blink", "RootsMesh.StyleDirty",
                        "node", GetDomNodeId(),
                        "document", GetDocument().GetDomNodeId(),
                        "parent", parentNode() ? parentNode()->GetDomNodeId() : 0,
                        "change", static_cast<int>(change_type));
  }
''',remove)

def view(s,remove):
    s=includes(s,"VIEW_INCLUDE",remove)
    for tag,fn in [("LAYOUT","UpdateLayout"),("SCENE","PushPaintArtifactToCompositor")]:
        add=MODE+f'''  if (roots_mesh_enabled) {{
    TRACE_EVENT_INSTANT("blink", "RootsMesh.{tag}");
  }}
'''
        s=patch(s,r'^void LocalFrameView::'+fn+r'\([^{}]*?\)\s*\{\n',tag,add,remove)
    s=patch(s,r'^bool LocalFrameView::RunStyleAndLayoutLifecyclePhases\([^{}]*?\)\s*\{\n',"LIFECYCLE_WITNESS",MODE+'''  TRACE_EVENT_INSTANT("blink", "RootsMesh.LifecycleWitness",
                      "enabled", roots_mesh_enabled,
                      "mesh_switch", base::CommandLine::ForCurrentProcess()->HasSwitch("roots-mesh"),
                      "fabric_switch", base::CommandLine::ForCurrentProcess()->GetSwitchValueASCII("roots-render") == "fabric");
''',remove)
    return s

LEGACY_FORWARD = "  if (browser_cmd.HasSwitch(\"roots-mesh\"))\n    renderer_cmd->AppendSwitch(\"roots-mesh\");\n  if (browser_cmd.HasSwitch(\"roots-render\"))\n    renderer_cmd->AppendSwitchASCII(\n        \"roots-render\", browser_cmd.GetSwitchValueASCII(\"roots-render\"));\n"

def host(s,remove):
    return patch(s,r'^void RenderProcessHostImpl::PropagateBrowserCommandLineToRenderer\([^{}]*?\)\s*(?:const\s*)?\{\n',"FORWARD",
      LEGACY_FORWARD+'''  TRACE_EVENT_INSTANT("blink", "RootsMesh.RendererForward",
                      "browser_mesh", browser_cmd.HasSwitch("roots-mesh"),
                      "renderer_mesh", renderer_cmd->HasSwitch("roots-mesh"),
                      "browser_fabric", browser_cmd.GetSwitchValueASCII("roots-render") == "fabric",
                      "renderer_fabric", renderer_cmd->GetSwitchValueASCII("roots-render") == "fabric");
''',remove)

def main():
    p=argparse.ArgumentParser();p.add_argument("src",type=Path)
    p.add_argument("--check",action="store_true");p.add_argument("--remove",action="store_true");a=p.parse_args()
    staged=[]
    for rel,fn in [(HOST,host),(NODE,node),(VIEW,view)]:
        path=a.src/rel;raw=path.read_bytes();nl="\r\n" if b"\r\n" in raw else "\n";s=raw.decode("utf-8").replace("\r\n","\n")
        out=fn(s,a.remove);staged.append((path,raw,out.replace("\n",nl).encode("utf-8")))
    for path,raw,out in staged:
        print("would change" if a.check and raw!=out else "changed" if raw!=out else "unchanged",path)
        if not a.check and raw!=out:path.write_bytes(out)
    print("Mesh trace hooks only; native layout remains authoritative.")
if __name__=="__main__":
    try:main()
    except (ValueError,OSError) as e:sys.exit(str(e))
