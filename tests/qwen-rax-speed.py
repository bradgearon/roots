"""Extract full native Q8 projections and compare RAX2 to the real graph.

Run locally with the speech server stopped. No network or model mutation.
"""
import argparse
import importlib.util
import pathlib
import subprocess
import tempfile

ROOT=pathlib.Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=pathlib.Path,required=True)
    p.add_argument("--exe",type=pathlib.Path,required=True)
    p.add_argument("--stack",choices=("talker","code_pred"),default="code_pred")
    p.add_argument("--layer",type=int,default=0)
    p.add_argument("--activation-dir",type=pathlib.Path,help="optional local full FP32 input samples per projection, named TENSOR.f32")
    p.add_argument("--grouped-only",action="store_true",help="compare common-input QKV and gate/up as one graph")
    a=p.parse_args()
    spec=importlib.util.spec_from_file_location("ranges",ROOT/"native/memory-fabric/audio-model-ranges.py")
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    index={t["name"]:t for t in mod.gguf(a.model)["tensors"]}
    names=[f"{a.stack}.blk.{a.layer}.{suffix}.weight" for suffix in ("attn_q","attn_k","attn_v","attn_output","ffn_gate","ffn_up","ffn_down")]
    names.append("talker.codec_head.weight" if a.stack=="talker" else "code_pred.lm_head.0.weight")
    with tempfile.TemporaryDirectory(prefix="qwen-rax-speed-") as folder,a.model.open("rb") as model:
        prefix=f"{a.stack}.blk.{a.layer}."
        groups=[("qkv",[prefix+"attn_"+x+".weight" for x in ("q","k","v")]),
                ("gate_up",[prefix+"ffn_"+x+".weight" for x in ("gate","up")])] if a.grouped_only else [(name,[name]) for name in names]
        for label,members in groups:
            tensors=[index[name] for name in members]
            if any(t["dtype"]!="Q8_0" for t in tensors):
                print(f"qwen_rax_skip tensor={label} reason=non_q8",flush=True);continue
            cols=tensors[0]["shape"][1]
            segments=[]
            path=pathlib.Path(folder)/"projection.bin"
            with path.open("wb") as out:
                for t in tensors:
                    rows,k=t["shape"]
                    if k!=cols or cols%32 or rows*cols//32*34!=t["bytes"]: raise ValueError("Q8 geometry")
                    model.seek(t["offset"]);raw=model.read(t["bytes"])
                    if len(raw)!=t["bytes"]: raise ValueError("truncated Q8")
                    out.write(raw);segments.append(rows)
            args=[str(a.exe.resolve()),str(path),str(sum(segments)),str(cols)]
            if a.activation_dir:
                activation=a.activation_dir/(members[0]+".f32")
                if not activation.is_file(): raise ValueError("missing activation "+str(activation))
                args.append(str(activation))
            if len(segments)>1: args.append("--segments="+",".join(map(str,segments)))
            print(f"qwen_rax_tensor={label} stack={a.stack} segments={len(segments)}",flush=True)
            subprocess.run(args,check=True)
    print("qwen_rax_projection_speed_complete=yes",flush=True)
if __name__=="__main__": main()
