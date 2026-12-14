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
    a=p.parse_args()
    spec=importlib.util.spec_from_file_location("ranges",ROOT/"native/memory-fabric/audio-model-ranges.py")
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    index={t["name"]:t for t in mod.gguf(a.model)["tensors"]}
    names=[f"{a.stack}.blk.{a.layer}.{suffix}.weight" for suffix in ("attn_q","attn_k","attn_v","attn_output","ffn_gate","ffn_up","ffn_down")]
    names.append("talker.codec_head.weight" if a.stack=="talker" else "code_pred.lm_head.0.weight")
    with tempfile.TemporaryDirectory(prefix="qwen-rax-speed-") as folder,a.model.open("rb") as model:
        for name in names:
            t=index[name]
            if t["dtype"]!="Q8_0":
                print(f"qwen_rax_skip tensor={name} dtype={t['dtype']}",flush=True);continue
            rows,cols=t["shape"]
            if cols%32 or rows*cols//32*34!=t["bytes"]: raise ValueError("Q8 geometry")
            model.seek(t["offset"]);raw=model.read(t["bytes"])
            if len(raw)!=t["bytes"]: raise ValueError("truncated Q8")
            path=pathlib.Path(folder)/"projection.bin";path.write_bytes(raw)
            args=[str(a.exe.resolve()),str(path),str(rows),str(cols)]
            if a.activation_dir:
                activation=a.activation_dir/(name+".f32")
                if not activation.is_file(): raise ValueError("missing activation "+name)
                args.append(str(activation))
            print(f"qwen_rax_tensor={name}",flush=True)
            subprocess.run(args,check=True)
    print("qwen_rax_projection_speed_complete=yes",flush=True)
if __name__=="__main__": main()
