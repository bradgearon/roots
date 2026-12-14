#!/usr/bin/env python3
"""Compare the reusable single-token graph with independent full-prefix oracle."""
import argparse
import importlib.util
import pathlib
import subprocess
import sys
import tempfile
import numpy as np

ROOT=pathlib.Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("session",ROOT/"tests/qwen-native-session.py")
session=importlib.util.module_from_spec(spec);spec.loader.exec_module(session)

def parity(actual,expected):
    if not np.isfinite(actual).all():
        raise RuntimeError("nonfinite recurrent output")
    delta=actual.astype(np.float64)-expected
    rel=np.linalg.norm(delta)/max(np.linalg.norm(expected),1e-20)
    if rel>.015 or np.any(np.abs(delta)>.03*(1+np.abs(expected))):
        raise RuntimeError(f"recurrent full-prefix parity failed, relative_l2={rel}")
    return float(rel)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exe",type=pathlib.Path,required=True)
    p.add_argument("--model",type=pathlib.Path,required=True)
    a=p.parse_args()
    model=session.Model(a.model)
    with tempfile.TemporaryDirectory(prefix="roots-recurrent-parity-") as folder:
        work=pathlib.Path(folder)
        for stack,cap in (("talker",32),("code_pred",16)):
            fixture=work/(stack+".bin")
            subprocess.run([sys.executable,str(ROOT/"tests/prepare-qwen-native-stack.py"),
                "--model",str(a.model),"--stack",stack,"--rows","3","--output",str(fixture)],check=True)
            with session.Recurrent(a.exe,model,stack,work,cap) as r:
                x=(np.sin(np.arange(3*r.d,dtype=np.float64)*.017)*.15).reshape(3,r.d).astype(np.float32)
                # Existing RFQST01 oracle ends in all normalized hidden rows and
                # last-position head-0 logits. Its implementation recomputes the
                # full causal matrix, independent of the incremental cache.
                count=3*r.d+r.vocab
                with fixture.open("rb") as f:
                    f.seek(-count*4,2);oracle=np.frombuffer(f.read(count*4),dtype="<f4")
                expected=oracle[:3*r.d].reshape(3,r.d);logits=oracle[3*r.d:]
                r.reset()
                h0,_=r.step(x[0]);r.mark_prefix()
                h1,_=r.step(x[1]);h2,scores=r.step(x[2])
                rel=parity(np.stack([h0,h1,h2]),expected)
                lrel=parity(scores,logits)
                if scores.argmax()!=logits.argmax():
                    raise RuntimeError("recurrent head argmax mismatch")
                # Pollute the suffix, restore the fixed prefix, and repeat.
                r.step(np.full(r.d,.37,dtype=np.float32))
                r.restore_prefix()
                h1b,_=r.step(x[1]);h2b,scoresb=r.step(x[2])
                if not (np.array_equal(h1,h1b) and np.array_equal(h2,h2b) and np.array_equal(scores,scoresb)):
                    raise RuntimeError("native prefix restore did not reproduce request")
                r.reset()
                r.prefill(x[0]);r.prefill(x[1])
                scores_only=r.logits(x[2])
                if not np.array_equal(scores,scores_only):
                    raise RuntimeError("trunk-only prefill or logits-only parity")
                r.reset()
                r.prefill_batch(x[:1]);h_batch,s_batch=r.prefill_batch(x[1:],final=True)
                if not np.array_equal(h_batch,h2) or not np.array_equal(s_batch,scores):
                    raise RuntimeError("batched prefill parity")
                print(f"qwen_recurrent_batch_prefill_validated=yes stack={stack}",flush=True)
                print(f"qwen_recurrent_selective_readback_validated=yes stack={stack}",flush=True)
                print(f"qwen_recurrent_parity_validated=yes stack={stack} relative_l2={rel:.8g} logits_relative_l2={lrel:.8g} prefix_replay_exact=yes",flush=True)

if __name__=="__main__":
    main()
