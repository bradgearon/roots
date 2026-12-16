#!/usr/bin/env python3
"""Compare native full-vocabulary logits against the pinned llama-server.
Each reference request receives exactly the same token prefix; a divergent
prediction is reported without silently changing the reference prefix.
"""
import argparse
import json
import pathlib
import urllib.request
import numpy as np

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokens",nargs="+",type=int,required=True)
    p.add_argument("--logits",type=pathlib.Path,required=True)
    p.add_argument("--predictions",type=int,default=1)
    p.add_argument("--url",default="http://127.0.0.1:8080/completion")
    p.add_argument("--max-logprob-error",type=float,default=None)
    a=p.parse_args()
    if not 1<=a.predictions<=32 or not a.tokens or any(x<0 for x in a.tokens):
        p.error("invalid sequence")
    if a.max_logprob_error is not None and (not np.isfinite(a.max_logprob_error) or a.max_logprob_error<0):
        p.error("invalid error tolerance")
    tokens=list(a.tokens)
    mismatches=0;max_error=0.
    for step in range(1,a.predictions+1):
        path=a.logits if a.predictions==1 else pathlib.Path(str(a.logits)+"."+str(step))
        if path.stat().st_size%4 or not 0<path.stat().st_size<=1<<30:
            raise ValueError("invalid native logit extent")
        raw=np.fromfile(path,dtype="<f4").astype(np.float64)
        if not np.isfinite(raw).all():raise ValueError("nonfinite native logits")
        native=int(np.argmax(raw));maximum=float(raw[native])
        logz=maximum+float(np.log(np.exp(raw-maximum).sum()))
        req=urllib.request.Request(a.url,data=json.dumps(dict(prompt=tokens,n_predict=1,temperature=0,
            return_tokens=True,n_probs=10,cache_prompt=False)).encode(),headers={"Content-Type":"application/json"})
        with urllib.request.urlopen(req,timeout=120) as response: ref=json.load(response)
        if len(ref.get("tokens",[]))!=1 or len(ref.get("completion_probabilities",[]))!=1:
            raise ValueError("reference did not return one token and probabilities")
        if int(ref.get("tokens_evaluated",-1))!=len(tokens):
            raise ValueError("reference evaluated a different token count")
        ref_id=int(ref["tokens"][0]);top=ref["completion_probabilities"][0]["top_logprobs"]
        errors=[]
        for item in top:
            ident=int(item["id"]);expected=float(item["logprob"])
            if not 0<=ident<len(raw) or not np.isfinite(expected):raise ValueError("invalid reference probability")
            actual=float(raw[ident]-logz);err=abs(actual-expected);errors.append(err)
            print(f"step={step} id={ident} roots_logprob={actual:.8f} llama_logprob={expected:.8f} abs_error={err:.8f}")
        native_top=set(np.argsort(-raw,kind="stable")[:len(top)].tolist())
        overlap=len(native_top.intersection(int(x["id"]) for x in top))
        err=max(errors,default=0.);max_error=max(max_error,err)
        match=native==ref_id;mismatches+=not match
        print(f"step={step} roots={native} llama={ref_id} match={match} top_overlap={overlap}/{len(top)} max_logprob_error={err:.8f}",flush=True)
        tokens.append(native)
    print(f"predictions={a.predictions} mismatches={mismatches} max_reference_top_logprob_error={max_error:.8f}")
    return int(bool(mismatches) or (a.max_logprob_error is not None and max_error>a.max_logprob_error))

if __name__=="__main__":
    raise SystemExit(main())
