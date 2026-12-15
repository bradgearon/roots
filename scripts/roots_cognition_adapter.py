"""Bounded, learned activation interfaces for existing native RAX programs.

No rules that solve the task, label lookup, nearest prompt retrieval, teacher
calls, or stored training activations at invocation. SVD factors are learned
parameters; the native executable packages are unchanged.
"""
import hashlib
import math
import struct
import zlib

try:
    import numpy as np
except ImportError as e:
    raise RuntimeError("The cognition learning experiment requires NumPy: python -m pip install numpy") from e

TEXT_DIM=2048
RIDGE=0.01

def need(ok,msg):
    if not ok:raise ValueError(msg)

def fp32(raw):
    need(len(raw)%4==0,"FP32 record extent")
    a=np.frombuffer(raw,dtype="<f4").copy()
    need(np.isfinite(a).all(),"nonfinite FP32 record")
    return a

def text_features(prompts):
    # Stable signed character n-gram feature map. No arithmetic, numeric
    # comparison, option extraction, answer labels, or prompt lookup.
    out=np.zeros((len(prompts),TEXT_DIM),dtype=np.float32)
    for j,p in enumerate(prompts):
        need(isinstance(p,str) and 0<len(p.encode("utf-8"))<=65536,"prompt extent")
        raw=("^"+" ".join(p.lower().split())+"$").encode("utf-8")
        for n in (1,2,3,4):
            for i in range(len(raw)-n+1):
                h=zlib.crc32(raw[i:i+n])
                out[j,h%TEXT_DIM]+=1 if h&0x80000000 else -1
        norm=float(np.linalg.norm(out[j]))
        if norm:out[j]/=norm
    return out

def fit(x,y,ridge=RIDGE):
    """Centered low-rank ridge regression; fit only on discovery records.

    Store the right singular basis and learned coefficient factors, not raw
    exemplars. Fixed regularization avoids selecting hyperparameters on test.
    """
    x=np.asarray(x,dtype=np.float64);y=np.asarray(y,dtype=np.float64)
    if y.ndim==1:y=y[:,None]
    need(x.ndim==y.ndim==2 and len(x)==len(y)>=2 and
         0<x.shape[1]<=65536 and 0<y.shape[1]<=65536 and
         len(x)<=128 and np.isfinite(x).all() and np.isfinite(y).all(),"training extent")
    mean=x.mean(axis=0);bias=y.mean(axis=0)
    u,s,vt=np.linalg.svd(x-mean,full_matrices=False)
    keep=(s>max(float(s[0])*1e-8,1e-12))
    s=s[keep];v=vt[keep];u=u[:,keep]
    penalty=max(float(s[0])**2*ridge,1e-12) if len(s) else 1.
    coeff=(s/(s*s+penalty))[:,None]*(u.T@(y-bias))
    model=dict(mean=mean,basis=v,coeff=coeff,bias=bias)
    return {k:np.asarray(a,dtype="<f4") for k,a in model.items()}

def validate_map(model,ni,no):
    m,v,c,b=(model[k] for k in ("mean","basis","coeff","bias"))
    need(m.shape==(ni,) and b.shape==(no,) and v.ndim==c.ndim==2 and
         v.shape[1]==ni and c.shape==(v.shape[0],no) and v.shape[0]<=128 and
         all(a.dtype==np.dtype("<f4") and np.isfinite(a).all() for a in (m,v,c,b)),"learned map extent")

def apply(model,x):
    a=np.asarray(x,dtype="<f4")
    need(a.ndim==2 and a.shape[1]==len(model["mean"]) and np.isfinite(a).all(),"adapter input extent")
    validate_map(model,a.shape[1],len(model["bias"]))
    y=((a-model["mean"])@model["basis"].T)@model["coeff"]+model["bias"]
    need(np.isfinite(y).all(),"nonfinite learned output")
    return np.asarray(y,dtype="<f4")

def route_labels(ids,allowed):
    return np.asarray([[float(i in row) for i in allowed] for row in ids],dtype="<f4")

def select_ids(scores,allowed,slots):
    scores=np.asarray(scores,dtype="<f4");allowed=np.asarray(allowed,dtype="<i4")
    need(scores.ndim==2 and scores.shape[1]==len(allowed) and np.isfinite(scores).all() and
         len(set(map(int,allowed)))==len(allowed) and 1<=slots<=len(allowed)<=1024 and
         int(allowed.min())>=0,"router extent")
    indices=np.argsort(-scores,axis=1,kind="stable")[:,:slots]
    return allowed[indices]

def target_records(x,ids):
    x=np.asarray(x,dtype="<f4");ids=np.asarray(ids,dtype="<i4")
    need(x.ndim==ids.ndim==2 and len(x)==len(ids) and np.isfinite(x).all(),"routed records")
    return b"".join(i.tobytes()+a.tobytes() for i,a in zip(ids,x))

def route_recall(predicted,actual):
    return sum(len(set(map(int,p))&set(map(int,a))) for p,a in zip(predicted,actual))/sum(map(len,actual))

def sse(x,y):
    return float(np.square(np.asarray(x,dtype=np.float64)-np.asarray(y,dtype=np.float64)).sum())

def ratio(a,b):
    return float(a/b) if b>1e-20 else None

def feature_scale(x):
    return max(float(np.sqrt(np.mean(np.square(np.asarray(x,dtype=np.float64))))),1e-6)

def combine(source,target,slots,scales):
    need(source.ndim==target.ndim==2 and len(source)==len(target) and target.shape[1]%slots==0,"readout extent")
    # The slot-mean is an explicit learned-interface feature, NOT a claim
    # that this reproduces the teacher's gated weighted expert reduction.
    mean=target.reshape(len(target),slots,-1).mean(axis=1)
    return np.concatenate((source/scales[0],mean/scales[1]),axis=1).astype("<f4")

def score(scores,cases):
    labels=["A" if float(s)>=0 else "B" for s in np.asarray(scores).reshape(-1)]
    need(len(labels)==len(cases) and labels,"evaluation extent")
    correct=[p==c["expected"] for p,c in zip(labels,cases)]
    by={}
    for c,ok in zip(cases,correct):
        by.setdefault((c["skill"],c["split"],c["pair"]),[]).append(ok)
    pairs=sum(len(v)==2 and all(v) for v in by.values())
    return dict(correct=sum(correct),total=len(labels),accuracy=sum(correct)/len(labels),
        complete_correct_pairs=pairs,pairs=len(by),predictions=labels)

def full_pairs(indices,cases):
    by={}
    for i in indices:
        c=cases[i];by.setdefault((c["skill"],c["split"],c["pair"]),[]).append(i)
    return sorted(i for v in by.values() if len(v)==2 and {cases[j]["expected"] for j in v}=={"A","B"} for i in v)

def store_maps(path,maps,scales):
    arrays={f"{name}_{key}":a for name,model in maps.items() for key,a in model.items()}
    arrays["scales"]=np.asarray(scales,dtype="<f4")
    np.savez(path,**arrays)

def read_maps(path,manifest):
    dimensions=manifest["map_dimensions"]
    need(set(dimensions)=={"encoder","adapter","router","readout"},"unknown learned maps")
    with np.load(path,allow_pickle=False) as archive:
        keys={f"{name}_{key}" for name in dimensions for key in ("mean","basis","coeff","bias")}|{"scales"}
        need(set(archive.files)==keys,"learned artifact arrays")
        maps={n:{k:archive[f"{n}_{k}"] for k in ("mean","basis","coeff","bias")} for n in dimensions}
        scales=archive["scales"]
    for name,(ni,no) in dimensions.items():validate_map(maps[name],ni,no)
    need(scales.shape==(2,) and np.isfinite(scales).all() and (scales>0).all(),"readout scale")
    return maps,scales

def self_test():
    rng=np.random.default_rng(7)
    x=rng.normal(size=(48,6)).astype("<f4");w=rng.normal(size=(6,9))
    y=x@w+0.7
    m=fit(x[:32],y[:32]);test=apply(m,x[32:])
    assert sse(test,y[32:])<0.03*sse(y[:32].mean(axis=0),y[32:])
    assert text_features(["test A","test A"]).shape==(2,TEXT_DIM)
    assert np.array_equal(text_features(["abc"]),text_features(["abc"]))
    r=select_ids([[0.1,0.7,0.7]],[1,5,9],2)
    assert r.tolist()==[[5,9]] and route_recall(r,[[5,8]])==0.5
    assert target_records([[2.,3.]],r)==struct.pack("<2i2f",5,9,2.,3.)
    c=[dict(skill="comparison",split="validation",pair=1,expected="A"),
       dict(skill="comparison",split="validation",pair=1,expected="B")]
    assert score([1.,-1.],c)["complete_correct_pairs"]==1
    assert full_pairs([0,1],c)==[0,1] and full_pairs([0],c)==[]
    print("roots_cognition_adapter_self_test=yes")

if __name__=="__main__":self_test()
