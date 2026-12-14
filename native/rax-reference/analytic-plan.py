"""RAX analytical execution planner (RAP1). Standard library; no GPU.
Produces a mathematical method plan, not measured speed or production admission.
GGUF metadata only; never reads weights, benchmarks kernels, or rewrites models.
"""
import argparse
import collections
import fractions
import json
import math
import pathlib
import runpy

HERE = pathlib.Path(__file__).resolve().parent
FORMATS = runpy.run_path(str(HERE / "weight-plan.py"))["FORMATS"]
# type: group width, stored code min/max, integer center, max abs group
# scale multiplier, max unsigned min multiplier, offset semantics.
# Center is applied to the integer code, except legacy original-sum
# compatibility: stock subtracts a HALF-rounded original activation sum.
Q = {
    2: (32, 0, 15, 8, 1, 0, "original_sum"),
    3: (32, 0, 15, 0, 1, 0, "original_sum_affine"),
    6: (32, 0, 31, 16, 1, 0, "original_sum"),
    7: (32, 0, 31, 0, 1, 0, "original_sum_affine"),
    8: (32, -128, 127, 0, 1, 0, "none"),
    10: (16, 0, 3, 0, 15, 15, "integer_sum_affine"),
    11: (16, 0, 7, 4, 32, 0, "centered"),
    12: (32, 0, 15, 0, 63, 63, "integer_sum_affine"),
    13: (32, 0, 31, 0, 63, 63, "integer_sum_affine"),
    14: (16, 0, 63, 32, 128, 0, "centered"),
}
BITS = {2:4,3:4,6:5,7:5,8:8,10:2,11:3,12:4,13:5,14:6}
# These two types have observed exact joint decoder logits on the
# pinned backend. This is evidence, not a universal equivalence proof.
LIVE_EXACT = {12, 13}
SCALAR_BITS = {0:32,1:16,24:8,25:16,26:32,27:64,28:64,30:16}
# Work in logical scalar indices. Partial order is defined independently
# of the physical nibble and high-bit extraction implementation.
def partials(t):
    n = FORMATS[t][1]
    g = Q[t][0]
    if t in (2,3,6,7):
        return [[list(range(8*j,8*j+8))+list(range(16+8*j,24+8*j))]
                for j in range(2)]
    if t == 8:
        return [[list(range(8*j,8*j+8))] for j in range(4)]
    if t in (12,13):
        return [[list(range(32*k+4*j,32*k+4*j+4))+
                 list(range(32*k+16+4*j,32*k+20+4*j))
                 for k in (2*h,2*h+1)] for h in range(4) for j in range(4)]
    if t == 14:
        # Pinned generic MMVQ: two 8-element pieces, four weight
        # groups apart. This is not an assertion of float-bit parity.
        out = []
        for part in range(16):
            g0 = 8*(part//8)+2*((part%8)//4)+(part%4)//2
            j = 8*(part%2)
            out.append([list(range(g*k+j,g*k+j+8)) for k in (g0,g0+4)])
        return out
    # Q2_K/Q3_K: proposed algebraic schedule, not pinned MMVQ order.
    return [[list(range(i,i+8))] for i in range(0,n,8)]

def bounds(t, width):
    _,lo,hi,c,scale,m,mode = Q[t]
    # Signed Q8_1 codes in [-127,127]. Bounds are valid for *any*
    # combination of codes and integer scale factors in these ranges.
    raw = width*max(abs(lo),abs(hi))*127
    centered = width*max(abs(lo-c),abs(hi-c))*127
    su = width*127
    scaled = (centered if mode=="centered" else raw)*scale
    minimum = su*m
    # The legacy original-sum correction uses FP16 original sum,
    # not integer sum. Its float range is not covered by this proof.
    return {"raw_dot_abs":raw,"centered_dot_abs":centered,
            "activation_code_sum_abs":su,"scaled_dot_abs":scaled,
            "minimum_term_abs":minimum,
            "integer_terms_combined_abs":scaled+minimum,
            "int32_safe":max(raw,centered,scaled+minimum)<2**31,
            "exact_fp32_integer_conversion":max(raw,centered,scaled+minimum)<=2**24}

def describe(t):
    name,n,b,family,fields = FORMATS[t]
    d = {"type":t,"name":name,"block_weights":n,"block_bytes":b,
         "bits_per_weight":float(fractions.Fraction(8*b,n)),
         "family":family,"source_preserved":True}
    if t not in Q:
        w = SCALAR_BITS[t]
        d.update({"arithmetic":"native_fma" if t in (0,1,28,30) else "widened_integer",
                  "value_bits":w,"floating":t in (0,1,28,30),
                  "storage":"native_words_or_exact_reference_archive",
                  "batch_method":"native_matrix" if t in (0,1,30) else "native_or_widened",
                  "live_policy":"stock"})
        if t in (24,25,26,27):
            # Signed extrema include -2^(w-1), so positive product
            # can equal 2^(2w-2). Dot of N terms requires a signed
            # width of 1 + bit_length(N * 2^(2w-2)).
            d["signed_product_bits"]=2*w
            d["signed_dot_bits_formula"]="1 + bit_length(N * 2^(2*w-2))"
        return d
    g,lo,hi,c,scale,m,mode=Q[t]
    parts=partials(t)
    # A full block is partitioned without duplicating any weight.
    if sorted(i for p in parts for group in p for i in group)!=list(range(n)):
        raise ValueError("invalid partition "+name)
    for p in parts:
        for group in p:
            if len({i//g for i in group})!=1 or len(group)%4:
                raise ValueError("cross-scale partition "+name)
    d.update({"code_bits":BITS[t],"code_range":[lo,hi],"center":c,
              "weight_group":g,"activation_group":32,"scale_abs_max":scale,
              "minimum_abs_max":m,"offset":mode,
              "groups_per_block":n//g,"logical_partials_per_block":len(parts),
              "partial_group_width":max(len(a) for p in parts for a in p),
              "int_bounds_group":bounds(t,g),
              "int_bounds_partial":bounds(t,max(len(a) for p in parts for a in p)),
              "dot4_per_block":n//4,
              "activation_partial_sum_reusable":mode=="integer_sum_affine",
              "activation_metadata_bytes_per_32":4,
              "activation_codes_bytes_per_32":32,
              "activation_extra_sum_bytes_per_32":8 if mode=="integer_sum_affine" else 0,
              "weight_tile_blocks_for_128B_alignment":128//math.gcd(128,b),
              "metadata_bytes_per_block":b-n*BITS[t]//8,
              "storage":"packed_original_or_lossless_tile_transpose",
              "execution":"packed_dot4_with_group_scale",
              "batch_method":"native_matrix_with_bounded_tile_unpack",
              "live_policy":"qualified_candidate" if t in LIVE_EXACT else "stock",
              "numerical_schedule":"pinned_generic_candidate" if t in (2,3,6,7,8,12,13,14)
              else "algebraic_candidate_not_pinned",
              "partial_groups":parts})
    return d

def prove():
    # Validate layout, integer widths, and exact integer identity on
    # deterministic extreme patterns. No numerical tolerances.
    for t in FORMATS:
        f=describe(t)
        if t not in Q:
            continue
        g,lo,hi,c,scale,m,mode=Q[t]
        n=f["block_weights"]
        assert f["int_bounds_group"]["int32_safe"]
        assert f["int_bounds_partial"]["int32_safe"]
        assert f["int_bounds_group"]["exact_fp32_integer_conversion"]
        assert f["metadata_bytes_per_block"]>=0
        for k in range(8):
            q=[lo if (i+k)%3 else hi for i in range(n)]
            a=[-127 if (i*3+k)%5<2 else 127 for i in range(n)]
            # Algebraic integer oracle. For original-sum policies this
            # checks the integer dot only, not the separate FP16 term.
            direct=[sum((q[i]-c)*a[i] for i in range(j,j+g))
                    for j in range(0,n,g)]
            acc=[0]*(n//g)
            for p in partials(t):
                for ix in p:
                    dot=sum(q[i]*a[i] for i in ix)
                    su=sum(a[i] for i in ix)
                    assert abs(dot)<=bounds(t,len(ix))["raw_dot_abs"]
                    acc[ix[0]//g]+=dot-c*su
            assert direct==acc
            for x in direct:
                assert abs(x)<=f["int_bounds_group"]["centered_dot_abs"]
    # Known geometry and independent expected bounds.
    assert describe(12)["int_bounds_group"]["scaled_dot_abs"]==3840480
    assert describe(13)["int_bounds_group"]["scaled_dot_abs"]==7936992
    assert describe(14)["int_bounds_group"]["scaled_dot_abs"]==8323072
    assert describe(8)["int_bounds_group"]["raw_dot_abs"]==520192
    # Exact affine sum algebra: a shared partial sum may be substituted
    # for the same integer sum; never for the stock original FP16 sum.
    for t in (10,12,13):
        g=Q[t][0]
        a=[(i*11)%255-127 for i in range(FORMATS[t][1])]
        for p in partials(t):
            for ix in p:
                s=sum(a[i] for i in ix)
                assert len(ix)==8 and -1016<=s<=1016
                for m in (0,Q[t][5]):
                    assert m*s==sum(m*a[i] for i in ix)
    return {"validated":True,"formats":len(FORMATS),"quantized_formats":len(Q),
            "proof_scope":"layout partition, integer bounds and algebra only; not floating backend parity"}

def plan_tensor(t,dims,bandwidth,activation_reuse=1):
    if t not in FORMATS or not dims or len(dims)>4 or any(v<=0 for v in dims):
        raise ValueError("unsupported geometry")
    f=describe(t);n=f["block_weights"];b=f["block_bytes"]
    cols=dims[0]
    if cols%n:raise ValueError("incomplete block")
    rows=dims[1] if len(dims)>1 else 1
    experts=math.prod(dims[2:]) if len(dims)>2 else 1
    blocks=rows*cols//n
    size=blocks*b
    d={"type":f["name"],"rows":rows,"cols":cols,"matrices":experts,
       "one_matrix_bytes":size,"tensor_bytes":size*experts,
       "one_matrix_weight_read_us_ideal":size/(bandwidth*1000),
       "all_matrices_weight_read_us_ideal":size*experts/(bandwidth*1000),
       "rank":len(dims),"live_policy":f["live_policy"]}
    if len(dims)<2:
        d["operation"]="scalar_or_vector_not_assumed_matvec"
        return d
    if experts>1:
        d["live_policy"]="stock_moe_or_stacked"
        d["expert_traffic"]="multiply one_matrix_bytes by actual active experts; do not assume all"
    if t not in Q:
        d.update({"operation":"native_matvec_or_matrix","scalar_products":rows*cols})
        return d
    # No materialized FP32 or INT8 weight matrix. We compare compulsory
    # weight bytes for the packed representation with expanded codes
    # preserving original scale metadata. Expansion is not lossy but
    # may cost more bandwidth and residency. No predicted kernel TPS.
    g=Q[t][0]
    prepared=cols//32*36
    affine_sums=cols//32*8 if f["activation_partial_sum_reusable"] else 0
    # For an affine format, the same partial sum is used by every row.
    # Count exact dot4 work in naive per-row vs precomputed sums.
    dots=rows*cols//4
    naive=dots*(2 if affine_sums else 1)
    optimized=dots+(cols//4 if affine_sums else 0)
    expanded=rows*cols+blocks*f["metadata_bytes_per_block"]
    d.update({"operation":"packed_matvec","packed_weight_bytes":size,
              "expanded_int8_weight_bytes":expanded,
              "expanded_weight_traffic_ratio":expanded/size,
              "fp32_weight_bytes":rows*cols*4,
              "integer_dot4":dots,"dot4_with_naive_affine_sums":naive,
              "dot4_with_shared_affine_sums":optimized,
              "dot4_saved":naive-optimized,
              "group_terms":rows*cols//g,
              "prepared_activation_bytes":prepared,
              "partial_sum_bytes":affine_sums,
              "preparation_share_count":activation_reuse,
              "amortized_preparation_bytes_per_projection":(prepared+affine_sums)/activation_reuse,
              "packed_compulsory_io_bytes_lower_bound":size+4*cols+4*rows,
              "expanded_compulsory_io_bytes_lower_bound":expanded+4*cols+4*rows,
              "preferred_storage":"packed",
              "planned_methods":["PREP.Q8_1","DOT4.PACKED",
                 "SUM.REFERENCE" if affine_sums else
                 "SUM.ORIGINAL_HALF" if f["offset"].startswith("original_sum") else
                 "CENTER.SIGNED" if f["offset"]=="centered" else "DOT.SIGNED",
                 "SCALE.GROUP","REDUCE.ORDERED"]})
    return d

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",nargs="?",type=pathlib.Path)
    p.add_argument("--bandwidth-gbps",type=float,default=960,
                   help="assumed decimal GB/s (default example 960, not detected)")
    p.add_argument("--share",type=int,default=1,
                   help="assumed projections sharing one activation; not detected")
    p.add_argument("--shape",nargs=3,type=int,metavar=("GGML_TYPE","ROWS","COLS"))
    p.add_argument("--json",type=pathlib.Path,help="optional RAP1 report output")
    a=p.parse_args()
    if not math.isfinite(a.bandwidth_gbps) or not 0<a.bandwidth_gbps<=1e6 or not 1<=a.share<=1024:
        p.error("invalid cost assumptions")
    if a.model and a.shape:p.error("choose model or shape")
    verified=prove()
    out={"format":"RAP1","proof":verified,"assumed_bandwidth_GBps":a.bandwidth_gbps,
         "assumed_activation_share":a.share,"measured_performance":False,
         "production_enabled":False,"formats":[describe(t) for t in FORMATS],
         "tensors":[],"unknown_types":{}}
    if a.shape:
        t,r,c=a.shape
        out["tensors"].append(plan_tensor(t,[c,r],a.bandwidth_gbps,a.share))
    if a.model:
        catalog=runpy.run_path(str(HERE.parent/"computational-tensor"/"spark-fixture.py"))["catalog"]
        size,base,entries,_=catalog(a.model)
        unknown=collections.Counter()
        for name,(dims,t,offset) in entries.items():
            if t not in FORMATS:unknown[t]+=1;continue
            d=plan_tensor(t,dims,a.bandwidth_gbps,a.share)
            if offset<0 or base+offset+d["tensor_bytes"]>size:
                raise ValueError("tensor extent "+name)
            d["name"]=name;out["tensors"].append(d)
        out["unknown_types"]=dict(unknown)
    if a.json:
        a.json.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    for d in out["formats"]:
        if d["type"] in Q:
            print("rap_format="+d["name"],"bpw="+str(d["bits_per_weight"]),
                  "group="+str(d["weight_group"]),
                  "int32_safe="+str(d["int_bounds_group"]["int32_safe"]).lower(),
                  "fp32_exact_int="+str(d["int_bounds_group"]["exact_fp32_integer_conversion"]).lower(),
                  "live_policy="+d["live_policy"])
    counts=collections.Counter()
    for t in out["tensors"]:counts[t["type"]]+=t["tensor_bytes"]
    for name,bytes_ in counts.most_common():print(f"rap_inventory={name} bytes={bytes_}")
    if a.shape:print(json.dumps(out["tensors"][0],indent=2))
    print("rap_proof_validated=yes formats="+str(verified["formats"]),
          "quantized_formats="+str(verified["quantized_formats"]),
          "tensors="+str(len(out["tensors"])),"unknown_types="+str(out["unknown_types"]),
          "gpu_required=no production_enabled=no")

if __name__=="__main__":
    main()
