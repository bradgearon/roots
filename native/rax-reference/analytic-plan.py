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
LIVE_EXACT_SHAPES = {(12,2112,2816),(12,4096,2816),(13,2816,4096),(13,2816,8192)}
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

def prove_paired():
    """Prove the paired packed-word algebra for Q4_K/Q5_K.

    Exhaust all single-byte inputs/high-bit values and groups, then
    check each source bit in a 32-bit word against a lane oracle.
    The operations are disjoint masks/shifts, so the bit basis also
    checks that a neighboring byte never contributes a lane bit.
    """
    mask=0x0f0f0f0f
    high_mask=0x01010101
    cases=0
    for g0 in (0,2,4,6):
        for i in (0,1):
            g=g0+i
            for b in range(256):
                nibble=(b>>(4*i))&15
                assert nibble==(b//(16**i))%16
                for h in range(256):
                    got=nibble|(((h>>g)&1)<<4)
                    assert got==(b//(16**i))%16+16*((h//(2**g))%2)
                    cases+=1
            for bit in range(64):
                w=(1<<bit) if bit<32 else 0
                h=(1<<(bit-32)) if bit>=32 else 0
                got=((w>>(4*i))&mask)|(((h>>g)&high_mask)<<4)
                expected=sum(((((w>>(8*k))&255)//(16**i))%16+
                              16*((((h>>(8*k))&255)//(2**g))%2))<<(8*k) for k in range(4))
                assert got==expected
    # All aligned-load geometry follows from the format block strides.
    for t,offset in ((12,16),(13,48)):
        stride=FORMATS[t][2]
        assert stride%4==0 and offset%4==0
        # Q4_K/Q5_K has 16 ordered parts per 256-code block.
        # Each uses two nibble words, shared across its two groups.
        # Q5_K uses two additional high-bit words; these may be
        # broadcast/coalesced among the lanes and are not unique bytes.
        assert 16*2*4==128
        for g0 in (0,2,4,6):
            for j in range(4):
                assert offset+(g0//2)*32+4*(j+4)+4<=stride
                if t==13:assert 16+4*(j+4)+4<=48
    return cases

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
    paired_cases=prove_paired()
    return {"validated":True,"formats":len(FORMATS),"quantized_formats":len(Q),
            "paired_byte_cases":paired_cases,
            "proof_scope":"layout partition, integer bounds and algebra only; not floating backend parity"}

def alternatives(t, rows, cols, bandwidth, share, rates):
    """Symbolic Pareto search over exact representation transforms.

    All rates are explicit scenario inputs, not device calibration.
    Use separate resources for dot4, logical word extraction and local
    partial-sum traffic. The max is an ideal overlapping resource bound.
    It excludes other instructions, cache misses and graph fragmentation.
    """
    f=describe(t)
    n,b=f["block_weights"],f["block_bytes"]
    blocks=rows*cols//n
    packed=blocks*b
    expanded=rows*cols+blocks*f["metadata_bytes_per_block"]
    dots=rows*cols//4
    affine=f["activation_partial_sum_reusable"]
    # One precomputation per projection group. Q2_K's proposed order and
    # Q4_K/Q5_K each have four disjoint 8-value partials per 32 codes.
    # int16 covers [-1016,1016]. This is a planned compact layout.
    prep=cols//32*36
    sum_bytes=cols//32*8 if affine else 0
    options=[]
    for layout in ("packed","expanded_int8"):
        # Q8_0 already has one signed byte per weight; no redundant route.
        if layout=="expanded_int8" and BITS[t]==8:continue
        for mode in (("row_sum","shared_sum") if affine else ("none",)):
            shared=mode=="shared_sum"
            wbytes=packed if layout=="packed" else expanded
            weight_extracts=dots if layout=="packed" and BITS[t]<8 else 0
            dot_ops=dots
            if mode=="row_sum":dot_ops+=dots
            if shared:dot_ops+=cols//4
            # Preparation shared across compatible projections; compulsory
            # weight/output bytes are never divided by share.
            io=wbytes+4*rows+4*cols/share
            local=rows*cols//8*2 if shared else 0
            x={"method":layout+"_"+mode,"weight_bytes":wbytes,
               "compulsory_global_bytes_per_projection":io,
               "dot4_operations":dot_ops,"logical_weight_words_to_extract":weight_extracts,
               "additional_local_sum_load_bytes":local,
               "prepared_workspace_bytes":prep+(sum_bytes if shared else 0),
               "activation_preparation_share_assumed":share,
               "ideal_weight_and_io_us":io/(bandwidth*1000),
               "implemented":False}
            if rates:
                terms={"memory":io/(bandwidth*1000),
                       "dot4":dot_ops/(rates["dot4"]*1000),
                       "extract":weight_extracts/(rates["extract"]*1000),
                       "local_sum":local/(rates["local"]*1000)}
                x["resource_lower_bound_us"]=max(terms.values())
                x["scenario_bottleneck"]=max(terms,key=terms.get)
                x["scenario_cost_us"]=max(terms.values())+rates["launch"]*(1+1/share)
            options.append(x)
    keys=("compulsory_global_bytes_per_projection","dot4_operations",
          "logical_weight_words_to_extract","additional_local_sum_load_bytes",
          "prepared_workspace_bytes")
    def dominates(a,b):
        return all(a[k]<=b[k] for k in keys) and any(a[k]<b[k] for k in keys)
    for a in options:a["pareto_candidate"]=not any(dominates(b,a) for b in options)
    best=min(options,key=lambda a:a["scenario_cost_us"])["method"] if rates else None
    return options,best

def plan_tensor(t,dims,bandwidth,activation_reuse=1,rates=None):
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
    if (t,rows,cols) not in LIVE_EXACT_SHAPES:
        d["live_policy"]="stock"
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
    options,best=alternatives(t,rows,cols,bandwidth,activation_reuse,rates)
    if t in (12,13):
        # Two groups per logical partial, two nibble words per group;
        # Q5_K additionally loads two high-bit words per group.
        before=blocks*(64 if t==12 else 128)
        after=before//2
        d["paired_word_accesses"]={"original_logical_code_word_reads":before,
            "paired_logical_code_word_reads":after,"avoided_logical_code_word_reads":before-after,
            "unchanged_compulsory_weight_bytes":size,"physical_transactions_measured":False,
            "runtime_route":"q8_1_paired","qualification_pending":True}
    d["candidate_transforms"]=options
    d["scenario_preferred_transform"]=best
    return d

def expert_accounting(t,dims,name,meta):
    if len(dims)!=3 or not any(name.endswith(s) for s in (
        ".ffn_gate_exps.weight",".ffn_up_exps.weight",
        ".ffn_gate_up_exps.weight",".ffn_down_exps.weight")):
        return None
    counts={v for k,v in meta.items() if k.endswith(".expert_count")}
    used={v for k,v in meta.items() if k.endswith(".expert_used_count")}
    e=dims[2]
    if counts!={e} or len(used)!=1:return None
    k=next(iter(used))
    if not isinstance(k,int) or not 1<=k<=e:return None
    _,block,stride,_,_=FORMATS[t]
    if dims[0]%block:raise ValueError("expert geometry")
    one=dims[0]//block*dims[1]*stride
    return {"resident_experts":e,"selected_experts":k,
        "one_expert_bytes":one,"all_expert_bytes":e*one,
        "selected_expert_weight_bytes":k*one,
        "inactive_weight_bytes_not_needed_for_this_projection":(e-k)*one,
        "active_fraction":k/e,
        "broadcast_preparation_workspace_bytes":dims[0]*3//2 if t in LIVE_EXACT else None,
        "per_slot_preparation_workspace_bytes":k*dims[0]*3//2 if t in LIVE_EXACT else None,
        "routed_runtime_candidate":t in LIVE_EXACT,
        "ggml_moe_parity_validated":False,
        "assumption":"one token, metadata top-k distinct valid experts; compulsory packed bytes, not observed traffic"}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",nargs="?",type=pathlib.Path)
    p.add_argument("--bandwidth-gbps",type=float,default=960,
                   help="assumed decimal GB/s (default example 960, not detected)")
    p.add_argument("--share",type=int,default=1,
                   help="assumed projections sharing one activation; not detected")
    p.add_argument("--dot4-gops",type=float,help="assumed billions of four-lane integer dot instructions/s")
    p.add_argument("--extract-gwords",type=float,help="assumed billions of packed logical words extracted/s")
    p.add_argument("--local-gbps",type=float,help="assumed local memory bandwidth in decimal GB/s")
    p.add_argument("--launch-us",type=float,default=0,help="assumed per-kernel submission cost")
    p.add_argument("--shape",nargs=3,type=int,metavar=("GGML_TYPE","ROWS","COLS"))
    p.add_argument("--json",type=pathlib.Path,help="optional RAP1 report output")
    a=p.parse_args()
    if not math.isfinite(a.bandwidth_gbps) or not 0<a.bandwidth_gbps<=1e6 or not 1<=a.share<=1024:
        p.error("invalid cost assumptions")
    if a.model and a.shape:p.error("choose model or shape")
    inputs=(a.dot4_gops,a.extract_gwords,a.local_gbps)
    rates=None
    if not math.isfinite(a.launch_us) or a.launch_us<0:p.error("invalid launch cost")
    if any(v is not None for v in inputs):
        if not all(v is not None and math.isfinite(v) and v>0 for v in inputs):
            p.error("supply all three positive finite scenario resource rates")
        rates=dict(dot4=inputs[0],extract=inputs[1],local=inputs[2],launch=a.launch_us)
    verified=prove()
    e=expert_accounting(12,[2816,1408,128],"blk.0.ffn_gate_up_exps.weight",{"test.expert_count":128,"test.expert_used_count":8})
    assert e and e["all_expert_bytes"]==16*e["selected_expert_weight_bytes"]
    assert e["per_slot_preparation_workspace_bytes"]==8*e["broadcast_preparation_workspace_bytes"]
    assert expert_accounting(12,[2816,1408,128],"unrelated.weight",{"test.expert_count":128,"test.expert_used_count":8}) is None
    # Pure arithmetic regression on a representative real matrix.
    candidates,_=alternatives(12,2112,2816,960,2,None)
    packed_row=next(x for x in candidates if x["method"]=="packed_row_sum")
    packed_shared=next(x for x in candidates if x["method"]=="packed_shared_sum")
    assert packed_row["weight_bytes"]==3345408
    assert packed_shared["weight_bytes"]==packed_row["weight_bytes"]
    assert packed_row["dot4_operations"]-packed_shared["dot4_operations"]==2111*704
    assert packed_shared["prepared_workspace_bytes"]==88*44
    assert all(x["implemented"] is False for x in candidates)
    out={"format":"RAP1","proof":verified,"assumed_bandwidth_GBps":a.bandwidth_gbps,
         "assumed_activation_share":a.share,"scenario_rates":rates,"measured_performance":False,
         "production_enabled":False,"formats":[describe(t) for t in FORMATS],
         "tensors":[],"unknown_types":{}}
    if a.shape:
        t,r,c=a.shape
        out["tensors"].append(plan_tensor(t,[c,r],a.bandwidth_gbps,a.share,rates))
    if a.model:
        catalog=runpy.run_path(str(HERE.parent/"computational-tensor"/"spark-fixture.py"))["catalog"]
        size,base,entries,meta=catalog(a.model)
        unknown=collections.Counter()
        for name,(dims,t,offset) in entries.items():
            if t not in FORMATS:unknown[t]+=1;continue
            d=plan_tensor(t,dims,a.bandwidth_gbps,a.share,rates)
            if offset<0 or base+offset+d["tensor_bytes"]>size:
                raise ValueError("tensor extent "+name)
            d["name"]=name
            expert=expert_accounting(t,dims,name,meta)
            if expert:d["expert_accounting"]=expert
            out["tensors"].append(d)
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
    expert_totals=collections.defaultdict(lambda:[0,0,0,0])
    for d in out["tensors"]:
        e=d.get("expert_accounting")
        if e:
            a_=expert_totals[d["type"]];a_[0]+=1;a_[1]+=e["all_expert_bytes"]
            a_[2]+=e["selected_expert_weight_bytes"];a_[3]+=int(e["routed_runtime_candidate"])
    for typ,(n,stored,selected,candidates) in sorted(expert_totals.items()):
        print(f"rap_expert_inventory={typ} tensors={n} stored_bytes={stored} "
              f"selected_weight_bytes={selected} routed_candidate_tensors={candidates} "
              "metadata_scenario=yes ggml_moe_parity_validated=no")
    if a.shape:print(json.dumps(out["tensors"][0],indent=2))
    print("rap_proof_validated=yes formats="+str(verified["formats"]),
          "quantized_formats="+str(verified["quantized_formats"]),
          "tensors="+str(len(out["tensors"])),"unknown_types="+str(out["unknown_types"]),
          "paired_byte_cases="+str(verified["paired_byte_cases"]),
          "gpu_required=no production_enabled=no")

if __name__=="__main__":
    main()
