"""Synthetic native report parser checks; no GPU or model needed."""
import importlib.util
from pathlib import Path
import tempfile

spec=importlib.util.spec_from_file_location("residency",Path(__file__).with_name("vulkan-residency-check.py"))
r=importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)

def fixture(fast_reloads,metadata=False):
    text=[]
    for i,model in enumerate(("A","B","A","A"),1):
        verify=int(not fast_reloads)
        n=4096
        hit=int(metadata and i>2)
        text.extend((
            f"WDS Vulkan metadata cache: enabled={int(metadata)} metadata_hit={hit} vocab_hit={hit} published={int(metadata)} prefix_bytes={8192 if metadata else 0} prefix_ms=0.020 invalidations=0",
            f"WDS Vulkan model phase: phase=gguf ms={0.050 if hit else 0.250}",
            f"WDS Vulkan model phase: phase=vocab ms={0.002 if hit else 0.500}",
            f"WDS Vulkan NVMe admission: examined=1 fast_bytes={0 if verify else n} verify={verify}",
            f"WDS Vulkan storage v2: tensors=1 unbuffered_bytes={n} buffered_bytes=0 edge_bytes=0 verified_bytes={n if verify else 0} candidate_bytes={n} fallback_bytes=0 shared_memory_bytes=0 skipped=0 unbuffered_failures=0 buffered_failures=0 read_ms=1.250 native_p2p_qualified=false",
            "WDS Vulkan NVMe setup: sector_plan_ms=0.100 sector_alloc_ms=0.024 sector_bind_ms=0.010",
            "WDS Vulkan NVMe queue: configured_depth=32 chunk_bytes=16777216 requests=1 peak_pending=1 effective_depth=4 effective_chunk_bytes=16777216 inflight_limit_bytes=67108864",
            f"WDS Vulkan NVMe timing: gpu_verify_ms={2.0 if verify else 0.0}",
            f"WDS pool phase: pass={i} verify={verify} context_ms=0.500 inference_ms=1.000 release_ms=0.100",
            f"WDS pool check: pass={i} model={model} load_ms=3.000 decoded_ms=4.500 hits={i-1} misses=1 reused_bytes={(i-1)*n} fresh_bytes={n} retained_bytes={n} evicted_bytes=0 returned_buffers={i} tokens=123,456,",
        ))
    return "\n".join(text)+"\n"

with tempfile.TemporaryDirectory() as tmp:
    log=Path(tmp)/"pool.log"
    for fast in (False,True):
        log.write_text(fixture(fast),encoding="utf-8")
        run={"exit_code":0,"passes":r.parse(log)}
        assert r.check_passes(run,fast)
        assert run["passes"][-1]["queue"]["effective_depth"]==4
        assert run["passes"][-1]["storage_ms"]==1.25
        assert run["passes"][-1]["allocation_ms"]==0.024
        assert run["passes"][-1]["verified_unbuffered"] is not fast
        assert run["passes"][-1]["fast_unbuffered"] is fast
        assert all(x["verify_requested"]==int(not fast) for x in run["passes"])
        assert all(x["verified_bytes"]== (0 if fast else 4096) for x in run["passes"])
        if fast:
            run["passes"][0]["verify_requested"]=1
            assert not r.check_passes(run,True)
            run["passes"][0]["verify_requested"]=0
        assert not r.check_passes(run,not fast)
    log.write_text(fixture(True).replace("tokens=123,456,","tokens=123,457,",1),encoding="utf-8")
    assert not r.check_passes({"exit_code":0,"passes":r.parse(log)},True)
    log.write_text(fixture(True).replace("fallback_bytes=0","fallback_bytes=1",1),encoding="utf-8")
    assert not r.check_passes({"exit_code":0,"passes":r.parse(log)},True)
    log.write_text(fixture(True).replace("inflight_limit_bytes=67108864","inflight_limit_bytes=67108865",1),encoding="utf-8")
    assert not r.check_passes({"exit_code":0,"passes":r.parse(log)},True)
    # Larger queues require an explicit matching run budget; never
    # accept an oversized or silently downgraded configuration.
    log.write_text(fixture(True).replace("effective_depth=4","effective_depth=8")
                   .replace("inflight_limit_bytes=67108864","inflight_limit_bytes=134217728 inflight_budget_bytes=134217728 peak_pending_bytes=67108864"),encoding="utf-8")
    expanded={"exit_code":0,"passes":r.parse(log),"inflight_budget_bytes":128*2**20}
    assert r.check_passes(expanded,True)
    assert not r.check_passes({**expanded,"inflight_budget_bytes":64*2**20},True)
    expanded["passes"][0]["queue"]["peak_pending_bytes"]=134217729
    assert not r.check_passes(expanded,True)
    log.write_text(fixture(True,False),encoding="utf-8")
    baseline={"exit_code":0,"passes":r.parse(log)}
    log.write_text(fixture(True,True),encoding="utf-8")
    cached={"exit_code":0,"passes":r.parse(log)}
    assert r.metadata_hits(cached) and not r.metadata_hits(baseline)
    comparison=r.metadata_compare(baseline,cached,True)
    assert comparison["qualified"]
    assert comparison["warm_medians"]["cached_vocab_ms"]==0.002
    assert comparison["warm_medians"]["uncached_vocab_ms"]==0.5
    cached["passes"][-1]["metadata_cache"]["vocab_hit"]=0
    assert not r.metadata_compare(baseline,cached,True)["qualified"]
print("Verified, fast reload and metadata-cache report checks passed.")
