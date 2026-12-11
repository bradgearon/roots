"""Synthetic native report parser checks; no GPU or model needed."""
import importlib.util
from pathlib import Path
import tempfile

spec=importlib.util.spec_from_file_location("residency",Path(__file__).with_name("vulkan-residency-check.py"))
r=importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)

def fixture(fast_reloads):
    text=[]
    for i,model in enumerate(("A","B","A","A"),1):
        verify=int(not fast_reloads or i<=2)
        n=4096
        text.extend((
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
        assert not r.check_passes(run,not fast)
    log.write_text(fixture(True).replace("tokens=123,456,","tokens=123,457,",1),encoding="utf-8")
    assert not r.check_passes({"exit_code":0,"passes":r.parse(log)},True)
    log.write_text(fixture(True).replace("fallback_bytes=0","fallback_bytes=1",1),encoding="utf-8")
    assert not r.check_passes({"exit_code":0,"passes":r.parse(log)},True)
    log.write_text(fixture(True).replace("inflight_limit_bytes=67108864","inflight_limit_bytes=67108865",1),encoding="utf-8")
    assert not r.check_passes({"exit_code":0,"passes":r.parse(log)},True)
print("Verified and fast reload report checks passed.")
