"""Synthetic parser qualification tests; no physical DMA claims."""
import importlib.util
from pathlib import Path

spec=importlib.util.spec_from_file_location("sweep",Path(__file__).with_name("vulkan-memory-route-sweep.py"))
s=importlib.util.module_from_spec(spec)
spec.loader.exec_module(s)
n=4*s.MIB

def fixture(route):
    route=route.replace("-","_")
    staged=n if route=="queued_staged" else 0
    capacity=16*s.MIB if route=="mapped_cpu" else 64*s.MIB if staged else 0
    return (f"route_result={route} requested_bytes={n} completed_bytes={n} transfer_ms=4.0 cpu_ms=2.0 "
            f"copy_ms=1.0 requests=1 peak_pending=1 peak_pending_bytes={n} "
            f"staging_capacity_bytes={capacity} staged_io_bytes={staged} win32_error=0 native_p2p_qualified=false\n"
            f"route_verification={route} verified_bytes={n} verification_ms=9.0 "
            "gpu_copy_verified=true native_p2p_qualified=false\n")

for route in s.ROUTES:
    log=fixture(route)
    valid=s.parse(log,0,route,n)
    assert valid["valid"] and not valid["native_p2p_qualified"]
    assert not s.parse(log,1,route,n)["valid"]
    assert not s.parse(log.splitlines()[0],0,route,n)["valid"]
    assert not s.parse(log.replace("gpu_copy_verified=true","gpu_copy_verified=false"),0,route,n)["valid"]
    assert not s.parse(log.replace(f"verified_bytes={n}",f"verified_bytes={n-1}"),0,route,n)["valid"]
    assert not s.parse(log.replace("native_p2p_qualified=false","native_p2p_qualified=true"),0,route,n)["valid"]
    assert not s.parse(log.replace("win32_error=0","win32_error=87"),0,route,n)["valid"]
    assert not s.parse(log.replace(f"completed_bytes={n}",f"completed_bytes={n-1}"),0,route,n)["valid"]
assert not s.parse(fixture("queued-staged").replace(f"staged_io_bytes={n}","staged_io_bytes=0"),0,"queued-staged",n)["valid"]
assert not s.parse(fixture("direct-experimental").replace("staged_io_bytes=0",f"staged_io_bytes={n}"),0,"direct-experimental",n)["valid"]
print("Route report qualification checks passed")

failed=s.parse("route_phase=allocate_memory\nroute_allocation_limits requested_bytes=4294967296 max_memory_allocation_bytes=4294967295 max_storage_buffer_range=4294967295\nExperiment failed/unsupported: requested Vulkan allocation exceeds maxMemoryAllocationSize; use smaller slabs\n",1,"queued-staged",4*1024*s.MIB)
assert not failed["valid"] and failed["last_phase"]=="allocate_memory"
assert failed["allocation_max_memory_allocation_bytes"]==4294967295 and "exceeds" in failed["failure"]
assert failed["log_tail"]
