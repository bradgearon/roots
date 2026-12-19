# RAX P0: automatic projection search and geometry discovery

The fixed resident CUDA host tries the existing eight admission profiles by
default, stopping at the first profile that passes current numerical and
sustained throughput gates. ROOTS_RAX_FIXED_SEARCH_PROFILES=0 limits ordinary
dense models to the original all-profile trial; worker/routed searches retain
their previous behavior. A previously saved successful native profile is tried
first. It is only a hint: the host still runs the current stock audit, token
parity and throughput checks. The versioned identity includes model path,
size/mtime, numerical build, GPU, placement and relevant runtime settings.
ROOTS_RAX_REQUALIFY=1 ignores stored hints and rejections. No operation memo
format or executable admission safety checks are changed.

The routed catalog logs each compatible geometry, all candidate bytes and
remaining conventionally backed bytes. ROOTS_RAX_ROUTED_GEOMETRY_GROUP=N
selects the zero-based group from those diagnostics for a separate qualification
run; unset it for largest-group selection. Only one uniform group may be omitted
by the existing executor. This is groundwork, not simultaneous multi-pool
execution: worker strides, GPU slot ownership, memo extents, hook routing,
pool resizing and shared-budget accounting must be generalized together before
omitting any additional geometry.

CPU regression:
    cmake -S native/rax-reference -B build/rax-reference
    cmake --build build/rax-reference --config Release --target rax-positive-profile-check
    ctest --test-dir build/rax-reference -C Release -R "^rax-positive-profile$" -V

On target CUDA hardware, compare fresh and warm process launches with varied
prompts and identical placement, and run each routed geometry independently.
Check rax_dense_profile_hint=hit/saved, rax_dense_admitted, sustained token parity,
and rax_routed_geometry_candidate. Do not infer performance improvement merely
from a stored hint or larger candidate inventory.
