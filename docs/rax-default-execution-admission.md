# Default execution admission and hot-path corrections

Normal runs automatically enable backend top-k for eligible sampled
requests. The graph sampler is context-owned and only changes when the
candidate limit or request mode changes. The existing decode retirement
fence covers the internal sampled getters. CUDA single-row sampling
top-k (32K–1M vocabulary, k<=64) uses tiled exact selection with stable
ID ties, reducing candidates recursively without sorting the full
vocabulary repeatedly. Other shapes and devices retain their backend
implementation. CPU probability sampling remains request-local.
ROOTS_RAX_BACKEND_TOP_K=0 or ROOTS_RAX_FAST_TOP_K=0 is a diagnostic escape.

Normal elastic workers automatically consider heterogeneous expert
catalogs. The max-slot planner receives a rounded physical ceiling
instead of an unaligned raw payload extent. Automatic mixed admission
requires compatible expert/route counts and <=50% padded overhead;
explicit group controls and legacy diagnostic archives retain their
uniform path. The heuristic is not a measured performance qualification.
ROOTS_RAX_HETEROGENEOUS_PAGING=0 preserves the original catalog.

QKV producer fusion defaults on when the existing exact projection
admission, contiguous producer layout, alias and stream checks pass.
Cheap name rejection occurs before plan creation. The feature still
does not fuse norm/RoPE/KV/attention into a single kernel.
ROOTS_RAX_FUSED_QKV=0 disables it.

Existing local pinned owners automatically migrate to a 1 GiB operation
payload ceiling, or the explicit operation memo budget, subject to RAM.
The first migration may add startup latency. The previous file is
retained; migration failure keeps its owner if it fits the RAM budget.
A completed smaller sibling may be reused after interruption. Explicit
archive/verification modes are excluded. ROOTS_RAX_COMPACT_ARCHIVE_MIB=0
disables migration. No tests or benchmarks run.
