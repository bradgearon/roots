# Adaptive startup and reuse across requests

The measured 173,472-record archive is the same size for both the 5.8 s
and 17.4 s runs. Core model load and eager expert source reads dominate
the slower run. Direct indexed restore now reads occupied contiguous
ranges into the final pinned RAM slots (no intermediate payload copy),
and reports actual read bytes, read calls, I/O and checksum times.
For ample-RAM RootsMaps, expert backing begins before core model load,
using a geometry snapshot and scoped async lifetime. Memo attachment
runs after actual sizing. A failed expanded placement discards its
early backing. Low-memory, compact, and explicit serial routes retain
the existing path. Headroom is conservative if the early job has not
finished at sizing.

The operation archive remains fully restored at startup; selecting a
smaller disk working set safely requires a cold-record directory and
retired-boundary publication (GPU pointers cannot fault into disk).
Do not silently drop cold entries or overwrite unhydrated records.
The new .heat sidecar records reuse/age and fingerprints per slot,
allowing later hot-first scheduling without changing the record format.
It is advisory only. Actual exact hits survive restart protection;
inactive records age normally. No new build fingerprint gate.

The existing --partial-memo-mib option now activates the integer
packed-delta tier in ordinary routed execution without synthetic
qualification. Only projections with prior actual misses dispatch it
when whole-record memo is enabled. Current packed codes, expert identity,
scales and original reduction order remain essential; similar prompt
text alone never authorizes numerical reuse. The partial tier remains
explicit opt-in because its speed and exact arithmetic on the deployed
CUDA build have not been measured. It is session-local and bounded
to the selected device budget. No persistent format change.

No verification runs are added. Normal checksum and exact key handling
are unchanged. Cold drive bandwidth and device allocation may still
limit startup; no measured throughput claim is made.

## Follow-up: reduce restore serialization and preserve canonical turns

Restore now reads the index once and uses independent per-worker file positions for occupied payload blocks, with shared-cursor fallback. Existing record integrity checks and on-disk format are unchanged. No archive is discarded. Cold records are still fully restored; this is a concurrent I/O improvement, not lazy hydration. Normal runtime no longer admits the hierarchical partial tier solely from its budget: actual observed packed-pair reuse was negligible. Exact memo and ordinary routed misses remain active with no additional options. Repeated hits keep protection for three unused turns, and an aged slot is not automatically eligible for every miss. Interactive history is always tokenized as a complete canonical rendered conversation; reuse only an actually matching decoded token prefix. Verbose diagnostics after Ready are written to the existing log rather than interleaved with generated text; pasted console lines are buffered separately. No runtime replay or verification is introduced.
