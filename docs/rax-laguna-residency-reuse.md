# Laguna regression: preserve hot catalog and exact reuse

A 117-projection mixed Laguna catalog (98 * 589824-byte experts,
19 * 860160-byte experts, 256 experts per tensor) inflated all physical
slots by 36% in aggregate. The observed GPU pool was 10.4 GiB but only
7.68 GiB was populated by packed weights. Automatic mixed paging now
requires <=12.5% padding; the larger uniform gate/up group is retained
for this geometry, with the existing owner and routing-profile keys.
Explicit mixed mode still exists. This is capacity-based admission,
not a timing qualification or a variable-sized pool implementation.

Do not automatically compact an existing pinned owner simply because
its capacity exceeds the default new-owner budget. Migration remains
automatic under measured host memory pressure, or with an explicit
budget/compaction request. The original archive is never deleted.
The 1 GiB bounded startup restore remains independently configurable.

Laguna logs had all 6669 prompt projection hits but zero continuation
hits: fresh random tokens change the exact input activation and route
key. Do not skip lookups or freeze sampling. In low-hit decode, after
eight consecutive miss-only tokens, use lookup-only admission on 15
of every 16 tokens; any hit resets the policy. All exact comparisons,
hit rewards, and hit outputs remain intact. Prefill can replace cold,
unobserved, non-repeat records rather than losing useful entries to
random admission priority. No record ABI or hash identity changes.
The hash reduction uses associative XOR warp shuffles, preserving
existing bucket locations. Lookup-only skips the store kernel entirely.
Verbose output now exposes actual mesh/TMA submissions and sampler
backend, not just requested attention mode. Automatic mesh still
keeps stock for padded extents <2048 or unsupported shapes.
No tests, builds, or timings were run. Full KV snapshot reuse with
elastic paged KV and variable-sized pool allocation remain separate.
