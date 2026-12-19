# Mesh service layer, phase one

The portable mesh-services.h owns grouping, bounded segment scheduling,
scratch limits and tile selection. CUDA and Vulkan adapters retain native
descriptor, queue and memory ownership; CUDA and Vulkan share this planning
contract, not yet identical numerical kernels or an archive interchange ABI.

CUDA SM90+ TMA now uses an independent supply warp. Two slots are credited
only by the live query consumer warps. The producer issues the next tile
as soon as its own slot has retired, without participating in scoring or
integration. Idle warps do not enter the tile loop. A CTA retirement fence
still protects barrier lifetimes. At least 128 threads remain for the
optional fingerprint/trace path; four consumers use 160 threads.
For eligible non-MMA 64/128-width F16 shapes, 32-row tiles fit the bounded
32 KiB K/V buffer budget; existing 8/16-row MMA and quantized shapes remain.
This is a source-level occupancy heuristic, not measured admission.
TMA numerical identity is versioned because tile boundaries may change
floating reduction order. No forced custom path on unsupported devices.

The old GPU SHA256 implementation is replaced by a 32-byte numeric vector:
eight uint32 stripes, two updates per input word, short final avalanche.
CPU native index verification shares the implementation. Fingerprints are
probabilistic, not collision-proof exact equality or cryptographic
authentication. Existing projection memo full-key comparisons are unchanged.
The segment archive has a new namespace; SHA-keyed files remain intact.
File/model identity and disk integrity are not part of this hot-path change.
The optional segment memo remains subject to existing memory admission.

Next: shared GPU mask/tile directory, dependency-scoped KV publication,
matrix value integration, parallel recursive merge, native Vulkan supply.
No builds, tests, or benchmarks were run.
