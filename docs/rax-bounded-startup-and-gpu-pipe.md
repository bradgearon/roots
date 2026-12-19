# Bounded startup reuse and GPU execution

Normal routed startup does not run the stock oracle unless
ROOTS_RAX_VERIFY_STARTUP=1. A read-only restore budget limits checksum-
verified payload to 1024 MiB by default for normal local routed owners.
ROOTS_RAX_OPERATION_RESTORE_MIB=0 restores all records. Explicit archive
overrides and verification retain full restore. Rank contiguous 1 MiB
blocks by reuse and recent heat. Heat does not authorize an exact hit.
Unrestored slots are invalid in RAM and remain on disk until a useful
replacement is saved. Existing owner path and geometry do not change:
old owners still allocate their original pinned RAM extent and file size.
New automatically sized owners have a 1 GiB upper allowance.

Persist prompt results and decode results only after an actual exact
reuse. One-off decode results can occupy probationary RAM without being
automatically written. Pool rebinding reconstructs live metadata;
probation is not a separate persisted schema. This is a retention
tradeoff, not a guarantee of replay coverage.

Overlap immutable raw GGUF expert preload with core load when measured
headroom allows. Queue the mapped audit copy before llama's retirement
fence and only wait again if the ordered stream is not ready.
The ordinary TMA route does not reserve SHA trees when segment memo and
trace are disabled. Optional diagnostic paths retain their math. P1
discovery and the fixed resident connector share the same quantization
route capability contract. Unsupported model/device geometry stays
fully backed, and Vulkan retains its separate backend.

Remaining: compact migration of existing pinned owners, per-device
performance qualification, heterogeneous paging, upstream projection
fusion. No tests or hardware measurements were run for this change.
