# Mesh phase three: tile publication and IO admission

Laguna reports 47.1 t/s, 240 TMA/MMA host submissions, 33,033 shared
preparations and 340 persisted records. Early preload increased core
load from ~7s to ~11s in the supplied comparison. Default striped map
startup therefore overlaps expert and context setup, not simultaneous
core/shard reads. Explicit ROOTS_RAX_EARLY_EXPERT_PRELOAD=1 still enables
early core overlap. This is a conservative source-sharing policy.

The TMA supplier now ballots the exact mask once per tile and publishes
its 32-bit visible-row vector with the existing ready barrier. Consumers
reuse that vector, still reading exact nonbinary biases where visible.
Physical residency remains a separate proof. Ordinary no-memo launches
use only their live consumer/supplier warps; fingerprint work retains
the original minimum of 128 threads. Existing numerical order unchanged.

The Vulkan merge shader now uses subgroup reduction for the common
normalization, with a bounded four-way numerator candidate on 32-wide
subgroups for <=64-dimensional outputs. It retains the per-lane route
for larger widths. This changes floating-point reduction order on Vulkan.
No builds, tests or throughput qualification run.
