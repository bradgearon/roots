# Mesh services phase two

Laguna logs (42.7–45.3 tokens/s) reported zero mesh submissions, all
fallbacks short_or_batch_stock. Lower automatic single-row cutoff from
2048 to 512 padded cells; keep stock for shorter, multi-row, and unsupported
TMA geometry. This is a provisional policy, not a measured speedup.

For longer grouped TMA requests a captured GPU visibility pass publishes
one exact span per segment. All query groups consume it; arbitrary mask
biases and holes remain checked in the tile scoring loop. No host mask read.
The extra dispatch is restricted to >=1024 rows and >=4 groups.

TMA segment integration for 4–64 segments now computes common maximum
and exponential weights once and distributes numerator work across four
warps. This changes FP32 reduction order; version the mesh numerical route.
Small segment counts retain serial merge. Legacy scalar mesh unchanged.

Batch newly committed KV range zeroing and residency metadata upload on
one stream; retire once per buffer instead of once per range. Still retain
the required fence before exposing mapped storage to arbitrary graph
streams. This is not yet fully event-driven KV generation publication.

No tests, builds or benchmarks performed. Matrix value integration,
cross-backend execution parity and per-tile bitmap/ready-directory remain.
