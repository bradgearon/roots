# Laguna startup and reusable sampled prefixes

The supplied logs show 1.9–2.0s waiting on expert backing after context
creation and no early preload. The preflight counted two complete expert
slab sets even though WorkerBacking owns one. Permit early preload when
one slab set plus 8 GiB measured physical/commit headroom fits. Core load
and source IO contention may still limit improvement.

Normal decode enables shared canonical gate/up activation preparation
after eight zero-hit tokens, with identical graph tensor/data/transform
layout, same block and ordered stream. Memo hits still copy exact results.
When preparation is advertised, it is materialized independently of the
memo-hit flag; the sibling can therefore reuse it even after a hit.
Fused native kernels can decline to materialize; partial and compact
paths retain the existing isolation. No change to memo record layout.

Retain up to 8 MiB of the first eight novel continuation tokens in
previously empty slots, only if the archive restore was complete and
unrejected. Continue preferring prompt or demonstrated reuse records;
do not rewrite cold disk slots merely to learn novel continuations.
The asynchronous writer and existing exact key validation remain.
No builds or benchmarks run.
