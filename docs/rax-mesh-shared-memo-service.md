# Shared mesh memo admission

Segment records contain an online-softmax state (maximum, denominator,
weighted value vector), not generated text. The result depends on actual
query, K/V and mask bytes plus numerical route. Historical row hashes
are a separate cache and use generation stamps; unchanged rows are not
read and hashed again while cached. Fingerprints are probabilistic.

Both paged and dense runtime initialize the same bounded service,
independently of dense projection memo qualification. Default segment
table is at most 8 MiB, row cache at most 16 MiB, subject to measured
headroom before pool sizing. Row cache stores a disjoint bounded prefix
per layer/group (up to 1024 cells, 512 KiB per layer) rather than the
whole virtual context. The archive namespace uses path/source metadata
and arithmetic identity, not an extra full model read; actual numeric
keys still include content. Existing archives are not deleted.

Automatic result lookups are admitted for prompts >=384 tokens, with
explicit budget overriding the prompt length. A stable device flag
disables hashing in generated decode, without graph pointer changes.
Row generations remain tracked when the directory exists; uploads can
be deferred until the next active prefill. Explicit diagnostic index
retains its original publication behavior. No per-token readback of
segment stats. Matrix-value admission is narrowed to >=4096 padded rows
to avoid imposing its extra barriers on common short decode.
No builds or benchmarks run. Full async generation publication, cache
hit-rate/throughput qualification and broader matrix integration remain.

Follow-up: compile separate score-only and score/value kernels, so the
short-context path does not reserve dormant value scratch. Allocate
bounded row storage before first graph capture and reserve its budget in
paged pool sizing; defer generation publication until the actual lookup.
Default memo window is the final prompt position rather than all prefill
positions, to avoid thrashing a small result table. The archive table is
not passed to a different CUDA device. No-op shutdown checkpoint skipped.
