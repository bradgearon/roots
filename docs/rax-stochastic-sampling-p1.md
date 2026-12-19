# Request-local stochastic sampling and P1 routed discovery

Native CLI defaults to full sampling (temperature .8, top-k 40, top-p .95).
A fresh request seeds an independent distribution; --seed N repeats it
given identical logits and history. --temperature, --top-p and --top-k
configure it; zero temperature is greedy and zero top-k disables filtering.
--anchored retains legacy three-variant behavior for comparison, --greedy
and unseeded benchmarks are unchanged. Exact top-k selection materializes
only k candidates, deterministic ties prefer lower token ID. The pinned
llama sampler performs temperature, nucleus and seeded distribution.
No sampled token or RNG state is part of projection memo identity.

A full operation archive admits approximately one in eight novel decode
misses to compete with unprotected victims. Free slots, exact lookups and
prefill admission remain intact. This reduces cold-scan write pressure but
can reduce future exact replay coverage. No record ABI changes. Existing
fingerprints and full input comparisons still govern hits. Not an absolute
per-request write cap.

P1 first increment: inventory down projections and additional quantizations
using executable plan geometry, including per-expert input vectors. These
remain conventionally backed, not admitted to heterogeneous paging. The
fixed resident projection hook already audits additional ordered formats.
The paged owner still needs per-group input stride, independent pool/memo
geometry and live numerical qualification before omitting these weights.

Build roots and roots-rax-host. Run --verify-sampling, rax-sampling-inventory
and rax-operation-memo regression tests. Compare fixed-seed warm/cold token
sequences, different seeds, temperature zero and actual archive writes.
GPU timing and live model qualification remain necessary.
