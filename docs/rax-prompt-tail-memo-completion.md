# Complete prompt-tail reuse

The 57-token Laguna diagnostic had zero segment lookups due to two
independent thresholds. Default prompt admission is now 16 tokens.
Bind the memo table only for the final prompt position and force direct
CUDA execution for that step; ordinary short dispatch and captured
decode graphs have no memo table or fingerprint scratch. This also
permits supported short TMA geometry for the memo tail only. The extra
direct step and changed final-token arithmetic require measurement.

For elastic paged automatic immutable operation owners, use a separate
64 MiB full-sequence snapshot archive, bound to model owner, source
generation, current numerical build, context, device and math settings.
Leave the last prompt token live and RNG request-local. Existing
projection archives retain their geometry. Restore maps physical KV
before scatter; the pinned llama reader also commits destination cells.
Do not use unverified explicit package identities for sequence snapshots.
Existing host snapshot routes remain unchanged. No full model reread.

Extend bounded novel generated prefix persistence to the first 32
positions, still only empty slots of a complete archive and at most 8
MiB per request. Repeated initial hits no longer use up the whole
learning window. No tests, builds or benchmarks performed.
