# Native executable qualification during exact operation replay

The observed Laguna RootsMap comparison used the same prompt (48 input tokens,
319 generated tokens). A previous run at 117.59 tokens/s used 25,597/28,626
operation memo hits. Newer replays used 28,626/28,626 hits but ran at 68.67
and 59.52 tokens/s. The numerical build IDs differ, so these are not an
isolated performance experiment.

The native executable qualification routines previously allocated temporary
buffers, launched shadow kernels, copied diagnostic results to the CPU and
synchronized the compute stream before checking whether the reference was
a memo hit. A memo-only result cannot qualify a native executable, so the
next operation could repeat the same synchronous check without progress.

Defer repeated memo-only/invalid qualification samples using a bounded
per-shape exponential retry interval (32 to 2048 eligible calls). Real
independent reference calls always remain eligible. A successful reference
sample resets the interval; existing bitwise qualification, rejection,
fusion timing and exact operation-memo lookup/admission rules are unchanged.
No approximate hits, new record format, extra RAM, or persistent record
deletion is introduced.

Build the native host and run the CPU retry regression, then measure a cold
request and two identical new-session replays. Compare exact output tokens,
memo hit counts, dispatch_submit_ms and decode tokens/s. A 100% hit count
alone is not a performance pass. The target is at least 100 tokens/s on
the previously measured machine, not an asserted benchmark result.

The numerical build hash conservatively includes the rebuilt numerical
libraries; this change can select a new archive identity or reject an
incompatible pinned owner. Preserve existing archives. Do not bypass archive
identity validation merely to get a benchmark hit.
