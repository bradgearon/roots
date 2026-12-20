# MEOW — Meowizing Execution

## Purpose and scope

MEMO retains the numerical arguments and consequences of an operation.
MEOW registers an occurrence and uses it to provoke a continuation. A
MEMO hit does not erase the fact that an operation occurred in a new
context. Spring returns an eligible consequence to the active stream.
Lily recognizes historical patterns; Lotus registers temporal and causal
identity; Heart chooses further work; Wind propagates expression.

This branch's first milestone is **human-driven live steering**, not
autonomous latent reasoning. It is a Windows native console using the
existing retained RAX host, for already supported dense and paged MoE
GGUF/RootsMap models. It does not add model-format support or a Vulkan
inference backend. Chat requires a supported embedded template; raw mode
can be used with models without one.

## Test

Build both roots and roots-rax-host from this branch (same existing CMake
configuration and pinned llama source as the merge branch).

    cmake --build .\build\rax-ordered --config Release --target roots roots-rax-host --parallel
    .\build\rax-ordered\Release\roots.exe run --model $model --meow --elastic-kv --context 8192 --attention mesh --tokens 512

Optional existing --persist-dir and other model options are unchanged.
MEOW chooses the host beside the invoked roots.exe, rather than an older
host in rax-live or rct. --host EXE overrides this explicitly. Both
executables must be built from this branch. Use
roots-rax-host.exe --meow-version to check the host without loading a
model; expected output is rax_meow_protocol=1.
--meow implies --interactive and cannot be combined with --prompt or
--benchmark. It requires a real Windows console with VT support.
Use a long response to test live input; press Enter while it streams.
The gray dock remains at the bottom; PgUp/PgDn scroll, Escape clears
the editor, /clear clears idle conversation, /quit exits after the
current response. The dock currently has a simple append/backspace
editor, not a full multiline terminal editor. Output is retained up to
256 KiB of display transcript; detailed diagnostics remain in the log.

Example: ask for a long C++ chatroom design using TCP. While it streams,
send "Change the remaining implementation to QUIC; use a separate
transport interface." The already printed prefix is not erased; the
model is conditioned to change the remaining response. This is not an
agent that actually edits files.

## Transport and causal ownership

The console starts one retained child and one request reader during
generation. The console thread alone writes pipe commands, the worker
alone reads the current response, and the host's model thread alone
mutates KV. The child uses its existing independent ingress reader.

    live_steer ID RESERVE stream_history N HEX_JSON
    steer ID SEQUENCE HEX_UTF8

ID is a 32-hex request identifier, sequence increases per request.
The host validates request scope, payload sizes, ordering and reserve.
The existing external evidence command cannot enter a steering session.
Repeated identical user messages remain distinct occurrences. The
steering payload is ordinary user-instruction framing, not untrusted
evidence or parsed model-specific role/control tokens. Behavior is
model-dependent; this is not a guarantee of instruction adherence.

At the retired token boundary, the model owner drains the inbox,
tokenizes the new instruction without BOS, feeds only the new causal
tokens and uses the resulting logits for the next visible token.
The existing KV owner, RAX and attention route stay active. The first
milestone reserves min(512, context/4) tokens for updates; an over-budget
update is rejected rather than writing beyond context. A correction
arriving too late or not fitting is reported and restored to the dock
for resubmission. No output is silently retracted.

Qualified routed prefill remains enabled for steering requests; the inbox
is drained after prefill at retired decode boundaries.

The host reports rax_meow_applied after the update is decoded, with
sequence, origin, revision and integer scores. The final knowledge
receipt identifies the exact applied occurrences. On subsequent chat
turns the console preserves applied corrections in the user turn and
renders canonical chat history. It may require a new prefill if the
inline causal token prefix differs. No stale prefix is reused and no
model is intentionally reloaded. Raw/formatted modes are single-request
prompts, as in the preexisting CLI.

## Integer sensitivity and future numerical thought

The initial event descriptor carries an eight-byte integer Index:
activation, novelty, uncertainty, relevance, persistence, priority
(U8), frequency (U16). Explicit human events have maximum activation
and relevance; novelty distinguishes new versus repeated content in
the request. Priority is an integer weighted sum; FIFO instruction
order is not changed by it. Uncertainty, persistence and frequency
history are not yet measured (frequency=1 per occurrence). A Q8
saturating scalar recurrence is provided for the next phase. The
scores are metadata, not changes to the model's K/V tensors.

Proposed next steps, not implemented:

1. Register retired logical KV regions and stable owner/generation
   handles, including on MEMO hits. Deduplicate by causal lineage,
   not by numerical equality. Never read unretired physical pointers.
2. Maintain sparse per-region integer sensitivity (U8) in SoA arrays,
   lazy decay, frequency, and priority buckets. Scalar operations for
   small updates; benchmark fused SIMD / integer tensor gather and
   multiply with I32 accumulation for batches. No full-cache hashing,
   scan, allocation, or per-token GPU launch.
3. Lily/IGFBP2 retrieves candidate region IDs; IGF2BP2 fetches validated
   payloads. Heart admits work under bounded recursion, novelty,
   explicit task priority and latency budgets. No autonomous work
   unless opted in and evaluated.
4. Spring schedules additional forwards or compatible speculative
   branches. Evaluate Soft Thinking weighted embeddings separately.
   Each new thought receives a causal identity and consumes context.
   Independently computed KV cannot be spliced into an advanced
   sequence. Publish only valid same-prefix branches or re-encode
   consequences through the main model. Never change immutable K/V
   or original weights arbitrarily.
5. Add independent thought-step/visible-token rates, integer policy
   timing, queue drops, and exact memo coverage. Compare task quality
   and latency against matched disabled and equal-compute baselines.
   Keep ordinary execution unchanged with --meow disabled.

## Qualification checklist

- Build both executables; verify --check-args --meow, roots.exe
  --self-test-native-run (includes live steering pipe fixture), and
  roots-rax-host.exe --self-test-meow (CPU-only occurrence/inbox check).
- Test dense and paged MoE, GGUF and RootsMap, stock and mesh attention.
- Submit two updates during one response, including duplicate text;
  inspect distinct applied receipts and causal position increases.
- Test too-long/late updates, request errors, resize and Unicode input.
- Ensure external evidence cannot become an instruction, and that
  stale request IDs cannot affect another request.
- Compare startup, decode throughput, operation memo hits and next-turn
  prefix reuse against the unchanged merge branch.
- Verify no model reload and no live GPU pointer access by ingress.
- Autonomous numerical thinking and GPU integer kernels remain
  follow-up work. Windows/CUDA qualification has not been run here.
