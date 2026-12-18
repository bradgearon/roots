# Roots desktop and Programming Lotus

- Build the native Roots runtime using the existing RAX build. The desktop finds
  build/rax-live/Release/roots.exe, a packaged bin/roots.exe, or ROOTS_RUNTIME_EXE.
- launch.cmd starts the tray. Double-click opens Programming Lotus. Close a window
  without stopping the host. Exit Roots requests orderly shutdown through the
  owned host's stdin. launch.cmd --foreground retains console diagnostics.
- The default desktop translation owner is roots serve, using the existing
  PLaMo GGUF at the configured AI root. It does not install or start a
  separate llama-server. Translation is currently one serialized RAX owner.
- Programming Lotus defaults to R:\models\llm\Laguna-XS-2.1-Q4_K_M.gguf.
  ROOTS_LAGUNA_MODEL or a previously saved Roots mapping overrides it. No model picker is required. Enter a task
  and optionally a project directory. A blank path proposes
  Documents/Roots/Projects/<task-slug>, with a collision suffix.
- The first use of a project requires a local workspace grant. The existing
  journal, staged workspace, file revision checks and explicit review/apply
  transaction remain authoritative. The programming runtime uses one Roots
  model throughout understanding, architecture and implementation; no
  FunctionGemma model switch. Existing run controls remain available.
- Roots serve on this branch uses a loopback HTTP adapter over a native RAX
  process; it is not an in-process .NET binding. The programming port is
  private/authenticated (18084); translation retains its existing loopback
  contract (8081). The model processes are owned by the host.
- Existing cognitive/poetic numerical-state operations still rely on the
  legacy native slot/token/append API. They have not been redirected to Roots
  because the current Roots HTTP adapter does not implement that contract.
  The new programming path uses RAX memoization rather than legacy KV export.
- The OpenAI-compatible translation completion accepts output stop strings
  by trimming the returned text. This is not an early native generation stop.
- Windows acceptance: start the tray, verify no llama-server process is
  created by the base host or the programming run, translate a Japanese
  sentence, start a new local programming task with Laguna, verify a staged
  file is created/reviewable, close/reopen the window, then exit the tray and
  confirm all owned workers stop. Check logs and diagnostics if native
  model admission or natural-stop generation fails.

The desktop opens its authenticated local administration API before waiting for the translation model; Programming Lotus automatically reconnects and selects the model on the host. The tray distinguishes process existence from a successful local catalog request.

### Resident programming loop

One Laguna/RAX process per assignment serves understanding, planning, implementation and model-requested replanning. The model returns one validated JSON action at a time, with a phase-specific contract. The host writes each accepted create/replace immediately to the private run workspace; the original project is changed only through Review / apply. The window shows timestamped generation, file-write and replanning events. A zero-change implementation cannot report success. A replan action runs a read-only synthesis in the same process and retains the revised plan in the journal for later prompts and resume. The semantic context (assignment, understanding, current plan, cursor memory, last tool observation and staged-file inventory) is authoritative; raw KV export/import is not implemented by this path. Streaming responses are collected until native EOS and validated before writes. No partial streamed JSON is executed.

### Direct native programming transport

Programming Lotus no longer invokes `roots.exe serve`, Python, llama-server, or a model HTTP endpoint. It starts the sibling `roots-rax-host.exe` directly, with the native CLI's default placement, threads, elastic KV, operation memo and context. Override the native executable with ROOTS_RAX_HOST_EXE if needed. The host consumes rax_api_ready and streams stream_history commands over UTF-8 stdin/stdout, reading rax_api_delta and validating rax_api_result before executing an action. Native counters, including actual prefix reuse, are recorded in the runtime log. The activity view tails a separate owner-local generation transcript incrementally. Base translation still uses its existing Roots serve integration; the change here is the Programming Lotus inference path. The desktop admin API remains only for UI control and status.

Programming preflight resolves the native host and GGUF directly. The legacy CPU/GPU mapping accepts only 0 or 99, whereas the native worker uses 30 layers as its CLI default. These are deliberately separate; the old experimental provider validation must never run for Programming Lotus.

### Plain-text actions and live history

Programming prompts now use one @@CREATE / @@REPLACE / @@READ / @@LIST / @@SEARCH / @@PLAN / @@REPLAN / @@FINISH / @@VALIDATE action with a final @@END line. Raw source is streamed unchanged; JSON escaping is not required. Writes remain atomic after the complete native result and frame validation. Read requests are revision-keyed, repeated unchanged queries are skipped, and repeated errors trigger reassessment. The pipe maintains real user/assistant history with original output text and compact current-state prompts, so the native exact-prefix algorithm can reuse previously decoded KV until context compaction or native invalidation. Mesh attention is explicitly requested and validated; actual mesh node counts and KV reuse are reported per completion. The host snapshot prompt memo is disabled because it is incompatible with elastic KV ownership.

The default programming pipe opts into native adaptive operation-memo sizing. At model startup the native owner reserves packed expert backing and OS headroom, then grows the memo toward the context-derived target within one quarter of remaining measured RAM/commit. It is not an unbounded allocation or live table resize. Explicit ROOTS_RAX_OPERATION_MEMO_MIB (including zero) overrides it; ROOTS_RAX_OPERATION_MEMO_ADAPTIVE=0 disables the opt-in. Ordinary CLI and explicit package owners retain their existing defaults. A native host rebuild is required for adaptive sizing.

### Interactive parity and compact turns

Programming uses the same direct RAX worker arguments and inherited numerical policy as `roots run --interactive --elastic-kv --context 8192`. Attention is no longer forced to mesh in the GUI: the CLI default is stock, or set ROOTS_RAX_ATTENTION=mesh for both clients. This avoids creating a separate numerical archive solely because the GUI changed attention policy. Adaptive memo is opt-in via ROOTS_RAX_OPERATION_MEMO_ADAPTIVE=1 with no fixed budget; otherwise the interactive CLI 256 MiB default applies. The native CLI honors the same adaptive opt-in. Read-only summaries/plans may be ordinary prose at verified natural EOS; writes still require strict framing. Each phase starts with a full snapshot, then sends only new observations and a short instruction. Context compaction restores a complete current-state prompt without unloading the model. Logs report actual new prefill tokens/time, expert hits and memo counters. No throughput guarantee is made without matched GPU measurements.

### Publish and continue a local project

The desktop composer defaults to Publish to project when complete. This is explicit per-turn local-owner consent, not a new model tool or a remote permission. The completed staged manifest goes through the same conflict-checked, revision-correlated apply transaction and receipt as manual publication; validation gates and rollback rules remain in force. Existing completed runs can be published with Publish staged files. Add to conversation links a new transaction to the selected completed turn and same immutable project grant. Previous changes must be committed before a fresh project snapshot is taken. A stable session ID, bounded recent request/outcome history, and bounded current source excerpts carry forward context; additional source is available through authorized reads. The Conversation tab displays recent turns, and Open project directory opens the actual destination. Each turn still starts its own native worker; persistent RAX memo is reused where compatible, but live KV across completed turns is not yet retained. No source or publish privileges are added to remote job controls.
