# Roots Fabric / Roots Current

Independent of RAX; RAX and MEOW will be clients of the fabric, not prerequisites.

## First executable proof

Current consumes line records from stdin (live source adapter or replay) or a deterministic synthetic firehose. A bounded ingress queue decouples input from a scoring worker. The optional CUDA backend uses a pinned staging area, asynchronous H2D/D2H transfers, a non-default stream, one warp per record, and a shuffle reduction. Matching records are published to the terminal; matches with two or more keyword occurrences are also delivered to an independent CPU continuation worker.

This is a transport/execution prototype, not a semantic classifier, full rendering system or live LLM integration. Phase 2 has three reusable pinned/device slots, each with an independent stream and completion event. The scorer submits multiple batches before collecting the oldest; actual hardware overlap is not assumed. CPU continuation computes a text digest, then a separate return worker batches compact correlated continuations and launches a GPU resume kernel, validating the returned sequence and value. This is not MEOW reasoning yet. CPU-only is a reference backend. The transfer includes a staging copy; it is not zero-copy, NIC RDMA, CUDA/Vulkan interop or a persistent GPU kernel. Record text is ASCII-case-folded and truncated to 512 bytes.

## Windows / Linux

From the repository root, with CMake and a C++17 compiler:

```sh
cmake -S fabric -B build/fabric-cpu
cmake --build build/fabric-cpu --config Release
```

On Windows, the Visual Studio generator usually puts the executable in build/fabric-cpu/Release/roots-current.exe. On Linux, use build/fabric-cpu/roots-current and configure with -DCMAKE_BUILD_TYPE=Release for a single-config generator.

For CUDA, with a compatible CUDA toolkit and host compiler:

```sh
cmake -S fabric -B build/fabric-gpu -DFABRIC_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build/fabric-gpu --config Release
```

120 targets Blackwell compute capability 12.0 (RTX 5080); select a supported architecture for other hardware.

## Repeatable test

```powershell
.\build\fabric-cpu\Release\roots-current.exe --synthetic 10000 --quiet
.\build\fabric-gpu\Release\roots-current.exe --gpu --synthetic 10000 --quiet
```

Expected: received=scored=10000, matched=4000, escalated=cpu_continuations=resumed=1000, mismatches=gpu_failures=0. CPU path must have gpu_batches=gpu_resumed=0; GPU path must have gpu_batches>0 and gpu_resumed=1000. Any CUDA failure or correlation mismatch returns a nonzero exit code. Batch counts and throughput vary. Repeat with 1000000 records. Compare CPU and CUDA under equal conditions; this simple keyword workload may be faster on CPU, particularly with small batches. No throughput targets are claimed as measured.

```powershell
python -u fabric/wikimedia.py --contact "YOUR-CONTACT" --limit 1000 | .\build\fabric-gpu\Release\roots-current.exe --gpu --show-all
```

The adapter uses Wikimedia EventStreams recentchange SSE. Replace YOUR-CONTACT with a valid contact identifier. Only event metadata is consumed, not full article text. Feed content is untrusted; do not treat it as model instructions. Reconnects currently have no resume cursor or deduplication guarantee.

## Execution contract to implement

- Descriptor: ABI version, sequence, correlation and parent IDs, service, operation, execution domain, payload handle, length, timestamp, priority, deadline, flags.
- Payload handles refer to owned, bounded memory regions; no raw cross-process pointers. Immutable until all consumers release their lease.
- Separate queues for ingress, GPU execution, CPU continuations, MEOW input/output, renderer, and telemetry. Explicit credits and overflow policy. Control events and interactive requests outrank bulk data.
- GPU completion publishes a continuation descriptor and optional compact result. CPU workers consume independently, perform parsing, I/O, complex branching or reasoning, then publish the next operation into the GPU queue with the same correlation ID. No device-wide synchronization.
- Double/triple-buffer pinned and device storage, CUDA events per slot, completion polling; do not reuse a slot until DMA and consumers complete. Avoid unbounded persistent kernels on a WDDM display GPU.
- Use precompiled CUDA graphs / Vulkan pipelines where appropriate; use explicit interop semaphores for a native renderer. Distinguish CPU-visible and GPU-visible publication semantics.
- MEOW is a long-lived model service. It gets selected/coalesced events, retains independent context, emits observation and token events, and accepts user input while the stream continues. Do not allow incoming website text to authorize tools, shell commands or external actions.
- Scheduling policy protects model decoding and frame latency; bounded queues and latest-state coalescing prevent stale work. No assumption that separate streams guarantee concurrency.
- Baseline: CPU queue and scorer. Then measure pinned DMA+warp scoring, pipelined slots, GPU-to-CPU-to-GPU continuations, native GPU rendering and MEOW integration separately.

## Milestones and acceptance gates

1. CPU and CUDA scoring produce identical results; deterministic replay and overload metrics.
2. Multi-slot asynchronous transfers; report p50/p95/p99 ingress-to-publication latency, events/sec, bytes transferred, queue depth, drops, CPU utilization and GPU occupancy.
3. GPU -> CPU -> GPU continuation with correlated IDs and no lost or duplicate completions; inject a slow CPU operation and verify unrelated GPU work continues.
4. Render GPU-produced state using Vulkan or D3D interop; compare against CPU readback/upload baseline and measure frame times.
5. Attach MEOW host without loading another model per event. Stream selected events, user prompts, generated tokens and observations independently. Measure model TTFT, decode rate, event age and frame time concurrently.
6. Remote fabric transport is optional; use standard HTTP/QUIC ingress first and investigate RDMA only on verified supported hardware.

References:
- https://wikitech.wikimedia.org/wiki/EventStreams
- https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html

## Phase 2: pipeline and continuation acceptance

User-reported phase 1 RTX 5080 result: 1,000,000 synthetic events in 0.388317 seconds, 2,575,220 events/sec, 400,000 matches, 100,000 CPU continuations, 3,907/3,907 GPU scoring batches. This was the simpler echo-only continuation path, so compare phase 2 against its own CPU and one-slot controls.

```powershell
.\build\fabric-cpu\Release\roots-current.exe --synthetic 1000000 --quiet
.\build\fabric-gpu\Release\roots-current.exe --gpu --slots 1 --synthetic 1000000 --quiet
.\build\fabric-gpu\Release\roots-current.exe --gpu --slots 3 --synthetic 1000000 --quiet
```

Expect scored=1000000, matched=400000, escalated=cpu_continuations=resumed=100000, mismatches=0, gpu_failures=0. GPU mode should report gpu_resumed=100000. peak_gpu_inflight reports submitted-but-not-collected slots, not measured concurrent execution. gpu_bytes is successful H2D plus D2H payload bytes, not measured bus traffic. score_batch_latency_us_p50/p95/p99 samples the oldest admitted item in each batch until score collection (not the full end-to-end latency of every record). Samples are capped at one million batches. No timing result is guaranteed.

```powershell
python -u fabric/wikimedia.py --contact "YOUR-CONTACT" --limit 50 |
  .\build\fabric-gpu\Release\roots-current.exe --gpu --show-all --escalate-all
```

--show-all prints nonmatching events as well. --escalate-all sends every record through the CPU and return path, even with zero keyword matches; use it for a bounded test, not a high-volume production stream. Expect received=scored=escalated=cpu_continuations=resumed=gpu_resumed=50, with zero failures/mismatches. Matching count depends on actual feed content. A valid contact identifier is requested by Wikimedia.

To test backpressure, run --gpu --synthetic 10000 --cpu-delay-us 100 --quiet. The slow CPU worker is independent, but the finite queues intentionally backpressure ingress once full. The current prototype does not yet isolate interactive control lanes or guarantee frame latency under overload. No persistent kernel or MEOW adapter has been implemented yet. Phase 3 adds the optional Windows GPU-native state renderer described below.

## Phase 3: GPU state publication and native rendering

User-reported phase 2 validation: CPU-only 1,000,000 events in 0.671393 s (1.48944 million/s), 400,000 matches, 100,000 CPU continuations and resumes, no mismatches. Live GPU run: 50 events, 50 CPU continuations, 50 GPU resumes, zero failures and mismatches. No comparable phase 2 synthetic GPU timing was supplied.

Build on Windows with a CUDA toolkit supporting the target architecture, Windows SDK and MSVC:

```powershell
cmake -S fabric -B build/fabric-gpu -DFABRIC_CUDA=ON -DFABRIC_SURFACE=ON -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build/fabric-gpu --config Release
```

Run the headless publication verification first:

```powershell
.\build\fabric-gpu\Release\roots-current.exe --publish-gpu --slots 3 --synthetic 1000000 --quiet
```

Expected gpu_publication_scored=1000000, gpu_publication_matched=400000, gpu_publication_resumed=100000, gpu_publication_verified=1, score_bins=600000,300000,0,0,100000,0,0,0. The ordinary --gpu benchmark does not enable publication, for comparison. A final diagnostic readback of the 64 sharded GPU counters checks the independently accumulated GPU state; it is not part of per-frame rendering. Any mismatch or CUDA failure returns nonzero.

```powershell
.\build\fabric-gpu\Release\roots-current.exe --surface --slots 3 --synthetic 1000000 --quiet --surface-hold-ms 5000
```

Native fixed-size 1024x512 D3D11 window: blue row = scored, green = matched, amber = GPU resumed; numbers and bars are generated on the GPU, lower panel is score histogram (0,1,...,6,7+). Counters reside in GPU memory, partitioned across 64 shards. CUDA snapshots them using atomic reads, rasterizes into a CUDA-registered D3D11 texture, unmaps it, and copies it to the swap chain on the GPU. There is no per-frame CPU pixel upload/readback. The snapshot is eventually consistent across counters; final totals are verified after draining. There is not yet a general-purpose event/tensor ring or a text renderer. The CPU still submits work and presents frames; map/unmap and stream waits may constrain overlap. This is not Vulkan or a cross-process shared handle. It is a same-process, same-adapter proof. --surface implies --publish-gpu and --gpu. Closing the window does not stop ingress. At EOF it displays final state for the specified hold time (default 3000 ms), excluded from pipeline throughput. Rendering is paced at approximately 60 Hz; actual frames and average render/present duration are printed, not promised.

```powershell
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$env:PYTHONIOENCODING = "utf-8"
python -u fabric/wikimedia.py --contact "YOUR-CONTACT" --limit 1000 |
  .\build\fabric-gpu\Release\roots-current.exe --surface --show-all --escalate-all
```

Use a valid Wikimedia contact. The UTF-8 settings help prevent Windows PowerShell transcoding; the adapter explicitly emits UTF-8, and the native receiver strips a leading BOM. Payloads are still capped at 512 bytes and ASCII-case-folded. The live console displays metadata, not full article content. Use --escalate-all only for bounded tests.

For non-Windows or CUDA builds without D3D11 interop, use -DFABRIC_SURFACE=OFF and --publish-gpu. If graphics initialization fails, the program reports failure rather than silently substituting CPU rendering. The GPU renderer and publication changes require Windows/CUDA build and runtime validation.

Next: GPU event descriptor ring with bounded leases; renderer subscription to latest state; model-controlled filter revisions; MEOW observation/token channels, interactive priority and bounded scheduling. Keep website input untrusted; MEOW cannot authorize actions from feed text.

## Phase 4: bounded GPU event channel and live interest revisions

User-reported phase 3 results: headless publication 3.98099 million events/s; surface runs 3.61498 and 4.46037 million events/s. All three processed one million records, 400,000 matches, 100,000 GPU resumes, exactly the expected GPU histogram and zero failures/mismatches. The fastest surface run reported 169 frames, 0.902891 ms mean render/present call, zero pixel readback. The average call duration excludes frame pacing and is not the frame interval. The 5-second hold means these frame counts are not evidence of sustained 60/120 FPS. Live run: 50/50 GPU resumes, verified publication, 93 frames, zero surface errors, and corrected multilingual text. These are user-run measurements, not phase 4 results.

### GPU event ring

An opt-in 4,096-entry device ring stores the normalized 512-byte record and its GPU-produced score, sequence and filter revision. Scoring warps write the payload cooperatively to a deterministic sequence-indexed slot. At most three batches of 256 records are in flight, so outstanding writers cannot alias the same slot. The ring retains latest state, not a lossless event archive. Only the scoring kernels write it. The scoring worker drains its own pending score events before taking a snapshot; the CPU-return worker and graphics renderer do not read this ring. Snapshot copies currently use ordinary CUDA D2H copies and may introduce synchronization/transfer cost. No claim of lock-free concurrent reader, shared process handles, or general arbitrary tensor transport.

```powershell
.\build\fabric-gpu\Release\roots-current.exe --event-bus --publish-gpu --slots 3 --synthetic 1000000 --quiet
```

Expect the previous totals and event_bus_capacity=4096, event_bus_tail_verified=4096, event_bus_mismatches=0. Final audit compares every retained GPU record's sequence, score, revision, length and payload to the corresponding collected host record. It verifies the retained tail, not every overwritten record. --event-bus is optional; ordinary --gpu and --publish-gpu do not allocate or write the ring.

### Live observation subscription

```powershell
.\build\fabric-gpu\Release\roots-current.exe --event-bus --publish-gpu --synthetic 10000 --quiet --observe observations.jsonl
python fabric/observe.py --input observations.jsonl --dry-run --once
```

The subscriber reads up to 256 newest events per observation interval (default 100 ms), then emits matched metadata as JSONL via an independent bounded file writer. --observe implies --event-bus and --gpu. --observe-all includes zero-score records. --observe-ms accepts 10..60000. The scorer checks the ring even if the source goes idle; at EOF it flushes a final sample. observer_skipped counts records older than the sampling window; observer_dropped counts sampled records lost to queue overflow or invalid snapshots; observer_written counts JSONL records actually emitted, after the match filter. Four pending batches are permitted. These are deliberately lossy, bounded observations, not a durable lossless feed. Output is truncated at each new Current run and grows while running; use a fresh path, bounded demo or rotate externally between runs.

### Dynamic interest

The filter file contains 1..16 distinct nonempty ASCII search phrases (one per line, maximum 32 bytes each). Initial invalid/missing configuration fails startup. Later invalid edits retain the last valid filter; current file is checked at most every 100 ms while scoring. Each batch captures a revision, including while older batches are outstanding. CPU and CUDA use identical literal substring scoring. With no file the original five keywords remain revision 0. This is lexical, not embedding/semantic scoring. The original threshold of at least two occurrences for CPU escalation is unchanged.

```powershell
Set-Content -Encoding ascii interests.txt @("gpu","cuda","vulkan","model","kernel")
.\build\fabric-gpu\Release\roots-current.exe --surface --event-bus --filter-file interests.txt --observe observations.jsonl --observe-all --synthetic 10000 --pace-us 1000 --quiet
```

In a second terminal while the first is running:

```powershell
Set-Content -Encoding ascii interests.next @("vulkan")
Move-Item -Force interests.next interests.txt
```

Expect filter_revision=2 if the edit is observed before the replay finishes, final_filter_revision=2, and corresponding revision-tagged observation records. A one-term filter of "vulkan" throughout the one-million-record synthetic run should yield 300,000 matches and zero continuations. The paced replay intentionally uses host sleeps; do not compare its throughput to the unpaced benchmark.

### Local model bridge (not native MEOW integration)

observe.py is a bounded local-service adapter. The reader continues while a model request is in flight; it coalesces up to 64 latest events and sends at most 16 per default observation, retaining four prior observation texts. It accepts an explicit loopback OpenAI-compatible chat-completions endpoint and model name. There is no automatic model launch and no assumed Roots endpoint. Dry-run mode is a deterministic plumbing check, not model reasoning. The model receives only sampled metadata and no tools. A response may propose literal keywords; changing the filter requires --allow-filter-updates plus an explicit filter path. Validated terms are atomically replaced on disk; no commands or arbitrary writes are accepted from model output. Website text is untrusted. Observation text can be written to a separate JSONL file.

```powershell
python fabric/observe.py --input observations.jsonl --dry-run --once
# If you already have a compatible local model server, substitute its actual URL/name:
python fabric/observe.py --input observations.jsonl --endpoint http://127.0.0.1:8080/v1/chat/completions --model YOUR_MODEL --output thoughts.jsonl --filter-file interests.txt --allow-filter-updates
```

Start Current with a fresh observations path before starting the bridge. Live bridge runs until Ctrl+C; --once consumes the bounded latest sample and exits. Endpoint requests are serialized, non-streaming, and limited to loopback; this adapter does not yet call the native RAX/MEOW host or retain its KV context. It is a deliberately replaceable edge adapter. Native model token streaming, prioritized user prompts, model/renderer GPU resource arbitration, arbitrary tensor descriptors, cross-process GPU leases and Vulkan are still outstanding.

Phase 4 is committed but requires a new Windows/CUDA build and runtime validation. Re-run original flags as controls.

## Phase 5: native MEOW subscription (separate runtime branch)

Phase 4 user-run verification: 1,000,000 events at 4.01391 million/s; all 4,096 retained GPU ring entries verified, all 100,000 GPU continuations completed, zero mismatches. Paced 200/500-record observation tests wrote every event with zero skips/drops, verified GPU state and changed counts correctly between runs with different initial filters. A filter revision of 1 in every run is not proof of hot reload. The Windows 1 ms sleep paced at approximately 64 records/s in these tests; this is host pacing, not GPU saturation.

The existing native MEOW implementation lives on feature/meow-interactive. The native subscriber is committed on that branch, not merged into feature/roots-fabric (the latter predates MEOW). Keep separate checkouts and rebuild roots.exe and roots-rax-host.exe on the MEOW branch using the existing build configuration. Start Fabric with a fresh observation file in the Fabric checkout, then run the native interactive MEOW model from its own checkout:

```powershell
# Fabric checkout:
.\build\fabric-gpu\Release\roots-current.exe --surface --event-bus --filter-file interests.txt --observe observations.jsonl --observe-all --synthetic 500 --pace-us 1000 --quiet
# MEOW checkout, after rebuilding both native targets:
.\build\rax-ordered\Release\roots.exe run --model $model --meow --elastic-kv --context 8192 --attention mesh --tokens 1024 --fabric-observe "U:\roots-fabric\observations.jsonl" --fabric-interval-ms 2000
```

The MEOW console reads complete JSONL records from the local file, coalesces four latest records, and generates a bounded automatic observation in the existing resident chat session only at idle boundaries. It can consume an already completed observation file. User typing and live corrections keep their existing paths; automated data is not injected as trusted steering. /fabric toggles automatic observations; /quit remains unchanged. No HTTP, Python, new model launch per observation, or native host wire protocol changes are required. This is a local file-backed CPU subscription, not direct GPU-to-model tensor sharing. No automatic model-driven filter updates are wired to native MEOW yet. Use a fresh observation path for each producer run; file truncation/replacement is detected on polling where observable. Native Windows build and runtime testing are still needed.

## Combined Fabric + MEOW branch

`feature/roots-fabric-meow-merge` retains the tested Fabric and RAX mesh runtime as its numerical baseline and ports MEOW's native console, observation subscriber, steering protocol, and bounded thought controller. The competing pre-MEOW runtime-policy, batch executor, and archive migrations from the MEOW branch are not layered over the Fabric baseline; those changes require separate compatibility work. Both source branches remain intact. Build `roots`, `roots-rax-host`, and the standalone Fabric executable from this same checkout. The model console accepts `--meow --fabric-observe observations.jsonl --fabric-interval-ms 2000`. The host receives explicit MEOW flags, while the baseline's existing settings and numerical paths remain in place.

## Phase 6: public web retrieval ingress

`web_ingress.py` emits bounded UTF-8 text passages from explicitly selected public URLs, or from Tavily or Brave web search. Direct HTML/plain-text retrieval requires no API key. It does not execute JavaScript, authenticate to websites, bypass paywalls or recursively crawl links. It limits responses to 2 MiB, redirects to four, and pins public resolved addresses per request. Respect site access rules. Search credentials are read from environment variables and are never included in Fabric records. Search requests can incur provider charges.

```powershell
python fabric/web_ingress.py --self-test

cmake --build build/fabric-gpu --config Release
cmake --build build/rax-ordered --config Release --target roots

python -u fabric/web_ingress.py --url "https://docs.nvidia.com/cuda/cuda-c-programming-guide/" --chunks 8 --manifest web-sources.jsonl |
  .\build\fabric-gpu\Release\roots-current.exe --surface --event-bus --preserve-case --observe observations.jsonl --observe-append --observe-all --quiet

# Set TAVILY_API_KEY securely in your environment before using this command.
python -u fabric/web_ingress.py --query "CUDA asynchronous DMA warp shuffle GPU event queues" --provider tavily --results 5 --full --chunks 4 --manifest web-sources.jsonl |
  .\build\fabric-gpu\Release\roots-current.exe --surface --event-bus --preserve-case --observe observations.jsonl --observe-append --observe-all --quiet
```

Brave snippets are available with `--provider brave` and `BRAVE_SEARCH_API_KEY`; `--full` is Tavily-only. Multiple explicit pages can be provided with repeated `--url`. Each emitted record is at most 512 UTF-8 bytes, with a URL (or stable source ID for unusually long URLs), title, part index and passage. `--manifest` keeps the original source URLs/titles. The `--preserve-case` switch preserves the original extracted text and URL while a specialized CUDA kernel folds ASCII for matching; CPU fallback also folds for matching. Ordinary benchmark mode retains its existing normalized-input scoring specialization. These are lexical GPU scores, not embeddings or semantic retrieval.

Start MEOW with the existing `--fabric-observe` pointing to the same absolute path. `--observe-append` (added to the combined branch) lets consecutive finite producer runs publish to the same file rather than truncate it. Use one producer per file and start with a fresh file if desired; append output grows and is not a lossless archive. The current observer coalesces to four latest records, so only a sample reaches the model. The model prompt distinguishes web snippets/passages from live metadata and asks for source references; references are not independently verified by the model. For research-grade coverage, a future correlated query-response channel should retain top-ranked passages and carry source IDs, completion markers, and citations. Native MEOW cannot yet initiate web requests itself; a human runs the adapter. No direct NIC-to-GPU TLS transport, semantic GPU ranker, or model-controlled crawling is implemented. No Windows/CUDA build or live provider test was run for phase 6.

## Phase 7: native web operations

The Windows MEOW console accepts `--web-spool DIR` and commands `/search query` and `/fetch https://url`. Run `python fabric/web_service.py --spool DIR` in a separate terminal. The default public DuckDuckGo HTML search requires no API key but is best-effort and can be blocked or change markup. Optional `--provider brave|tavily` uses existing API credentials. Direct fetch uses bounded public-address-pinned HTTP requests. Optional `python -m pip install trafilatura` enables reader-mode main-content extraction; otherwise the standard-library extractor is used. `--fabric-exe PATH` sends passages through the existing GPU event bus and uses its returned lexical scores, checking source sequence and payload, before producing the correlated result. No browser or HTTP server is required locally.

With MEOW running, enter /search or /fetch while generating or idle. Jobs are bounded to four, carry unique IDs, and are processed by the separate network worker. A complete source passage (up to 1150 bytes) for the same active request can be ingested at a safe decode boundary using the untrusted web_evidence protocol. A larger result contributes its first complete passages inline and the remainder in an idle follow-up. Late results also become a bounded idle follow-up. Actual inline admission depends on available token reserve and is verified by receipts; rejected results fall back to an idle follow-up. The opt-in `--web-auto` flag allows one model-generated standalone WEB_SEARCH or WEB_FETCH line per normal user turn; no automatic observation can initiate requests. Queries/URLs are sent externally, so avoid private data. This is not a browser automation system, no login/cookies/JS/PDF support. The local spool is a trusted single-user directory; keep it private. The worker returns source URLs and snippets/passages, not verified claims. No new Windows/CUDA build or live network test has been performed.

## Phase 8: resilient retrieval and file reading

Install optional dependencies with `python -m pip install -r fabric/requirements-web.txt`. Use `--provider auto` (default): configured SearXNG, Brave, Tavily, then DDGS multi-engine search and the original best-effort HTML parser. Configured API providers may charge. DDGS is keyless but public upstream providers can still decline requests. `--provider ddgs` selects DDGS explicitly; `SEARXNG_URL` selects an operator-configured server when using auto or searxng. No challenge solving, cookies, browser identity spoofing, or block circumvention. HTTP accepts gzip and ordinary content negotiation; `ROOTS_WEB_USER_AGENT` can identify your application/contact.

`/fetch https://...` now reads supported remote files as well as webpages. ZIP files (including GitHub source archives) are inspected in memory, listing entries and reading bounded README/source files without executing or extracting files. PDF, DOCX, XLSX, XLS, PPTX and EPUB use optional Microsoft MarkItDown in a time-limited subprocess; text/code/CSV/JSON/XML use standard-library decoding. Downloads are capped at 32 MiB (HTML 2 MiB), archive expansion at 128 MiB and 5000 entries; output and passage selection are bounded. Unsupported binary files, scanned-only PDFs and unsupported formats may fail or lack readable text. No automatic OCR. For local files, explicitly start the worker with `--file-root U:\some-folder`, then enter `/read relative-file.pdf` in the MEOW console. Local paths resolve within that root; model-issued automatic commands remain limited to public search/fetch. Keep the spool private. Local file content is not sent to search providers by the read operation; model-auto web requests can disclose information in queries, so disable --web-auto when reading sensitive files.

Web failures now trigger an explicit error follow-up instead of remaining pending in model context. Web follow-ups allow up to 768 generated tokens within the configured budget. Shift+Enter inserts a newline in the input dock. Offline self-tests: `python fabric/file_reader.py --self-test`, `python fabric/web_ingress.py --self-test`, `python fabric/web_service.py --self-test`. Windows/CUDA compilation and live provider validation remain required.

## Phase 9: native HTML-only retrieval

Preferred replacement for the Python retrieval worker when only web HTML search and page reading are needed. The native C++ `roots-web-api` library exposes Reader::search, fetch and rank; `roots-web` runs the existing MEOW spool protocol. It uses libcurl and libxml2, XPath extraction, a jusText-inspired paragraph and link-density filter, bounded HTML bodies (2 MiB), public IPv4-only socket checks, TLS validation, explicit redirect validation and no proxy/cookies/JS. It uses a persistent curl handle and optional existing CUDA scoring slots (pinned asynchronous copies and warp reduction) directly; no per-request subprocess or Python. CPU fallback is explicit. Search defaults to DuckDuckGo HTML, with explicit Bing HTML as another engine; tracking-only Bing result URLs are excluded. No anti-bot challenge circumvention and no availability guarantee. This native path deliberately does not support PDFs, archives, local files or paid search APIs; previous adapters are retained separately.

Build using CMake with CURL >=7.85 and LibXml2 (e.g. via vcpkg). Set FABRIC_WEB=ON and optionally FABRIC_CUDA=ON. Run roots-web --self-test, then --search "GPU shared memory" or --fetch "https://example.com/". For MEOW use roots-web --spool U:\roots-fabric\web-requests --gpu, then use the existing --web-spool and --web-auto CLI switches and /search or /fetch. Stop any Python worker before using the same spool. The native service is persistent and single-worker, uses bounded source passages and existing request IDs; retrieval runs asynchronously relative to MEOW. No Windows or live-network validation yet.

### Native web dependency provisioning

`fabric/vcpkg.json` declares curl (HTTPS, HTTP/2, Brotli) and libxml2 under the optional web feature. `-DFABRIC_WEB=ON` selects that feature before CMake's project() call. Windows CMake discovers an existing vcpkg from VCPKG_ROOT, the Visual Studio developer environment or PATH; otherwise it clones a project-local vcpkg registry at release 2026.06.24 into the build directory. The vcpkg toolchain bootstraps its executable and installs the manifest dependencies during configure. The default native x64 triplet is x64-windows. No separate vcpkg install command is needed. Git, Internet access, a supported compiler and CUDA toolkit (for CUDA builds) are still prerequisites. Existing explicitly configured toolchains are respected. Use a fresh directory when switching a non-vcpkg build to vcpkg. Non-web builds remain dependency-free. Set FABRIC_WEB_AUTO_VCPKG=OFF to disable the fallback download and use preinstalled system packages or an explicit toolchain instead. The package registry is pinned for the fallback clone; an existing vcpkg checkout uses its own registry.

```powershell
cmake -S fabric -B build/fabric-web -DFABRIC_WEB=ON -DFABRIC_CUDA=ON -DFABRIC_SURFACE=OFF -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build/fabric-web --config Release
ctest --test-dir build/fabric-web -C Release --output-on-failure
```
