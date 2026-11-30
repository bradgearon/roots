# Dynamic Surface scene — stage 1

The Windows live-translation mode uses a single WGC frame pool and four cooperating responsibilities. The owner loop acquires current, safety-checked frames and tracks existing optical elements. A separate WinRT-initialized worker owns OCR; the managed client translates live IDs asynchronously; the Direct2D thread retains the latest native scene and cached text layouts.

* WGC FrameArrived and OCR completion notify the owner directly in live presentation, coalesced and limited to approximately 30 Hz. The 100 ms timer is a safety/quiet-frame watchdog (1 s in recording-only mode). Actual cadence depends on UI Automation, frame conversion, style sampling and drawing cost. Safety inspection is not bypassed to hit a frame-rate target.
* The discovery mailbox has one pending job and one completed result; newer observations replace pending work. The worker receives a redacted, immutable grayscale frame, never an unredacted color image. Recognition uses the existing Tesseract / Windows OCR policy and detail recovery. Submit changed content at most every 250 ms, or a recovery pass every 3 s for quiet scenes.
* Each optical line has a monotonically allocated tracking ID. A contrast-normalized, coarse glyph-shape descriptor follows bounded motion (16 px in both axes, 64 px along either axis). OCR establishes the initial text and geometry without needing a valid motion descriptor if the source frame has not changed. The tracker tolerates changes in brightness, contrast and individual pixels. Text is hidden when its shape is no longer recognizable, a match is ambiguous, or geometry/redaction fails. An unverified track can recover for 800 ms; a newly recognized or corrected line receives a new ID. Frames/templates are transient memory only and are not written to the Tree or sent to the translation server.
* A source/safety epoch invalidates pending and completed discoveries. A late OCR result may bind directly to its original bounds when the current frame is unchanged, or follow an approximately matching glyph shape when it has moved. Exact region equality is not required. Source-local coordinates preserve IDs across verified window moves. UIA remains a separate text source and safety gate.
* The native compositor receives latest-only geometry/style snapshots; the managed translation client receives membership/content changes, not position-only updates. Existing replies remain bound to live IDs, and the pinned translation engine, endpoint and wire format are unchanged.
* The last safe redacted frame may be retained in memory while WGC is quiet, only while current source geometry, semantic rows and masks agree. Fresh frames replace it; source changes, resize and unsafe observations invalidate it. A quiet same-monitor, fully visible window may reproject if size, relative masks and semantic geometry match exactly. Stationary matches claim their regions before moving tracks, preventing duplicate bindings.
* Diagnostic lines report frame, visible, registry, movement, loss, discovery, admitted rows, unmatched shapes, stale frames and recaptures without captured text. WGC drains stale buffers, waits briefly for a current frame and reattaches a starved capture pool. Primary OCR publishes before optional detail recovery.

This is a conservative first stage: coarse shape tracking tolerates small appearance changes but may still lose text on large movement, heavy animation, scaling or obscuration until discovery recovers it. Group-motion transforms, UIA location events, region-only OCR, adaptive tracking frequency and GPU-resident DirectComposition remain subsequent optimizations. The retained Direct2D layered-window backend still redraws a complete dirty frame. No Windows throughput claim is made before live testing.

## Acceptance checks

1. Start the host and launch Surface with live translation. Existing translated labels should remain while recognition and translation are pending for other regions.
2. Scroll a list in small integer increments, and verify that moved counters increase without new translation requests for unchanged optical IDs.
3. Change or remove text, focus another window, resize, open a protected/sensitive surface, or lock the session: stale translations must disappear rather than follow guessed positions.
4. Toggle Experience recording independently of live translation. Verify translation and the scene survive the toggle; no paused content enters the Tree.
5. Exercise static screens, UIA-heavy browser windows, animated games, and WGC quiet frames. Measure tracking cadence and OCR turnaround before tuning the search radius, timer or rendering backend.
6. Run the native CTest suite including the portable tracking checks (stationary, movement, axial scrolling, single-pixel noise, changed contrast and background, blocked region, ambiguous match, missing text, different shape, bounds).

## Stage 2: settle-triggered neural detection

The existing 100 ms live acquisition timer is retained as a watchdog; frame-arrival and crop-completion notifications now trigger earlier owner passes. A D3D11 compute pass samples the original WGC texture into 32 x 18 luminance/edge/density cells. GPU readback is 9,216 bytes (576 uint4s), with a CPU fallback on the redacted grayscale frame when the source is partially off-monitor or compute is unavailable. Masks are applied in the shader before accumulation. The summary is not persisted, and no translated overlay is sampled.

The activity gate compares the current summary with both the preceding observation (motion) and last queued scene (change). Queue the first observation immediately; significantly changed scenes after 80 ms of approximate quiet, or after 400 ms of continuous pending motion, with at least 150 ms between checks. Periodic recovery occurs after 4 seconds, including static screens. Track loss requests an urgent check as soon as the minimum interval permits, and that request survives the cooldown. The first observation of a new source starts a new settling epoch. The queue remains latest-only. Full-resolution redacted frames are still needed for the existing tracking and styling path; the gate does not eliminate those reads. Only queued discovery jobs build detector input.

The detector is PP-OCRv6_medium_det_onnx from PaddlePaddle (SHA256 eb13b44b25bb36f89528b68720af8a61d9cf381176107f465db1757b65d086e1). Build provisioning installs a separately pinned ONNX Runtime DirectML 1.22.0 and DirectML 1.15.4. Detector weights are cached under LocalAppData\Roots\models\PP-OCRv6_medium_det_onnx; nothing updates PLaMo or llama.cpp. DirectML is preferred, CPU is the inference fallback, and the original full-screen OCR path remains available if neural detection is unavailable or produces no usable crops.

Queued discovery builds an aspect-preserving, stride-32 BGR image up to approximately 1280 pixels on the long edge. It uses the model's BGR mean/std normalization and DB probability map. Bounded connected components and rectangular expansion approximate the original polygon postprocess; this implementation is not bit-for-bit PaddleOCR. Crop boxes map back to the original source. Tesseract (or its current fallback) recognizes only new regions; strong overlaps with already tracked text are skipped outside recovery. Results publish incrementally; periodic native-resolution full OCR recovers missed small text. Capture safety masks, geometry checks and source epochs remain authoritative. Model inference and live performance require Windows validation.

Use build-surface.cmd to provision and compile. Pass -NoDetector to build without the neural detector (activity gating remains active). Diagnostics identify GPU/CPU reduction, settled/motion/recovery counts, detector backend and latency, crop counts and recognized lines.


## Retained visual diagnostics

Run launch-surface.cmd --capture --translate en --overlay-debug (or --debug). The flag also enables console diagnostics. It does not alter detection cadence, translation selection, or OCR thresholds. Cyan corner brackets Dn are the last completed neural detector boxes in source coordinates; gray On denotes a full OCR fallback result when the detector was unavailable. A successful new detection atomically replaces all those boxes, even when empty. They remain while settling, queued or actively detecting. The source/safety epoch clears them immediately on invalidation. They are historical detector coordinates, not claimed to have moved with text. Continuous outlines show the actual current render list: amber E means eligible with no replacement reply (including original-language replies, which the native layer does not receive), green E means actually drawn by Direct2D, violet E means a reply exists but no replacement was drawn, and violet T means recognized optical track excluded from the render list. A worker-backed mailbox exposes actual job IDs, phase, trigger, crop progress, last detector duration and source-local boxes; the render loop polls it independently of UIA. The activity indicator reports the actual settle gate, not a separate animation. The overlay remains visible even with zero translations. No debug text, pixels, geometry or IDs are written to the Tree or sent to the translation service. Tests cover snapshot retention, replacement (including empty results) and stale epoch rejection.


### Recording the visual diagnostics

Roots' own overlay HWND is always recordable (WDA_NONE), both for ordinary translations and debug diagnostics. No additional flag is required. The old `--record-overlay` flag is accepted solely for compatibility. Only Roots' presentation window changes affinity; protected source windows, sensitive-control redaction, source identity/foreground checks and WGC window-only capture remain unchanged. No image or video file is written by Roots. Use a full-display capture (for example OBS Display Capture or Win+Print Screen while the source remains foreground); window-only recording may omit a separate layered overlay, and screenshot tools that steal foreground can trigger the existing hide rule. A recorder preview can itself become an eligible source when focused, so keep the original app foreground while collecting diagnostics.


## Parallel discovery, recognition and translation

The first verified frame now queues detection immediately; subsequent scene changes use the existing settle/deadline gate. The pinned Medium detector owns its own discovery thread. Four resident crop recognition workers consume a shared bounded queue, refreshing equivalent pending regions in place and discarding obsolete source epochs. Results are published per crop without waiting for the rest of the image. Large title glyphs are resized for recognition, dark-background crops are normalized, and weak crops get one thresholded retry. Strong neural evidence permits a bounded relaxation of the Japanese OCR confidence gate; numeric and decorative fragments remain excluded. Recognized optical text that cannot obtain a coherent solid background receives a translucent dark backing within its verified bounds instead of being dropped.

The managed receiver independently classifies newly recognized text using the existing pinned FastText model, prioritizes high-confidence foreign-language items, and starts up to four concurrent authenticated loopback translation requests (initially HTTP, now exclusively over the correlated v2 socket). The PLaMo model and its launch arguments are unchanged; actual simultaneous model execution depends on the server configuration. Short ambiguous strings retain automatic source fallback. Original-language replies are acknowledged to the native compositor and appear gray in debug mode instead of indefinitely amber. Queue and in-flight counts are logged without captured text. Tests include immediate initial discovery, neural evidence on large Japanese text, and a fallback style for complex backgrounds.


## Correlated translation completion

The receiver uses one authenticated loopback v2 binary WebSocket. A monotonic request ID identifies a TaskCompletionSource independently of the current optical element ID. A dedicated reader resolves replies out of order; a separate delivery task fans cached results out to matching live elements even when inference workers are busy. FastText supplies an optional source language in a scored request envelope, and the host accepts multiple concurrent requests without awaiting the previous result. Cancellation is correlated to the request. The old v1 lane remains available for older clients. PLaMo startup reports the server's actual total_slots property when available, without changing model files, context or launch arguments.

Large bright title crops now try isolated light ink and alternative polarity; large tracking patterns are sampled with bounded work rather than rejected above 262,144 pixels. Optical OCR normalizes adjacent CJK whitespace and may restore a hidden identity when fresh recognition confirms the same text and geometry within five seconds. Hidden elements are not drawn. Crop outcome counters distinguish empty, weak and usable OCR results.


### Socket-only Surface transport

Surface never sends a translation over an HTTP request/response route. The scored v2 binary WebSocket is mandatory. A failed upgrade is logged with its status (including an explicit stale-host hint for 404); pending requests reconnect on demand after a bounded deadline. Socket replies resolve correlation promises. Classification, scene publication, completion and cache delivery signal the translation workers. An unsuccessful request has an explicit next retry time; waiting workers no longer wake every 250 ms to search the queue. The separately pinned llama.cpp process still exposes its native loopback HTTP completion API; this change does not replace the inference runtime or change other clients.

Other current timing/transport boundaries: native Surface uses a 100 ms live/1000 ms observation timer and WGC frame acquisition with bounded 15 ms fresh-frame waits; the compositor checks validity and the debug mailbox every 33/100 ms; Experience policy is read every 150 ms (200 ms while paused in observation-only mode). These are local operations, not translation-result requests. Chrome and Android legacy translation fallback and Chrome Tree HTTP are separate migration work. Model provisioning uses HTTPS and model startup readiness uses HTTP. FastText, Tesseract and DirectML run locally; native/managed Surface communicates over redirected pipes.


## Renderer content hash cache

The managed client already hashes exact source text using a dictionary for one target language per Surface lifetime. The native compositor now keeps its own bounded LRU content index (2,048 entries, four million wide-character units), using string hashing plus exact equality to guard against collisions. A content reply on the existing local command pipe carries original text and replacement, not a screen element ID; an empty replacement means resolved original. It updates every currently admitted matching element and remains available if the element is temporarily absent. Scene updates bind cached content to the latest valid geometry and style immediately, even for newly assigned tracking IDs. Existing ID bindings are retained only if the original text still agrees. Cache misses alone require classification and translation. Cache hits do not waive capture safety, OCR admission or geometry. Cache data remains process-local RAM and is not written to the Tree. The network WebSocket protocol, inference, OCR and thresholds are unchanged. Rebuild both native and managed Surface with build-surface.cmd; the host is unchanged.


## Short labels and title presentation adjustment

FastText now scores any nonempty letter-bearing input rather than rejecting input with fewer than three letters. The existing reliability and source-language confidence policy remains unchanged; uncertain labels may use automatic source selection. Two-character CJK recognition already uses the normal CJK admission path, so there are no added OCR passes, scaling changes or relaxed visual confidence thresholds. Ready translation work remains ordered by the existing priority score, but newly arriving unscored items can no longer block lower-scoring ready items from free worker slots. There is no color-based translation priority.

For large regions (height at least 64 physical pixels) that already use the translucent, uncertain-background fallback, the renderer fits a centered compact neutral caption within the original verified bounds instead of filling the entire title rectangle. Ordinary solid-background replacements and small labels retain their original appearance. The content cache and binary WebSocket protocol are unchanged.


### Selection polarity

Selection bars commonly change dark glyphs on light paper into white outlined glyphs on a darker colored strip. Signed grayscale correlation rejected these as different elements even though the words were unchanged. The tracker now accepts strong inverse correlation and, only for strongly inverse candidates, compares complementary dark/light ink descriptors relative to a coherent local perimeter background. This ignores the dark outline around bright selected glyphs. Normal positive matching, existing admission thresholds, spatial ambiguity rejection, safety masks, OCR, cache keys, renderer and translation transport are unchanged. Test cases cover dark-to-light, light-to-dark, movement, outlined highlights and empty selection bars. The current style is still sampled from the current frame.


### Immediate menu cache delivery

Previously the independent managed cache-delivery lane flushed one pipe command for each ready result. It now snapshots all currently ready unique content and publishes bounded batches over the existing local pipe, without waiting to fill a batch. The native compositor validates each whole batch before inserting it in the hash cache, then binds all available content to the current scene in one traversal and signals the renderer once. Existing native cache hits on scene publication still require no pipe round trip. The four socket inference workers and FastText classification remain independent; only cache misses use those workers. Native capture, recognition, layout, cache key, socket framing and model parameters remain unchanged. The new delivery-batch counters help distinguish cached content delivery from inference requests. This optimization does not bypass recognition or geometry safety.


### Change-to-presentation latency

Live WGC frame notifications and completed OCR crops wake the owner through one coalesced pending message, bounded to approximately 30 Hz. No new capture or OCR thread is introduced. The owner still validates foreground, session, UIA safety masks and geometry on every pass; a slow owner drops intermediate notifications rather than queuing frames. Keep the 100 ms watchdog for quiet sources, final suppressed notifications, discovery deadlines and notification failures. The 80 ms settle time, 400 ms motion deadline and 150 ms minimum interval apply to new detection, not tracking or cached translation. The 4 s recovery interval is unchanged. All recognition, cache, rendering, socket and inference parameters are unchanged.


### Hardware GPU change-map fast path

The WGC arrival event still wakes the capture owner. A hardware D3D11 feature-level 11+ compute shader now compares the current texture against a GPU-resident reference of the last successfully admitted frame. Each 32x18 workgroup checks its tile in parallel, including RGB and alpha. The CPU receives a 576-bit tile mask (72 bytes) plus a 4-byte opacity flag. Exact unchanged frames bypass full-frame CPU readback, grayscale conversion, fingerprinting and style resampling; the owner still checks current foreground, masks, geometry and semantic membership, processes completed OCR and runs the discovery watchdog. Small opaque changes transfer only merged dirty rectangles (up to 12 rectangles and one-quarter of the image area) using CopySubresourceRegion. Changed crops use the original WinRT grayscale conversion and update the retained color/gray buffers; gray buffers use copy-on-write while recognition jobs hold immutable snapshots. Existing GPU structural reduction is still used on changed frames to schedule discovery. GPU-verified frames use a monotonic revision instead of the old full-frame CPU hash. No translated overlay pixels are sampled.

This path is opportunistic and only runs on fully visible, mask-free source windows with the supported BGRA8 texture format and verified hardware shader resources. WARP, older devices, masks, nonopaque partial changes, large changes and failures use the existing full-frame capture path. Source/epoch invalidation releases the GPU reference. There is no new launch flag or Windows SDK DirtyRegions dependency. GPU result mapping is still synchronous on the existing event-driven capture owner; this is not an asynchronous fence-based worker or a fully GPU-resident OCR engine. Diagnostics distinguish GPU unchanged frames, GPU partial updates, full frame reads and patch bytes.


### Native Windows dirty-region priority

On Windows 11 build 26100 and newer, where both the SDK projection and runtime expose the dirty-region properties, the live capture session explicitly selects ReportOnly. The full capture texture remains valid. Native rectangles are accumulated across the drained frames and mapped onto the existing bounded tile/partial-readback planner. If the source is safe, has a valid retained reference, notifications and acquired frames agree, and the report is small or empty, no change-comparison shader is dispatched. Large/invalid reports, possible dropped frames and an exact verification at least once per second of incoming frames fall through to the full GPU comparison. Native partial commits update only the corresponding rectangles in the GPU reference, so an omitted change remains detectable on a later exact comparison. Changed patches must be opaque. The existing full readback is the final fallback. Old SDK projections compile out native support, and unsupported runtime calls fail safely. No new options, no capture of additional windows, no change to OCR admission or translation. Counters distinguish native unchanged, native partial, native fallback, GPU unchanged, GPU partial and full reads. Source masking and visible-window checks still apply to every path.

## Regional neural text discovery

The regional detection branch replaces the global live discovery gate. Native
WGC dirty reports and hardware exact texture comparison feed their existing
32×18 tile map into the discovery scheduler, including exact GPU maps from
frames that exceed the partial-readback budget. If those paths are unavailable,
compare tiles of consecutive redacted grayscale frames on the CPU. No
second structural-summary shader is required on this live path. CPU fallback
cannot distinguish equal-luminance color-only changes; periodic recovery remains
necessary.

Each dirty tile has independent pending, last-change, and last-submit timing.
Localized changes (up to six dirty tiles) and verified track loss become ready
without waiting for the rest of the scene, subject to a 150 ms per-tile
minimum interval. Other changes settle after 45 ms or reach a 220 ms
motion deadline. These are scheduling thresholds, not guaranteed display
latency; the capture owner's existing event/quiet watchdog and worker
availability still determine actual execution.

Ready tiles form bounded rectangles with horizontal and vertical context
(at least 96 and 48 physical pixels respectively). Nearby rectangles merge
when economical; distant dirty areas remain separate. More than twelve
rectangles or a summed padded area exceeding 60% of the source triggers
a full-scene pass. Initial discovery and recovery every four seconds also
use the full scene. Crop context and recovery mitigate text cut off at an
artificial region boundary.

The latest-only detector mailbox unions outstanding dirty tiles when replacing
a pending job, rebuilding its inputs from the newest verified redacted
snapshot. It does not drop an unrelated pending region. The same resident
PP-OCRv6 detector handles variable input sizes, with the existing DirectML/CPU
execution policy. Each completed region immediately releases eligible
recognition crops to the existing four OCR workers. Model boxes map from
crop-local pixels back to source pixels before masks, tracking, and OCR
admission. Successful detection invalidates older pending crops only when
their bounds were covered by that pass. An empty successful region is not a
fallback signal; failed/unavailable inference runs OCR only within the
affected scope. The existing cache, parallel translation socket, retained
renderer, privacy masks and source epochs are unchanged.

Diagnostics include full versus regional jobs, prepared detector input
count and pixel count (including jobs superseded before execution). These
counters are not throughput benchmarks. The CTest suite includes
roots-surface-regional-check for independent settling/cooldowns, exact
CPU changes, coverage, context padding and coordinate remapping. The
optional Windows model smoke test also exercises varying input shapes.
Actual DirectML inference and capture-to-overlay performance require
Windows qualification.

### Regional title and dialogue responsiveness

Surface now uses the FastText model directly on its already-resident
classification worker. No per-label Task.Run, native script/length/repetition
gates, kana override, or minimum-letter rule for confidence. The Surface-only
reliability policy uses FastText confidence and margin, independent of length.
Uncertain language is sent with automatic PLaMo source selection; non-letter
content is resolved original without a PLaMo request. The other clients retain
their existing FastText policy. OCR still requires valid geometry, nonblank
content and a uniform minimum recognition confidence of 20 when available;
no mask, protected-window, foreground or epoch rule has been relaxed.

Each tile now has a source-local revision stamp. Unchanged text tracks avoid
unnecessary shape matching, and a delayed OCR result remains eligible when
its own region has not changed despite unrelated motion. Dirty portions of a
known title expand discovery to include the complete text bounds. Model boxes
at artificial crop edges may extend into the retained native-resolution
snapshot, subject to the existing masks; a smaller known track does not
suppress a wider proposal. OCR serials prevent old completions from replacing
newer text. Updated local text need not exceed the old reading's confidence
merely because some other part of the screen changed.

Regional scheduling now uses 25 ms settling, a 120 ms motion deadline and a
75 ms per-tile minimum interval. Ready local changes take precedence over
periodic recovery; recovery still runs by its separate 8-second hard
scheduling deadline. Regional and new-scene OCR work is prioritized above
recovery work; completion wakes the existing coalesced owner immediately
rather than sharing the WGC 30 Hz wake throttle. The four existing socket
workers give newly visible text priority and age waiting work. Translation
diagnostics include mean classification, visibility-to-reservation and
request time (aggregate counters, no text). The detector, language model,
translation model and WebSocket protocol remain pinned and unchanged.

The reported timings are scheduling parameters, not measured end-to-end
performance. Regression fixtures cover short labels, independent region
revisions, title context and clipped/wider proposals. Rebuild and validate
on Windows with the actual game; no privacy-mask relaxation or GPU inference
claim follows from model-free fixtures.

