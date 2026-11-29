# Dynamic Surface scene — stage 1

The Windows live-translation mode uses a single WGC frame pool and four cooperating responsibilities. The owner loop acquires current, safety-checked frames and tracks existing optical elements. A separate WinRT-initialized worker owns OCR; the managed client translates live IDs asynchronously; the Direct2D thread retains the latest native scene and cached text layouts.

* The owner timer requests a pass every 50 ms in live presentation (1 s in recording-only mode). Actual cadence depends on UI Automation, frame conversion, style sampling and drawing cost. Safety inspection is not bypassed to hit a frame-rate target.
* The discovery mailbox has one pending job and one completed result; newer observations replace pending work. The worker receives a redacted, immutable grayscale frame, never an unredacted color image. Recognition uses the existing Tesseract / Windows OCR policy and detail recovery. Submit changed content at most every 250 ms, or a recovery pass every 3 s for quiet scenes.
* Each optical line has a monotonically allocated tracking ID. A strict luminance template verifies unchanged source pixels and bounded integer motion (16 px in both axes, 64 px along either axis). The old text is hidden when the original patch no longer verifies, when a match is ambiguous, or when geometry or redaction fails. An unverified track can recover for 800 ms; a newly recognized or corrected line receives a new ID. Frames/templates are transient memory only and are not written to the Tree or sent to the translation server.
* A source/safety epoch invalidates pending and completed discoveries. A late OCR result must match the current redacted frame before it can create a visible element. Source-local coordinates preserve IDs across verified window moves. UIA remains a separate text source and safety gate.
* The native compositor receives latest-only geometry/style snapshots; the managed translation client receives membership/content changes, not position-only updates. Existing replies remain bound to live IDs, and the pinned translation engine, endpoint and wire format are unchanged.
* The last safe redacted frame may be retained in memory while WGC is quiet, only while current source geometry, semantic rows and masks agree. Fresh frames replace it; source changes, resize and unsafe observations invalidate it. A quiet same-monitor, fully visible window may reproject if size, relative masks and semantic geometry match exactly. Stationary matches claim their regions before moving tracks, preventing duplicate bindings.
* Diagnostic lines report frame, visible, registry, movement, loss and discovery counts without captured text.

This is a conservative first stage: strict templates intentionally hide on subpixel movement, animated backgrounds, or non-identical glyph rasterization until discovery verifies the new text. Group-motion transforms, UIA location events, region-only OCR, adaptive tracking frequency and GPU-resident DirectComposition remain subsequent optimizations. The retained Direct2D layered-window backend still redraws a complete dirty frame. No Windows throughput claim is made before live testing.

## Acceptance checks

1. Start the host and launch Surface with live translation. Existing translated labels should remain while recognition and translation are pending for other regions.
2. Scroll a list in small integer increments, and verify that moved counters increase without new translation requests for unchanged optical IDs.
3. Change or remove text, focus another window, resize, open a protected/sensitive surface, or lock the session: stale translations must disappear rather than follow guessed positions.
4. Toggle Experience recording independently of live translation. Verify translation and the scene survive the toggle; no paused content enters the Tree.
5. Exercise static screens, UIA-heavy browser windows, animated games, and WGC quiet frames. Measure tracking cadence and OCR turnaround before tuning the search radius, timer or rendering backend.
6. Run the native CTest suite including the portable tracking checks (stationary, translation, axial scrolling, changed pixels, blocked region, ambiguous match, missing text, bounds).
