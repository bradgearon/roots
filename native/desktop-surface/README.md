# Desktop Surface — first implementation slice

Build and run on Windows 11 with Visual Studio 2022 C++/CMake, a recent Windows SDK
including C++/WinRT headers and .NET 9. The normal Roots launcher, existing
translation services, Android, Axon, Mesh and model pins are not changed.

From the repository root:

```cmd
build-surface.cmd
launch-surface.cmd
launch-surface.cmd --status
launch-surface.cmd --search "gate"
```

Start the watcher once; explicitly launching it enables capture immediately. It automatically
follows the currently focused eligible application; it never launches, injects
into, or controls that application. No executable name is required. Switch
between already-running programs normally. The foreground window is the initial
capture scope, not every monitor, occluded/background window or entire desktop.

Optional controls: `launch-surface.cmd --capture --exclude private-app.exe`
adds an exclusion; repeat --exclude for multiple executables.
`launch-surface.cmd --capture --no-ocr` uses UI Automation only.
By default the worker uses two independent reading paths. Cached UI Automation
queries read visible labels and read-only text; a bounded control walk is
available if a provider rejects cached queries. OCR reads the actual foreground
window pixels, including rendered page text, games, images, and canvas text.
A separate accessibility safety query identifies editable/password rectangles.
Those regions are blanked before recognition; they no longer suppress the whole
window. If the safety query or coordinate mapping fails, OCR is skipped rather
than reading unredacted pixels. The structured reader can continue. Full-resolution
overlapping tiles support 4K and large windows within a 16-megapixel frame budget.
Screen changes are fingerprinted only in memory and identical frames are skipped.

### Local OCR engine

The native worker uses an installed 64-bit Tesseract 5 engine when available
(Apache-2.0; upstream installation information:
https://github.com/tesseract-ocr/tessdoc/blob/main/Installation.md).
It looks in `%ProgramFiles%/Tesseract-OCR` or an absolute trusted
`ROOTS_TESSERACT_DIR`. It loads the C API and language data once and passes
redacted grayscale pixels in memory, not image files. English is the default;
set `ROOTS_OCR_LANG=eng+jpn` for multiple installed traineddata languages.
On a normal capture launch, `launch-surface.cmd` checks for the installed engine
and English data. If absent, it provisions the pinned UB Mannheim Tesseract 5
package through Windows Package Manager. Windows may require approval for the
first installation. An existing configured installation is never overwritten.
`--status`, `--search` and `--no-ocr` skip provisioning. If installation is
unavailable or fails, capture continues with the existing local backends.

If Tesseract is absent, Roots attempts the existing Windows.Media.Ocr backend.
Microsoft officially supports this API in packaged desktop applications; an
unpackaged executable may not have a usable engine. If the console reports
`no-ocr-engine`, install the upstream Windows Tesseract 5 distribution, e.g.
`winget install --id UB-Mannheim.TesseractOCR --exact`, then restart the watcher.
No rebuild is needed for this optional backend. Neither backend sends media to a
network service. The console displays process IDs, visible UIA counts, mask
counts, OCR coverage/backend status, and periodic committed-event totals;
it does not print captured text. Use the existing Experience viewer or
`launch-surface.cmd --search "example"` to read stored observations.

The current scope is the active foreground window (including its displayed
portion on multiple monitors). Whole-desktop simultaneous monitoring,
background-window acquisition and visual scene understanding remain separate
work. No process-name blacklist has been reintroduced.

This milestone is experimental, not a broad desktop capture release. Keep the
visible console open and press Ctrl+C to stop. Experience pause disables durable
recording only. Stop Surface entirely before opening private content if live
translation is enabled; OCR cannot reliably recognize every sensitive surface. There are no built-in process-name exclusions.
The optional --exclude argument is the only name-based exclusion. The collector
still checks foreground visibility, current Windows session, secure desktop and
capture protection, and fences sensitive accessibility controls. Browsers are
eligible for this same native policy; the planned authorized DOM lane will
provide richer browser text without duplicating native observations. No key/clipboard/microphone collection, no injection
or protected capture bypass. Use an ordinary desktop/borderless game.

The native agent monitors foreground transitions, verifies process creation time
and window identity, checks lock/input desktop, records bounded focused/idle
spans, and samples static text at approximately 1 Hz. It revalidates the source
before forwarding any observation. UIA queries, fallback traversal and the WGC frame pool are bounded,
and OCR uses temporary memory only. Input idle status is recorded independently of text observation: an unlocked
screen may still be presenting a cutscene or movie. Secure desktop and lock
boundaries still suspend capture. Active time is not work/billable time.
No screenshot, recording, raw PCM or image archive is created. Repeated visible
text at the same coordinates is suppressed until it changes/disappears or the
source changes.

The independent managed receiver launches the native child, owns its inherited
anonymous pipes and local database, validates source and time fields and groups
body/process/parent/interval/evidence roles into atomic NativeTree batches.
The private database is %LOCALAPPDATA%/Roots/Experience/experience.db, not the
existing social Tree. No LAN endpoint, automatic network transfer or Mesh
registration is added. The console search command is an explicit local display
of committed text. Start the regular Roots host with launch.cmd as well, reload
the Chrome extension, and open its existing Tree page. The Knowledge source
selector switches between social/received knowledge and private desktop
Experience. The default Experience view is **Screen groups**, with date
headings and newest observation time first. A screen group combines all text
observations emitted by the same foreground reading pass; each original
observation retains its identity, coordinates, source and weights. Legacy
observations group by session and timestamp, without migrating or deleting
stored records. Search and branch filtering return the entire matching screen
for context. Grouped records and raw fragments remain available, including
activity intervals. All views page in descending observation time using a stable
sequence tie-breaker. Repeated unchanged text remains deduplicated, so a group
is a reading pass's observations, not a saved image or guaranteed complete
transcription of every pixel. Live refresh, search, scoped branches,
and native 128-component lexical weight inspection work across both sources.
Experience branch membership uses the same literal-matching native agents;
new observations join matching branches automatically. Compile private Experience
GGUF writes only %LOCALAPPDATA%/Roots/Experience/experience.weights.gguf,
with a recorded revision and no exchange integration. These are lexical feature
weights, not learned semantic relationship strengths. The watcher remains
independent of the existing PLaMo launch and TLS configuration.
It does not yet materialize full section/scene graphs or reconcile all unobserved
intervals, has a visible console rather than a tray, and has no retention UI.
The view can read during capture. Stop the watcher and host before removing private data. OS-managed paging/crash
behavior is outside the collector's guarantees.

## Audio: Inworld realtime adapter

The chosen initial separator is Inworld Voice Isolator v1 realtime (Apache-2.0,
48 kHz mono). The upstream package version is pinned to 1.0.0; model registry
checksums are verified by the publisher's loader. This reference worker is
Python/PyTorch, not GGUF; native conversion is not a prerequisite for testing.
Create a dedicated virtual environment, select the matching PyTorch CPU/CUDA
wheel, and install audio/requirements-inworld.txt explicitly. The ordinary
Surface and Roots launchers never install it, download weights or start it.

audio/inworld_worker.py implements a binary, memory-only streaming transport.
It loads once, opens one model streaming session, accepts little-endian float32
mono blocks (normally 960 samples / 20 ms) and returns final speech and
sample-aligned residual pairs. The default lookahead is 2 frames / 20 ms;
startup handshake reports the model's actual algorithmic latency in samples.
The reference 63 ms excludes inference, scheduling, transport and speech
translation. CPU/CUDA selection is explicit, a backlog is bounded to two
seconds, and explicit EOS flushes only real input. EOF cancels. The worker
requires cached weights or an explicit local safetensors path unless the
operator selects --allow-download. Do not use --allow-download in the live lane.

Source sample indices allow the caller to align the residual with original PCM.
Voice plus residual reconstructs the aligned mono input, within floating-point
roundoff. Inworld estimates foreground voice, not all speakers, and can remove
or retain portions of music/effects or overlapping dialogue. Stereo preservation
requires a separate evaluated method; do not simply discard stereo. Existing
Six Stars ASR must receive the original authorized stream as specified in the
speech contract (isolated speech may be an explicitly evaluated optional input).
Only the replacement mix uses the separation lane.

This worker is **not yet wired to WASAPI**, a virtual audio route, or Six Stars.
The next runtime work is process-loopback capture with timestamps, persistent
local speech adapter, stable translated phrases and the adaptive PCM renderer.
Native loopback is read-only; selective audible suppression needs an authorized
routing endpoint. Until that path is verified, do not mute the original app.
Normal translation and original audio are unchanged.

Model-free protocol fixtures:

```cmd
cd native\desktop-surface\audio
python -m unittest -v test_inworld_worker.py
```

The Windows CI workflow compiles the native/managed components and runs these
fixtures, but live UIA/OCR, GPU throughput, real model streaming, audio routing
and privacy edge cases still require target-device testing. The initial console
watcher is not a finished compositor, full scene-understanding system, or automatic
translation of live desktop speech.

References: [Surface plan](../../design/desktop-surface-experience.md),
[Six Stars speech contract](../../design/desktop-surface-speech.md),
[Inworld upstream](https://github.com/inworld-ai/voice-isolator),
[Microsoft WGC](https://learn.microsoft.com/en-us/windows/apps/develop/media-authoring-processing/screen-capture).

### Browser Experience, dialogue and backups

Reload extension 0.4.6 and choose Experience → Enable visible webpage reading.
Grant Chrome's requested site access once. It uses visible top-level page text,
not hidden DOM, form values, browser history, or background tabs. The host also
checks the live Surface lease and foreground Chromium window. The setting can
be turned off in Experience. Restricted browser pages, incognito, cross-origin
frames and inaccessible or protected content are outside this lane.

Game subtitles still use the native OCR backend. Spoken-only conversations are
not transcribed by this build; that requires the pending process-loopback audio
capture and speech recognition pipeline. Consecutive screen observations from a
single application session are grouped into time-based sections, not inferred
semantic scenes. Exact text repeats retain their individual timestamps and
appear as occurrence counts in the weight details.

Run `launch-surface.cmd --backup` to create a consistent, self-contained
`experience.backup.db`. Surface also makes a rolling backup after one minute
and every 15 minutes if the revision changed. SQLite's online backup API reads
committed WAL content and verifies the copy before publishing. Do not upload a
raw copy of the main DB while capture is running. Default diagnostic output is
written to `surface-diagnostics.txt`; use `--diagnostics` for console output.

Compile private Experience GGUF publishes both `experience.weights.gguf`
(full lossless metadata/weights) and `experience.content.gguf` (observed text
only, with structural screen/session links and exact-repeat relations). Both
files contain their own internally consistent revision. A newer live revision
no longer invalidates a completed snapshot. The content vectors remain
lexical, not trained semantic embeddings. These files and the rolling backup
are private, local artifacts and do not enter Mesh or Axon exchange.

### Scroll-aware captured webpage reader

Click a screen card or individual preview to expand the complete stored text.
Browser screen cards have a separate **Read captured webpage in page order**
reader. The capture lane samples after scrolling settles as well as periodically.
It records document-relative positions (including enclosing scroll offsets)
and stable visible text-node span anchors. The host checks durable first-seen
identities and same-position text hashes before inserting a line, so overlapping
viewports and scrolling back do not add the same observed text repeatedly.
New lines still form a chronological screen group; page reading uses a separate
top-to-bottom order and a stable forward cursor. Repeated text elsewhere on
the page can remain a distinct observation. Browser order is approximate for
virtualized/reflowing pages, complex columns or sticky overlays; positions record
first sight, not a hidden DOM dump. A navigation/reload or new Surface run starts
a new document identity. No attempt is made to reconstruct unobserved text or
historical page positions from old records. Native OCR/UIA continue to retain
separate screen occurrences; their within-screen display is sorted by coordinates
inside each acquisition lane.

### Pause or resume Experience capture

The Tree page and toolbar popup have a separate **Pause Experience capture** /
**Resume Experience capture** button. It controls durable Experience recording:
desktop text and activity, and authorized webpage DOM observations. It does not
change X-post Knowledge capture, Mesh exchange, saved data or live translation.
The setting survives restart.

When live translation is enabled, the same native reader, compositor,
translation socket and translation cache remain running across pause/resume.
Paused content is not submitted to the Experience Tree. Translation can still
read the visible screen transiently in memory. Ordered native epoch boundaries
and the cross-process commit gate reject pre-pause or delayed observations.
Resuming starts a fresh storage generation; quiet OCR retained solely for
presentation is not recorded until a fresh frame is verified. When translation
is not enabled, pausing stops the observation-only native reader.

Ctrl+C fully stops Surface, both acquisition and live translation. To stop all
screen reading, do not rely on the Experience pause button while translation
is enabled.

The same control works without the browser or Roots host:

```cmd
launch-surface.cmd --pause
launch-surface.cmd --status
launch-surface.cmd --resume
```

If the watcher has already stopped, resume only enables the setting; run
`launch-surface.cmd` to start the receiver. The first upgrade requires stopping
the old watcher, rebuilding, and reloading the extension and webpage tabs.
An older watcher is explicitly reported as not supporting pause.


## Live translated desktop presentation (experimental)

Start the ordinary Roots host (`launch.cmd`) for PLaMo and the existing
local gateway. In a second console, run:

```cmd
build-surface.cmd
launch-surface.cmd --capture --translate en
```

Choose any supported two- or three-letter target language. To force software
rendering, add `--software-overlay`. Starting Surface without --translate
keeps observation-only behavior. No other applications are launched.

The existing 8224 local gateway now accepts two independent authenticated
native WebSockets (no browser Origin, no LAN route):

* `/api/surface/v1/text` — RST1 binary request/reply for a visible element.
  44-byte header contains type, element ID, physical pixel bounds, em-size
  in sixteenths of a pixel, foreground/background AARRGGBB, target-language
  length and UTF-8 payload length. Brotli is used per text payload only when
  it saves bytes. Short messages remain uncompressed. Same-language content
  is acknowledged without painting. No screenshot data travels over this lane.
* `/api/surface/v1/audio` — RSA1 binary stream, 36-byte header. Authenticated
  renderer and provider roles pair on the existing gateway. PCM is 48 kHz,
  signed 16-bit little-endian stereo, typically 20 ms. Silence messages have
  only a frame count; translated PCM can carry head/tail silence counts.
  Original and background packet ordinals are source frame offsets; speech
  packets use an element ID and zero-based per-element packet ordinal.
  Reset changes the epoch; a provider echoes it only after its route,
  separator and speech capabilities are actually ready. No secondary
  payload encryption or persistent audio storage.

The text client gets a live membership snapshot from the native watcher only
when elements change. It caches translation by source text for the active
language, prioritizes newly visible items, and rejects stale replies. Native
capture remains authoritative for geometry. A separate frame thread keeps
each active element and DirectWrite layout resident; it coalesces dirty
updates, tries hardware D3D11/Direct2D and falls back to WARP. It does not
redraw an unchanged scene. The first implementation draws the retained scene
into one offscreen target on a dirty frame, then copies it to a click-through
layered window (no GPU readback on unchanged ticks). No injected renderer
or exclusive-fullscreen hook. Windows DWM retains the last committed frame.

Text colors are sampled from the verified unmasked BGRA capture, and font
size is estimated from the text bounds. The renderer preserves that size
when it fits and reduces it only if necessary; native font fallback handles
other scripts. Complex or low-confidence backgrounds, unreadable/protected
surfaces, and unverified geometry are left original. The original font and
occluded background cannot always be reconstructed from pixels. Movement,
focus change, Surface shutdown, stale source and device loss hide invalid presentation.
Pausing Experience recording alone does not hide the live overlay.
Observation-only Tree records remain separate from transient render updates.

### Audio reader and routing boundary

SmartSurfaceAudioReader and SurfaceAudioSession are the reusable continuous
PCM receiver/mixer and socket connection for an explicitly routed application.
The original stream and Inworld background are aligned by source sample
offset only; translated phrases are played in order with adaptive startup
lead, short head/tail/gap silence, and refill on speech starvation. Background
continues during silence. There is no lip synchronization, video delay or
per-phrase player. InworldStereoSeparator wraps the existing pinned local
streaming worker and subtracts its mono estimate from both original stereo
channels, preserving their difference except for clipping; this is an
experimental center-dialogue estimate, not guaranteed stereo separation.

The audio socket, receiver, mixer and separator adapter are implemented
building blocks. **The Windows audio routing/device adapter and actual
Six Stars ASR/TTS provider session are not yet connected.** Do not switch
or mute an application's original playback until an explicit route has
been verified. Ordinary WASAPI process loopback is read-only. The route
owner must restore original audio on failure, pause or disconnect. No new
audio driver, Python packages or model files are installed by this change.

Model-free checks: `dotnet run --project tests/Roots.SurfaceChecks -c Release`;
the desktop CI also builds the native renderer and runs OCR/style fixtures.
Actual Windows graphics, multilingual rendering and hardware timing still
require testing on the target machine.

### Japanese game OCR and display troubleshooting

For Japanese source text translated to English, stop the old watcher, rebuild
both the ordinary host and the Surface receiver, start the host, then run:

```cmd
launch-surface.cmd --capture --translate en --diagnostics --overlay-probe
```

Live visual replacement defaults to the bilingual `jpn+eng` OCR profile for
Japanese/English game text. `--ocr-lang ja` explicitly selects that profile;
`--ocr-lang en` selects English only. An existing `ROOTS_OCR_LANG` environment
setting is respected unless an explicit option overrides it. Observation-only
startup keeps its existing default. The launcher provisions missing requested
Japanese tessdata_fast
4.1.0 files in the local Roots model cache using pinned Git blob hashes;
it reuses installed data when available and never overwrites custom
Tesseract data or updates PLaMo/llama.cpp/CUDA. The preferred OCR backend is
resident Tesseract C API, then Windows OCR using the selected recognition
language, then the installed Tesseract executable via private memory pipes.
The last option is slower and runs only on changed OCR tiles. No screenshot
files are created. Existing Windows language availability is not assumed.
FastText still checks recognized text; kana also identifies Japanese UI labels
when a short string is not reliably identified by FastText.

The optional green ROOTS OVERLAY OK marker is independent of translation and
tests the actual click-through surface. Remove `--overlay-probe` for normal
use. If needed, repeat with `--software-overlay` to compare WARP.

For recordable detector boxes and the live status panel, use
`launch-surface.cmd --capture --translate en --debug`. For translations
without debug boxes, use `--record-overlay`. These explicit modes allow
full-display screenshots and recording of Roots' separate overlay window;
normal translation remains capture-excluded. Keep the source application
foreground and use display capture instead of window-only capture. Roots
still creates no media files and honors all source-window protection checks.
The overlay restores topmost position without activating itself, uses an
8-second maximum scene freshness lease, and still hides promptly on foreground
or geometry invalidation. Stable translated elements survive minor position,
style and OCR whitespace variation. No frame is drawn merely because the clock
ticks.

Read the new diagnostics for the game's PID:

* `OCR backend ...` and recognizer language identify the active engine;
  DLL load/missing export, actual version and initialization errors identify fallback reasons.
* `largest mask ...%` reports the largest protected rectangle; `CJK` counts
  OCR lines containing kana or Han characters, and `styled` counts verified
  renderable text styles. These diagnostics do not contain captured text.
* `overlay N live elements` is the number of verified candidate regions.
* `translated on current screen` counts currently resolved replacements,
  unlike the cumulative translated counter.
* `overlay frame pid ... presented; replies ... painted ... alpha 1;
  committed ... visible 1` means the compositor drew and successfully handed
  a nonempty layered frame to Windows. Layout rejects, geometry rejects and
  presentation errors are distinct. This is not proof a game/display actually
  showed the frame; the marker tests that visually.
* Marker visible but painted 0: inspect OCR language/translation and layout
  counters. Marker absent even with a committed visible frame: investigate
  Windows/game display ordering or presentation compatibility.

No in-game injection or protected-surface bypass is performed. These changes
still require live Windows verification.

### Live game OCR tuning

The primary OCR pass now uses Tesseract confidence where available and
Unicode character/geometry evidence. Numbers (including dates, timers,
currency counters) may remain valid Experience observations but do not
require translation. Decorative symbols, weak OCR fragments and isolated
optical Latin glyphs are rejected before inference. Legitimate short CJK
labels remain eligible with stronger recognition evidence; UI Automation
text is not subject to the optical confidence thresholds. FastText and
PLaMo remain the existing language and translation engines.

A bounded optional native OCR pass magnifies one rotating crop by 1.5x
every three seconds, subject to primary-scan cost. It first checks the
center, then the four surrounding regions. Candidates are deduplicated
against existing OCR; conflicting overlaps do not both become overlays.
The fallback executable and Windows OCR do not get this additional pass.

A missing label can be retained for up to ten seconds across changed
frames only when the new frame's same-position intensity signature
matches the earlier recognition and no newly recognized text or protected
mask conflicts with it. This is not a blanket stale-text timeout.
Geometry jitter and ordering changes no longer discard all translation
work. Actual source switches cancel obsolete requests; same-source
membership changes can finish a request and reuse its cached answer.

The compositor estimates the background from a small verified ring around
tight OCR boxes, favors high-contrast ink and uses medium-weight text.
Where flat, unoccupied pixels to the right are verified, the translated
layout may extend into them while masking only the original glyph box.
Complex backgrounds and insufficient room can still force smaller text
or a rejected overlay. There is no texture inpainting in this version.

Diagnostics include `OCR quality filtered`, `pixel-retained`, and
`detail-recovered`. Model-free confidence and signature checks are
registered in the native CTest suite; actual game recognition and timing
still require a Windows test. Experience pause remains independent.
