# Roots Blink lab

This branch is a first native-browser integration milestone, based on feature/roots-fabric.
It does not yet accelerate arbitrary HTML or attach a CUDA resource to Viz.
The existing Roots Current scorer and continuation runtime are unchanged.

## 1. Chromium checkout (once)

Follow https://chromium.googlesource.com/chromium/src/+/HEAD/docs/windows_build_instructions.md
for the toolchain required by the selected Chromium revision. Current HEAD requires
Visual Studio 2026, C++ desktop workload, ATL/MFC, and its specified Windows SDK.
The checkout needs at least 100 GB free on NTFS; allow additional build space.
Do not disable sandboxing, site isolation, security checks, or certificate validation.

From cmd.exe, with Git installed:

    cd /d U:\
    git clone https://chromium.googlesource.com/chromium/tools/depot_tools.git
    set PATH=U:\depot_tools;%PATH%
    set DEPOT_TOOLS_WIN_TOOLCHAIN=0
    gclient
    mkdir chromium
    cd chromium
    fetch --no-history chromium

If already checked out, skip this section. Record the Chromium revision and
do not change it between A/B builds.

## 2. Build and browse (PowerShell from Roots root)

    git fetch origin
    git switch feature/roots-blink
    .\fabric\blink\build-shell.ps1 -ChromiumSrc U:\chromium\src
    .\fabric\blink\browse.ps1 -ChromiumSrc U:\chromium\src -Url https://en.wikipedia.org/ -Trace

This uses optimized component Content Shell, not full Chrome. It is a minimal
test browser; no Chrome profile, password manager, extensions, or full Chrome UI.
Use its URL bar or pass any HTTP(S) URL at startup. Do not use it as a daily
browser or sign in with sensitive accounts. Close the shell before rebuilding.

prepare.py makes reversible native C++ trace changes in Blink's LocalFrameView
layout and style/layout lifecycle. It checks exact source anchors and fails
closed if upstream changes them. It does not change layout semantics or speed.
Its unit test is:

    python -m unittest discover -s fabric/blink -p test_prepare.py

Use -Stock to remove only these probes and rebuild in the same output directory.
This is an instrumentation control, not an accelerated-versus-stock comparison.
Use -Out out/RootsBlinkStock if separate binaries are needed (more disk/build time).

## 3. Measure actual pages

In another PowerShell, while the target page is visible:

    python -m pip install websocket-client
    python fabric/blink/measure.py --seconds 30 --output wiki.json

The sampler attaches via loopback DevTools to one page. If multiple pages are open,
use --match with a URL substring. It measures requestAnimationFrame callback timing
and deltas of CDP style/layout/script/task counters. It does not measure actual
presented GPU frames. Do not navigate during a sample. Keep window size, site content,
refresh rate, power policy, and cache state equal; repeat at least five times.
Use a separate profile and port for a second shell, but benchmark sequentially.
The remote-debugging endpoint is for local testing only; close the shell when done.
Do not expose the debugging port to other machines.

- Try Wikipedia and a public live dashboard for baseline profiling.
- For deterministic stress testing use the existing Roots Blink Lab HTML page.
- The startup trace (--Trace) captures the first 30 seconds; open the completed
  trace in https://ui.perfetto.dev locally, search for RootsFabric.Layout and
  RootsFabric.StyleAndLayout, plus existing compositor/GPU events.
- Trace overhead can affect timings; use identical trace settings or leave
  tracing off for quantitative comparisons. Live sites are variable, so use
  deterministic replay for speedup claims.

## 4. Native CUDA -> D3D12 proof

Build independently of Chromium in a CUDA-compatible MSVC environment:

    cmake -S fabric/blink/interop -B build/blink-interop -DCMAKE_CUDA_ARCHITECTURES=120
    cmake --build build/blink-interop --config Release
    .\build\blink-interop\Release\roots-blink-interop.exe 120

Architecture 120 targets RTX 5080; change for other GPUs. CUDA device 0 is
matched to its DXGI adapter by LUID; CUDA_VISIBLE_DEVICES can select the device.
Three committed shared D3D12 buffers and shared fences are imported into CUDA.
A CUDA kernel writes one million uint32 records per submission. D3D12 consumes
each buffer via GPU-side fence wait and copies it to a readback resource for
validation. Slot reuse has a bounded host wait; no per-record CPU processing,
and no CPU readback/re-upload between the producer and D3D12 consumer.
The final contents of every used slot are checked. Expect mismatches=0.
Timing includes GPU copies to verification buffers; this is not FPS or a
compositor benchmark. No Windows CUDA/D3D12 run has been performed here.

## 5. Next native integration gates

1. Publish a shared RGBA texture from CUDA, with format, adapter, dimensions,
   generation and explicit producer/consumer fences. Compare against a staged
   CPU readback/upload baseline. Release resources on device loss.
2. Add a browser-owned capability broker limited to an explicitly enabled test
   origin. It must validate handles, formats, sizes, adapter and ownership;
   never hand arbitrary handles or device addresses to page JavaScript.
3. Import the texture into the GPU process as a supported SharedImage backing.
   Use Chromium access representations and its synchronization contract,
   including translation of external fences into valid SyncTokens.
4. Expose an opt-in surface to Blink; use the existing canvas/compositor
   transferable-resource path, including release callbacks. Retain normal
   DOM layout, clipping, input, and accessibility.
5. Produce actual page screenshots and trace presentation feedback. Require
   visual parity, no stale generations, no illegal reuse, no deadlocks, and
   fallback on unsupported devices before optimizing document regions.
6. Compile constrained reactive geometry and layout only after conformance
   tests; ordinary sites keep the standard path unless eligibility is proven.

The long-term target is not merely an accelerated canvas: it is reactive,
GPU-resident page regions with Blink-compatible semantics. No speedup for
ordinary sites is claimed by this initial branch.

## 6. Native visible surface

The same CMake build includes roots-blink-surface.exe. Launch:

    .\build\blink-interop\Release\roots-blink-surface.exe

CUDA writes an animated 1280x720 RGBA texture. Each of three shared textures
has a D3D12 fence and matching swap-chain backbuffer. D3D12 waits on the
producer fence, copies the GPU texture into the backbuffer and presents with
vsync. There is no CPU pixel generation, readback or upload in this path.
There is one GPU texture copy and a bounded host wait on slot reuse.
The console reports successful non-occluded Present calls/sec, not measured
display refresh or presentation feedback. Close the window to stop.
This proves the intended resource handoff outside Chromium; the executable
has not been compiled or validated on Windows here. The browser still does
not import these textures.

## 7. Launch-controlled native renderer baseline (existing Chromium build)

Use the output directory you already compiled. Do not reconfigure GN or
clean it. Close Content Shell before rebuilding.

    cd U:\roots
    git fetch origin
    git switch feature/roots-blink
    git pull --ff-only
    python fabric/blink/direct-render.py U:\chromium\src
    cd U:\chromium\src
    autoninja -C out/RootsMini content_shell

The patch modifies only ShellMainDelegate and the GPU raster buffer provider,
preserving all existing changes elsewhere. It fails before writes if anchors
are missing. Remove it with direct-render.py <src> --remove.

    .\out\RootsMini\content_shell.exe --remote-debugging-port=9225 https://en.wikipedia.org/
    .\out\RootsMini\content_shell.exe --roots-render=gpu --remote-debugging-port=9225 https://en.wikipedia.org/
    .\out\RootsMini\content_shell.exe --roots-render=graphite --remote-debugging-port=9225 https://en.wikipedia.org/

Run one at a time. No flag leaves stock backend selection. gpu requests
Chromium GPU raster; graphite also requests Skia Graphite. Driver/device
support and explicit disable switches still take precedence. These are
existing Chromium backends, NOT the Roots CUDA renderer. GPU raster may
already be enabled by default. To try Graphite before rebuilding, use
--enable-gpu-rasterization --enable-skia-graphite directly.

From Roots in another terminal:

    python -m pip install websocket-client
    python fabric/blink/gpu-info.py --output gpu-info.json
    python fabric/blink/measure.py --seconds 30 --output page.json

Verify featureStatus and auxAttributes; do not assume a requested backend
was selected. Add --trace-startup=cc,gpu,viz,blink --trace-startup-duration=30
--trace-startup-format=json --trace-startup-file=U:\roots-render-trace.json
to see RootsRender.GpuTilePlayback (CPU submission, not completed GPU work).
The native GPU raster hook is instrumentation only. Existing Chromium raster
writes into shared compositor textures, but no custom CUDA texture is imported
by this patch. No acceleration claim is made.

The optional regions.py experiment is independent and should not be applied
for this renderer-only comparison. It adds an opt-in UA CSS policy; the
regions-lab.html compares it against stock and equivalent authored CSS.
The CUDA/D3D12 import into Chromium GPU service, external fence ownership,
and native Viz integration remain the actual Fabric renderer work.


## 8. Experimental Fabric paint compiler (real raster interception)

This is the first actual optimized native page rendering path. It is deliberately
limited to consecutive, adjacent, opaque, non-antialiased, integral SDR rectangles
with the same color, simple fill paint, rectangular clip and integral translation.
It fuses at most 128 compatible input operations into one rectangle on the
existing Skia tile surface. Every incompatible operation flushes the pending
rectangle and executes unchanged. Existing validation and SharedImage ownership
remain in place. No alternate CUDA backend, arbitrary CSS acceleration, GPU-resident
document, or cross-frame numerical cache is implemented by this path.

Close Content Shell. From Roots:

    git fetch origin
    git switch feature/roots-blink
    git pull --ff-only
    python -m unittest discover -s fabric/blink -p test_install_fabric.py
    python fabric/blink/install-fabric.py U:\chromium\src --check
    python fabric/blink/install-fabric.py U:\chromium\src

The installer checks exact anchors in the shell delegate, GPU process host and
raster decoder. It stops before writing if incompatible, and preserves unrelated
edits. The header is copied into the GPU service source directory. It works
independently of the earlier direct-render.py and regions.py scripts.

    cd U:\chromium\src
    autoninja -C out/RootsMini content_shell

Do not clean or regenerate GN just for this change. Run one browser at a time.
Compare with the same GPU rasterization backend:

    .\out\RootsMini\content_shell.exe --enable-gpu-rasterization https://en.wikipedia.org/
    .\out\RootsMini\content_shell.exe --roots-render=fabric https://en.wikipedia.org/

The switch is passed to the GPU subprocess. GPU raster must actually be active.
For a deterministic test in a separate terminal:

    cd U:\roots
    python -m http.server 8765 --bind 127.0.0.1 --directory fabric/blink

Launch either mode with http://127.0.0.1:8765/raster-lab.html . The default frame
is static and deterministic; use it for screenshot comparison before starting
the animated workload. In Fabric mode, launch with tracing:

    .\out\RootsMini\content_shell.exe --roots-render=fabric --trace-startup=gpu,cc,viz --trace-startup-duration=30 --trace-startup-format=json --trace-startup-file=U:\fabric-raster.json http://127.0.0.1:8765/raster-lab.html

Close after trace completion and run from Roots:

    python fabric/blink/fabric-trace.py U:\fabric-raster.json

FusedRects trace counts indicate whether any draw runs were actually fused.
Zero means the paint stream did not qualify (or the selected backend did not
use the instrumented decoder); no optimization benefit should be inferred.
Check visual parity first, including zoom, fractional geometry, filters, and
HDR. Measure frame timings with traces disabled in both modes. The workload
is ordinary HTML; the browser may already merge/cull these operations before
they reach the decoder, so the lab is not a guaranteed fusion hit.
Only the Python patch roundtrip is covered by the supplied unit test; the
Windows build, actual draw correctness and performance still require validation.

Remove only this experiment:

    python fabric/blink/install-fabric.py U:\chromium\src --remove

Then rebuild the same out/RootsMini target. The CUDA/D3D12 standalone proof
remains separate. A native CUDA renderer requires supported SharedImage access
and external synchronization before it can replace eligible GPU drawing safely.
