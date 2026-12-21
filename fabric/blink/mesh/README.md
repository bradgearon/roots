# Fabric document warp mesh

This is a new independent document-side mesh, not the existing RAX attention mesh.
The checked Roots paged computational tensor API is for compiled tensor execution,
not CSS geometry. These points have their own ABI until a common execution contract
is established. No RAX model or CUDA runtime is required for this WebGPU proof.

## Services and ownership

- Invalidation: observe actual DOM attribute and child-list changes, coalesce by
  node identity, publish a topology change when children are inserted, removed or
  reordered. Native Blink hooks separately trace admitted style dirty nodes and
  layout/compositor handoffs. They do not currently feed the WebGPU proof.
- Layout: restricted single-column block flow, integer pixel heights, no margins,
  gaps, intrinsic text, transforms or nested flow. Fenwick prefix dependencies
  encode y(i) = sum of heights before i. A height change updates O(log n) entries.
- Scene: document-local stable node identity (WeakMap), slot map, generation, and
  packed GPU record [height, RGB, ID, generation]. Reordering changes slots not IDs.
  Four corners of each box are implicit warp points derived from its top/bottom
  and the viewport width. These are geometry anchors, not CUDA hardware warps.
- Render: persistent WebGPU storage buffers; a compute dispatch applies one
  coalesced 20-byte packet per changed node [slot, height, color, signed delta,
  generation] and updates the shared prefix tree with atomic adds. Instanced
  vertex shader resolves each row's coordinates from the tree. No per-dependent
  element position upload. GPU queue ordering makes compute visible to the draw.
  There is an explicit on-demand GPU readback check against the CPU reference.

## Launch (existing content_shell build or Chrome)

From Roots:

    python -m http.server 8765 --bind 127.0.0.1 --directory fabric/blink

Open http://127.0.0.1:8765/mesh-lab.html in a WebGPU-capable browser. No rebuild
is needed for this independent lab. In Content Shell use:

    U:\chromium\src\out\RootsMini\content_shell.exe http://127.0.0.1:8765/mesh-lab.html

Grow the first box by 120 px; all following geometry shifts. Compare both panels.
Verify GPU state should report mismatches=0. Insert/remove/reorder deliberately
rebuilds topology; ordinary height/color changes do not. Enable the streaming
workload, which performs ordinary JavaScript style writes. Select DOM only or
Mesh only, or launch with ?mode=dom&run=1 or ?mode=gpu&run=1. The mesh-only mode
hides the DOM source and draws the equivalent restricted boxes. DOM only pauses
mesh processing. Compare sequentially at the same viewport size and refresh rate.
Callback rates and queue submission counts are not actual presented frame rates.
Readback is a diagnostic, not part of the normal rendering loop. The lab uses
full-width solid boxes, no general CSS or text. It draws all instances, even
those outside the viewport; clipping happens in the GPU. It does not yet use
subgroup/warp shuffle or native DMA. Unsupported source geometry/device failure
falls back to DOM. Arbitrary external CSS or author script changes are not
generally supported by this authored experiment.

Reference tests (Node.js):

    node fabric/blink/mesh/mesh-test.mjs

## Native observation hooks (separate from the WebGPU lab)

    python fabric/blink/install-mesh.py U:\chromium\src --check
    python fabric/blink/install-mesh.py U:\chromium\src
    cd U:\chromium\src
    autoninja -C out/RootsMini content_shell

Run on any site:

    .\out\RootsMini\content_shell.exe --roots-mesh --trace-startup=blink,cc,viz,gpu --trace-startup-duration=30 --trace-startup-format=json --trace-startup-file=U:\mesh-trace.json https://en.wikipedia.org/

After tracing completes, from Roots:

    python fabric/blink/mesh-trace.py U:\mesh-trace.json

The native flag is propagated to renderer processes; --roots-render=fabric also
activates these hooks. Trace records numeric DOM IDs and observed DOM parent
edges, scoped by renderer process/document. No document text or GPU handles are
added by these hooks. This is not a complete dependency graph: CSS inheritance,
selectors, flat tree, anonymous boxes, fragmentation, containing blocks and
compositor-only changes need additional tracking. IDs are not persistent across
navigation or process lifetime. Native Blink layout and paint are unchanged.
Uninstall with install-mesh.py <src> --remove and rebuild. Installer validates
anchors before writing. The user's exact Chromium checkout and GPU were not
available here for compilation or execution.

## Native execution gates

1. A per-document owned registry with stable ID + fragment ID + topology epoch
   and bounded dirty queues. Retire on detach/navigation, no raw pointers in
   packets, full rebuild on overflow, never mix origins/documents.
2. Consume Blink layout and paint property-tree results first in shadow mode;
   compare equivalent positions, clipping, hit testing and geometry reads.
   Learn eligibility from verified constraints, not a guess based on DOM tags.
3. Promote independent block-flow regions only after exact geometry parity;
   maintain a synchronous materialization barrier for geometry queries and
   accessibility, and invalidate on CSS/viewport/font/resource changes.
4. Transfer ownership to Chromium's compositor via native shared resources
   and fences, retain normal fallback for unsupported effects/layout. Do not
   disable sandbox or origin isolation. Only then measure actual native speedup.
