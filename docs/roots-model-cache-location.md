# Model-local RAX cache locations (Windows native host)

Programming Lotus defaults to R:\models\llm\Laguna-XS-2.1-Q4_K_M.gguf.rootsmap.
An explicit ROOTS_LAGUNA_MODEL still selects a different GGUF or RootsMap.

Each input owns a separate configuration path: append .conf to the full input
filename (do not replace the extension). The native host reads it before
model/operation-owner initialization, regardless of whether the host was
started by roots run or the desktop pipe.

Example Laguna-XS-2.1-Q4_K_M.gguf.rootsmap.conf:

    version=1
    source_kind=rootsmap
    cache_dir=R:\RaxModelCache

The corresponding raw GGUF config is Laguna-XS-2.1-Q4_K_M.gguf.conf with
source_kind=gguf. Relative cache_dir values are relative to the config folder.
cache_dir=0 disables persistence. An explicitly inherited ROOTS_RAX_PERSIST_DIR
or ROOTS_RAX_PERSIST_ARCHIVE takes precedence for that process only. A missing
config is created with the existing default %LOCALAPPDATA%\Roots\RaxModelCache\v1
so existing archives are not moved, deleted or silently replaced. A read-only
model directory retains the original default. The first-use default is not a
request to copy archives to the model drive; choose another directory explicitly
only if you intend to use its caches.

The cache directory is a location, not an assertion of numerical compatibility.
Raw files use immutable file-handle identity; RootsMaps use the shard storage
generation to locate the existing operation-owner reference. The original
full-content/numerical identity and exact archive validation are retained.
Identical logical model bytes can legitimately share a compatible numerical
archive. Different weights or incompatible owners must not be substituted.
The native log prints source_kind, configuration path, selected cache root,
owner_ref and exact archive path. Archive admission failure now prints the
selected archive, available RAM after reservation, and explicit budget.

No change to attention, numerical execution, automatic RAM sizing, or the
archive record format is required.

Inspect (and if absent initialize) the model-local configuration without loading any model weights or allocating CUDA memory:

    roots-rax-host.exe --check-cache-config R:\models\llm\Laguna-XS-2.1-Q4_K_M.gguf.rootsmap

The raw HTTP transport also leaves the default cache location to the native host. Explicit settings still override the sidecar. The existing archive owner is resolved only during actual model startup, not by this lightweight config check.
