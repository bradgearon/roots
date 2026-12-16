# Independent Vulkan shader archive (Windows Release)

Roots uses the pinned llama.cpp shader generator and every upstream
compute shader. This does not remove inference functionality or reduce
quantization support. It removes shader generation and compilation of
the large generated C++ arrays from the ordinary engine build.

Normal build:

    .\build-poetic-quest.cmd

Build only shaders (without compiling the engine):

    .\build-poetic-quest.cmd -ShadersOnly

The standalone CMake project is also directly usable:

    cmake -S native/vulkan-shaders -B build/roots-vulkan-shaders -DLLAMA_SOURCE=<pinned-source>
    cmake --build build/roots-vulkan-shaders --config Release --target roots-vulkan-shaders

The first build creates a static library, declaration header, feature
manifest and completion marker. The cache key hashes all upstream
shader inputs (including includes, feature tests and the generator),
the glslc executable, shared key rules, target/compiler ABI and shader
debug setting. A hit neither runs feature probes nor compiles shaders.
Normal engine CMake configuration verifies the key and consumes the
archive through the patched ggml-vulkan target. It does not register
the original ExternalProject or shader custom commands on this path.

The default independent build folder is the engine build folder plus
"-shaders", with a persistent cache subfolder. Override -ShaderBuild
and/or -ShaderCacheRoot if needed. The cache is independent of model
weights and of changes to the NVMe loader. Generated shader sources,
objects and SPIR-V intermediates stay in the standalone build tree;
only the static archive, header and feature manifest are consumed by
the engine. The first new cache build is not skipped: older in-tree
shader outputs lack the new cache provenance.

Use -UpstreamVulkanShaders for the original build behavior (including
other configurations or toolchains). The integrated path is restricted
to native Windows Release with the default dynamic CRT. The user-facing
engine DLL still contains its shaders and requires no separate archive
or shader compiler at runtime. Do not share a standalone CMake build
directory between concurrent builds; cache publication is locked.

The cache key is content-based, not a complete supply-chain attestation:
use a trusted SDK/compiler and source checkout. A failed or stale cache
is rejected instead of silently reusing incompatible shaders.
