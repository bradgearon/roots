# Roots C++ runtime facade (milestone 1)

The existing typed tensor assembly is the baseline. No replacement graph ISA,
allocator, loader, GPU cache, or wire format is introduced. The public include
is `<roots/roots.hpp>`; CMake target is `Roots::Runtime`. The implementation
is a C++20 library, while existing native targets retain their language level.

## Build and test

    cmake -S native/roots-runtime -B build/roots-runtime
    cmake --build build/roots-runtime --config Release
    ctest --test-dir build/roots-runtime -C Release --output-on-failure

The existing memory-fabric build also exposes the library and contract test.

## Public contract

- assembly.hpp: builder for the existing tensor::view/instruction/program,
  plus typed local compressed PACK, UNPACK and DOT extensions.
- compiler.hpp: immutable compiled program, validated pass plan, AOT inventory.
- compression.hpp: bounded actual RCP roundtrip + measured-cost admission;
  RCT bitplane candidates with exact-by-default reconstruction and explicit
  packed-consumer capability.
- runtime.hpp: synchronous reference execution using existing host bindings.
- cuda.hpp: opt-in adapter for the existing CUDA executor, fabric and module
  cache. The calling owner supplies existing device allocations and options.

```cpp
#include <roots/roots.hpp>
namespace rt=roots::runtime;
rt::Runtime runtime;
rt::ProgramBuilder builder;
auto x=builder.bind({{1,0,16},rt::isa::dtype::f32,1,{4,0,0,0}});
auto y=builder.bind({{2,0,16},rt::isa::dtype::f32,1,{4,0,0,0}});
builder.emit({rt::isa::op::scale,y,x,rt::isa::none,2});
auto compiled=runtime.compiler().compile(builder.build());
runtime.compiler().emit_aot(compiled,"trusted-ptx");
```

Use the existing compile-tensor-aot.py / ptxas pipeline and
ROOTS_TENSOR_AOT_DIR for CUBIN publication. The AOT emitter itself emits PTX
only. JIT/hybrid use the existing CUDA executor's trusted generated sources,
exact-source module loading and cache. The CUDA adapter accepts explicit
AOT-only and JIT-only module policies on the existing executor. Reference execution currently
revalidates through the existing interpreter rather than executing the saved
pass plan directly. Never retain pointers from owner callbacks.

RCT block selection returns candidates, not model-level admission. It does
not change GGUF, create model archives, or register new GPU opcodes. The
existing RCT bitplane contract requires compatible packed activations for
dot execution. RCP is lossless u32 page packing, not arbitrary byte storage;
sizes account for the existing image directory but not an external archive.
Speed mode requires supplied measured route costs and uses a serial estimate.
No candidate may mutate the original.

## Next integration increments

1. Extend the local RCP PACK/UNPACK and RCT DOT contracts to owner-bound
   compressed tensor views, RAX operations and RCP ingress, lowering to the
   existing implementation rather than reimplementing packed arithmetic.
2. Bind existing RootsMap, adaptive-device-plan, shared storage and residency
   owner to a global plan, including memory reservations and completion gates.
3. Import GGUF tensor descriptors and rank candidates using measured device
   costs; retain original weights until held-out quality is accepted.
4. Integrate existing Spark, Devstral, Gemma and audio hosts using this API;
   validate matched-quality end-to-end performance before automatic promotion.
5. Add persistent artifact identities, transactional publication, bounded
   hot JIT tuning, and then the stable C ABI / managed bindings.

No new remote executable payloads, unrestricted native pointers or approximate
execution defaults are enabled by this milestone.

## Native CLI and owner planning

Build target roots-runtime-cli. Commands are info, assembly [--aot-dir DIR],
rcp-probe FILE --capacity (or measured --bandwidth-mb-s N --decode-us N),
and rct-probe FILE [--allow-error N]. The probes are bounded little-endian
u32/f32 files, never whole model conversion. MB/s here is decimal bytes/us.
Existing roots compile/optimize/treemap/run remain the model planner.

Planner exposes the existing tensor subgraph hazard analyzer, wave ordering,
adaptive device choice and owner-scoped execution. It also delegates resident
execution to the existing tiered owner. Wave scheduling does not promise
concurrency; packed operations are not yet nodes in the tensor subgraph.
No new allocation registry or speculative retry is introduced.

## Mixed assembly (owner-scoped)

mixed.hpp supports typed RootsMap reads, RCP page unpack, explicit Fabric
transfer, packed RCT dot and existing tensor programs in one range hazard
graph. The same dependency builder is shared with tensor subgraphs.
Bindings map logical objects to live Fabric registrations; overlapping
aliases across logical IDs are rejected. All ranges and permissions are
checked before dispatch. Readers remain caller-owned and immutable.
Reference compressed operations explicitly require RAM and bounded scratch.
The RCT result is two native int64 words, not a portable file ABI.
Tensor dispatch uses an explicitly qualified provider; cuda.hpp includes a
thin adapter over the existing CUDA executor and its RAX options, not a new
RAX implementation. No GPU route is presumed qualified. Execution is
synchronous inside the owner's exclusive job, serial by ready wave; failure
aborts without retry and the caller must not publish partial results.
No full-model integration, remote ISA, implicit decompression, or async
overlap claims. The mixed contract test uses real RootsMap and RAM providers.

Runtime::compile_mixed / execute_mixed / emit_mixed_aot expose the mixed
program through the facade. MappedRamProvider is an explicit mapped CPU
reference adapter; the caller must supply real RAM allocations that support
direct_host_destination. AOT collects existing tensor PTX modules, not
storage or RCT/RCP binaries. One bounded RootsMap pipeline is reused per
submission; no new persistent storage owner is constructed.

Run `roots runtime mixed` (or the native CLI directly) for a no-file
reference demonstration of RCP unpack -> Fabric move -> tensor execution
alongside independent RCT dot. Add --aot-dir DIR for the existing tensor
module inventory. The separate mixed contract test exercises actual
RootsMap ingress and alias/permission preflight. Neither is a GPU benchmark.

## LLM intent and weight-group movement

The bounded intent language compiles through the existing mixed ISA:

    ensure weightA
    run modelA.group1 input weightA hidden
    ensure weightB
    run modelB.group2 hidden weightB output

The trusted host supplies the named buffers, stage templates, semantic
interface IDs, immutable weight-generation IDs, qualified link costs and
authenticated peer leases. The LLM cannot supply a URL, native pointer,
arbitrary code, model file path or lease. `move source destination` copies
an identical contract; `fetch remote destination` pulls a whole immutable
weight group into owned RAM via the existing RM protocol. `ensure` reuses
an initialized destination or chooses the lowest estimated qualified local
or peer copy route. It does not discover or reserve remote devices.
`run` accepts only registered pure three-port tensor stages, on one endpoint,
with explicit matching activation contracts, immutable weight inputs and
fully initialized output. Arbitrary hidden states from different models
are not assumed compatible; adapters need separately qualified contracts.

Runtime::compile_intent lowers to mixed::Program; execute_mixed accepts
trusted PeerSource sessions. Network transfer is bounded, windowed, staged
and completion-gated; it is not physical peer DMA. The caller owns session
authentication, generation/content attestation, revocation and deadlines.
No network exposure, arbitrary remote execution, live Axon transport
binding, implicit GPU promotion, or whole-model orchestration is enabled.
The contract test uses an in-process authenticated RM service and two
registered toy stages, not real models or a physical network.

## Tiered methods (ReadyToRun / JIT design)

TieredMethod and TieredProvider select among trusted implementations of the
same exact tensor program, generation, endpoint signature and numerical
interface. Reference/prepared/AOT can start cold; hot JIT becomes eligible
after successful calls and only wins if measured steady costs plus setup
amortize over the expected reuse horizon. AOT mode admits only already ready
native-AOT providers; those providers must enforce no-JIT themselves.
Existing CUDA hybrid mode is not strict AOT. A failed dispatch is never
retried; only successful completion updates counters and readiness.
This is a policy/controller over existing backends, not a new code emitter,
.NET CLR dependency, persistent PGO store or actual hardware qualification.
The tests exercise real RAM operations with simulated native tier labels.

Peer weight placement may use an explicit preallocated RAM ingress buffer
and then Fabric Move to a GPU endpoint. Only catalog-declared peer_ingress
buffers are considered for RM pulls; the executor verifies actual RAM.
This is bounded two-hop placement using supplied costs, not a global
network discovery or reservation algorithm.

### CUDA module policies

The existing tensor_module_loader and cuda_executor accept a fixed
module_load_policy (hybrid, aot_only, jit_only). Hybrid preserves existing
behavior. AOT-only rejects a missing exact-source CUBIN for the current SM,
including missing generic interpreter/reduction modules; no PTX fallback.
JIT-only ignores the AOT directory. The public execute_cuda facade rejects
mismatched strict compilation/executor modes. MixedCudaProvider can select
the existing compiled route explicitly for hot JIT specialization. Cache
entries cannot cross policies because each executor owns its existing cache.
This policy covers modules loaded by tensor_module_loader, not externally
linked RAX/cuBLAS libraries or driver internals. Hardware validation and
complete native artifact inventories remain required.

Run `roots runtime intent-demo` or `roots runtime intent-demo --file FILE`
to execute a bounded intent program against the explicit two-stage fixture
catalog. The demo uses synthetic weights, actual RAM providers and the
existing memory RPC service in-process; it has no external network or model
dependencies. A scalar port is an explicit 4-byte interface; its actual
dtype and semantics remain part of the trusted contract. The language
cannot create new stage templates, arbitrary commands, or files.

## Intent methods and automatic stage binding

    method chain src dst
    invoke modelA.group1 src hidden
    invoke modelB.group2 hidden dst
    end
    call chain input output
    publish output

prepare_intent expands bounded, nonrecursive methods, selects a qualified
weight group replica on the output endpoint for each invoke, and lowers to
mixed assembly. Activation movement is explicit. publish selects final
output observations; it does not export them to a peer or make them public.
The prepared program is immutable, with aggregate tensor-work, transfer-byte
and node budgets; execute_intent verifies the actual binding endpoint,
extent and access flags against the catalog before execution. Host remains
responsible for actual content identity and initialized state. describe
exposes a line-oriented catalog for an LLM without native pointers or leases.
Methods expand to existing assembly, not independent native code bodies.

Weight groups can also be supplied as trusted Storage catalog entries
(RootsMap reader index and logical offset). ensure/invoke compare
qualified local resident, peer and RootsMap costs, including preallocated
RAM ingress + Fabric transfer. load explicitly selects a storage source.
The same RAM ingress flag applies to both storage and remote reads; it
does not authorize either source. execute_intent receives owner readers
and authenticated peer sessions separately. Route search is bounded.

CLI demo now uses the reusable chain method by default.
`roots runtime intent-catalog` prints its authorized synthetic catalog;
`roots runtime intent-demo --plan` compiles without allocating weights or
opening a peer session. `--file FILE` accepts a method source, and
`--aot-dir DIR` emits the existing tensor PTX inventory (not native
binaries). The intent contract executes the same method against a real
RootsMap fixture at a nonzero offset as well as in-process authenticated RPC.
The existing private REP/2 DesktopMemoryRpcChannel supports ordered window
exchange; binding a live negotiated channel to PeerSource is still host
integration work, not a new public wire operation.

Mixed dispatch and intent compilation live in native library translation units. Explicit variant dispatch replaces generic std::visit lambdas to avoid the MSVC 14.52 C1001 failure observed in mixed.hpp; no global optimization downgrade or change to the instruction set.
