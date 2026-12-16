#pragma once
#include "roots/compiler.hpp"
#include "tensor-subgraph.h"
#include "rootsmap-reader.h"
#include "memory-rpc.h"
#include <bit>
#include <optional>
#include <variant>
namespace roots::runtime::mixed {
namespace mem=roots::memory;
namespace c=mem::compute;
using c::range;using c::operand;using c::access;
// All ranges refer to existing owner registrations through a local binding
// table. No pointers, GPU code, or remote addresses are serialized.
struct Read {size_t reader;uint64_t offset;range destination;};
struct Move {range source,destination;};
// An index into trusted caller-owned authenticated RM sessions, not a
// network address or lease supplied by assembly text. Whole immutable object.
struct PeerRead {size_t peer;range destination;};
struct PeerSource {uint64_t lease;uint64_t bytes;mem::rpc::window_exchange exchange;
    uint64_t chunk=mem::rpc::max_chunk;size_t width=8;};

// In-process RCP image components in existing owner RAM. Descriptors are
// base,width pairs of u32; offsets and payload are native u32 arrays.
// A constant-only image has no payload range.
struct Unpack {
    uint32_t words;
    compressed_isa::unpack instruction;
    range descriptors,offsets;
    std::optional<range> payload;
    range destination;
};
// RCT descriptors are immutable instruction metadata. Payloads use native
// u64 words. Output is two int64 words (coefficient, exponent).
struct Dot {
    compressed_isa::dot_instruction instruction;
    roots::rct::Desc weight_desc,activation_desc;
    range weights,activations,destination;
};
struct Tensor {isa::program program;bool fuse=true;};
using Operation=std::variant<Read,Move,Unpack,Dot,Tensor,PeerRead>;
using Program=std::vector<Operation>;
struct Binding {uint64_t object;mem::address base;uint64_t extent;bool writable;};
struct Plan {isa::subgraph dependencies;};
struct Stats {size_t completed=0;uint64_t read_bytes=0,moved_bytes=0,peer_bytes=0;};
std::vector<operand> accesses(const Operation& operation);
Plan compile(const Program& program);
// Trusted, owner-bound device adapter (e.g. existing CUDA/RAX executor).
// Supports must be side-effect free; execute must retire even on failure.
struct TensorProvider {
    virtual ~TensorProvider()=default;
    virtual bool supports(const Tensor&,const std::vector<Binding>&) const=0;
    virtual void execute(mem::fabric&,const Tensor&,const std::vector<Binding>&)=0;
};
// Explicit mapped RAM reference route, no automatic device readback.
class MappedRamProvider final:public TensorProvider {
public:
    bool supports(const Tensor&,const std::vector<Binding>& b)const override;
    void execute(mem::fabric& f,const Tensor& t,const std::vector<Binding>& b)override;
};
const Binding& binding(const std::vector<Binding>& b,uint64_t id);
mem::address locate(const std::vector<Binding>& b,range r);
bool same_registration(const mem::address& a,const mem::address& b);
std::vector<Binding> tensor_bindings(const Tensor& t,const std::vector<Binding>& all);
// Synchronous owner-scoped execution; abort on failure without publication.
Stats execute(mem::fabric& f,const Program& program,const std::vector<Binding>& bindings,
        const std::vector<std::shared_ptr<mem::rootsmap_reader>>& readers={},TensorProvider* provider=nullptr,
        const std::vector<PeerSource>& peers={});
}
