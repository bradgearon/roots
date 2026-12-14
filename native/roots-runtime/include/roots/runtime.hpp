#pragma once
#include "roots/compiler.hpp"
#include "roots/planner.hpp"
#include "roots/mixed.hpp"
#include "roots/compression.hpp"
namespace roots::runtime {
// Stateless facade. Existing owners retain memory/device lifetimes.
// No private heap, loader, pointer registry or independent GPU cache.
class Runtime {
    Compiler compiler_;
    Compression compression_;
    Planner planner_;
public:
    const Planner& planner() const noexcept {return planner_;}
    const Compiler& compiler() const noexcept {return compiler_;}
    const Compression& compression() const noexcept {return compression_;}
    compressed_isa::dyadic execute(compressed_isa::dot_instruction instruction,
            rct::View weights,rct::View activations) const {
        return compressed_isa::execute(instruction,weights,activations);
    }
    compressed_isa::page_image execute(compressed_isa::pack instruction,
            const std::vector<rcp::word>& source) const {
        return compressed_isa::execute(instruction,source);
    }
    std::vector<rcp::word> execute(compressed_isa::unpack instruction,
            const compressed_isa::page_image& source) const {
        return compressed_isa::execute(instruction,source);
    }
    isa::execution_stats execute_reference(const CompiledProgram& program,
            const std::vector<isa::host_binding>& bindings) const {
        return isa::execute_reference(program.assembly(),bindings,program.options().fuse);
    }
};
}
