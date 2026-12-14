#pragma once
#include "roots/compiler.hpp"
#include "roots/compression.hpp"
namespace roots::runtime {
// Stateless facade. Existing owners retain memory/device lifetimes.
// No private heap, loader, pointer registry or independent GPU cache.
class Runtime {
    Compiler compiler_;
    Compression compression_;
public:
    const Compiler& compiler() const noexcept {return compiler_;}
    const Compression& compression() const noexcept {return compression_;}
    isa::execution_stats execute_reference(const CompiledProgram& program,
            const std::vector<isa::host_binding>& bindings) const {
        return isa::execute_reference(program.assembly(),bindings,program.options().fuse);
    }
};
}
