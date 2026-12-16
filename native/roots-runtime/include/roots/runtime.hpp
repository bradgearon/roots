#pragma once
#include "roots/compiler.hpp"
#include "roots/planner.hpp"
#include "roots/mixed.hpp"
#include "roots/language.hpp"
#include "roots/methods.hpp"
#include "roots/tiering.hpp"
#include "roots/compression.hpp"
namespace roots::runtime {
// Stateless facade. Existing owners retain memory/device lifetimes.
// No private heap, loader, pointer registry or independent GPU cache.
class Runtime {
    Compiler compiler_;
    Compression compression_;
    Planner planner_;
public:
    language::Result compile_intent(std::string_view text,const language::Catalog& catalog) const {return language::compile(language::lower_methods(text),catalog);}
    language::PreparedIntent prepare_intent(std::string_view text,language::Catalog catalog,language::Limits limits={}) const {
        return language::prepare(text,std::move(catalog),limits);
    }
    language::Invocation execute_intent(roots::memory::fabric& owner,const language::PreparedIntent& method,
            const std::vector<mixed::Binding>& bindings,mixed::TensorProvider* provider,
            const std::vector<mixed::PeerSource>& peers={},
            const std::vector<std::shared_ptr<roots::memory::rootsmap_reader>>& readers={}) const {
        return language::execute(owner,method,bindings,provider,peers,readers);
    }
    mixed::Plan compile_mixed(const mixed::Program& program) const {return mixed::compile(program);}
    mixed::Stats execute_mixed(roots::memory::fabric& owner,const mixed::Program& program,
            const std::vector<mixed::Binding>& bindings,
            const std::vector<std::shared_ptr<roots::memory::rootsmap_reader>>& readers={},
            mixed::TensorProvider* provider=nullptr,const std::vector<mixed::PeerSource>& peers={}) const {
        return mixed::execute(owner,program,bindings,readers,provider,peers);
    }
    // Emits existing trusted PTX inventory for all tensor nodes, not native
    // compressed kernels or storage instructions.
    void emit_mixed_aot(const mixed::Program& program,const std::filesystem::path& directory) const;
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
