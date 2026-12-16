#pragma once
#include "roots/assembly.hpp"
#include <filesystem>
#include <utility>
namespace roots::runtime {
// AOT/JIT are preparation timing policies, not separate instruction sets.
enum class CompilationMode { reference, aot, jit, hybrid };
struct CompileOptions {
    CompilationMode mode=CompilationMode::hybrid;
    bool fuse=true;
};
class CompiledProgram {
    isa::program program_;
    isa::execution_plan plan_;
    CompileOptions options_;
    friend class Compiler;
    CompiledProgram(isa::program p, isa::execution_plan plan, CompileOptions options)
        :program_(std::move(p)),plan_(std::move(plan)),options_(options){}
public:
    const isa::program& assembly() const noexcept {return program_;}
    const isa::execution_plan& plan() const noexcept {return plan_;}
    CompileOptions options() const noexcept {return options_;}
};
class Compiler {
public:
    CompiledProgram compile(isa::program program, CompileOptions options={}) const;
    // Existing exact-source PTX inventory. Does not invoke ptxas or claim
    // executable device coverage. Directory is trusted, single writer.
    void emit_aot(const CompiledProgram& program, const std::filesystem::path& directory) const;
};
}
