#include "roots/compiler.hpp"
#include "tensor-program-aot.h"
namespace roots::runtime {
CompiledProgram Compiler::compile(isa::program program, CompileOptions options) const {
    switch(options.mode) {
    case CompilationMode::reference: case CompilationMode::aot:
    case CompilationMode::jit: case CompilationMode::hybrid: break;
    default: throw std::invalid_argument("invalid compilation mode");
    }
    auto plan=isa::compile(program,options.fuse);
    return CompiledProgram(std::move(program),std::move(plan),options);
}
void Compiler::emit_aot(const CompiledProgram& program, const std::filesystem::path& directory) const {
    if(program.options().mode!=CompilationMode::aot &&
       program.options().mode!=CompilationMode::hybrid)
        throw std::invalid_argument("AOT inventory requires AOT or hybrid policy");
    isa::emit_program_modules({program.assembly()},directory);
}
}
