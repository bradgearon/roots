#pragma once
#include "tensor-assembly.h"
#include "compressed-assembly.h"
#include <utility>
namespace roots::runtime {
namespace isa = roots::memory::compute::tensor;
namespace fabric_isa = roots::memory::assembly;
namespace compressed_isa = roots::memory::compute::compressed;
// The existing typed assembly is the sole logical program representation.
// This builder does not introduce another instruction enum or wire format.
class ProgramBuilder {
    isa::program program_;
public:
    ProgramBuilder& budget(uint64_t work, size_t registers=isa::max_registers) {
        if (!work || work>isa::max_program_work || registers<isa::max_registers ||
            registers>isa::max_batch_registers) throw std::invalid_argument("assembly budget");
        if (program_.registers.size()>registers) throw std::length_error("existing register count");
        program_.work_budget=work; program_.register_budget=registers;
        return *this;
    }
    uint16_t bind(isa::view view) {
        (void)view.elements();
        if (program_.registers.size()>=program_.register_budget)
            throw std::length_error("assembly register limit");
        auto id=static_cast<uint16_t>(program_.registers.size());
        program_.registers.push_back(view); return id;
    }
    ProgramBuilder& emit(isa::instruction instruction) {
        if (program_.code.size()>=isa::max_instructions)
            throw std::length_error("assembly instruction limit");
        program_.code.push_back(instruction); return *this;
    }
    isa::program build() const {
        (void)isa::compile(program_,false);
        return program_;
    }
};
}
