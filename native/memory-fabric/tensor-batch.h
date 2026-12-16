#pragma once
#include "tensor-subgraph.h"
namespace roots::memory::compute::tensor {
// Trusted offline composition: exact symbolic ranges are retained. No
// scheduling across host feedback, oracle checkpoints or external writes.
inline void append_batch(program& dst,const program& src){
    if(dst.registers.size()+src.registers.size()>max_batch_registers||dst.code.size()+src.code.size()>max_instructions)
        throw std::length_error("batch program extent");
    auto base=dst.registers.size();
    auto remap=[&](uint16_t r){return r==none?none:static_cast<uint16_t>(base+r);};
    dst.register_budget=max_batch_registers;dst.work_budget=max_program_work;
    dst.registers.insert(dst.registers.end(),src.registers.begin(),src.registers.end());
    for(auto i:src.code){i.dst=remap(i.dst);i.a=remap(i.a);i.b=remap(i.b);dst.code.push_back(i);}
}
}
