#pragma once
// A projection is just the existing typed assembly. No independent runner
// or quantization policy; an owner supplies the current backend.
#include "roots/dma.hpp"
namespace roots::runtime {
inline mixed::Tensor projection(uint64_t rows,uint64_t cols,isa::dtype weights,uint64_t tokens=1){
    if(!rows||!cols||!tokens||cols>isa::max_work||rows>isa::max_work/cols||
       tokens>isa::max_work/std::max(rows,cols))throw std::invalid_argument("projection geometry");
    const auto opcode=isa::is_quantized(weights)?isa::op::matmul_quantized:
        weights==isa::dtype::f32?isa::op::matmul_f32_t:
        weights==isa::dtype::f16?isa::op::matmul_f16_weight:throw std::invalid_argument("projection dtype");
    ProgramBuilder p;p.budget(isa::max_program_work);
    auto x=p.bind({{1,0,tokens*cols*4},isa::dtype::f32,2,{tokens,cols,0,0}});
    auto w=p.bind({{2,0,isa::storage_bytes(weights,rows*cols)},weights,2,{rows,cols,0,0}});
    auto y=p.bind({{3,0,tokens*rows*4},isa::dtype::f32,2,{tokens,rows,0,0}});
    p.emit({opcode,y,x,w});return {p.build(),true};
}
}
