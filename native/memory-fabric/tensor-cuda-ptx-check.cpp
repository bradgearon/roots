#include "tensor-cuda-ptx.h"
#include "tensor-transformer-ptx.h"
#include "tensor-optimized-ptx.h"
#include <iostream>
namespace t=roots::memory::compute::tensor;
int main(){
    auto interp=t::cuda_detail::interpreter_ptx();
    if(interp.find("OP28:")==std::string::npos||interp.find("OP29:")==std::string::npos)return 1;
    if(interp.find("sum_ordered")==std::string::npos||interp.find("OP10:")==std::string::npos)return 1;
    std::vector<t::cuda_detail::encoded> code;
    code.push_back(t::cuda_detail::encode({t::op::add,0,1,2}));
    code.push_back(t::cuda_detail::encode({t::op::scale,0,0,t::none,0.5f}));
    auto ptx=t::cuda_detail::compiled_ptx(code,0,2);
    if(ptx.find("add.rn.f32")==std::string::npos||ptx.find("0x3f000000")==std::string::npos||
       ptx.find("mul.rn.f32")==std::string::npos||ptx.find("bra NEXT")!=std::string::npos)return 1;
    for(auto type:{t::dtype::q2_k,t::dtype::q3_k,t::dtype::q4_k,t::dtype::q5_k,t::dtype::q6_k,t::dtype::q8_0,t::dtype::q4_0,t::dtype::q4_1,t::dtype::q5_0,t::dtype::q5_1}){
        const auto fmt=t::format_of(type);auto src=t::cuda_detail::transformer_ptx(type);
        if(src.find("mul.wide.u32 %rd3,%r4,"+std::to_string(fmt.bytes)+";")==std::string::npos||
           src.find("mul.wide.u32 %rd3,%r21,"+std::to_string(fmt.bytes)+";")==std::string::npos||
           src.find("project_q4")==std::string::npos)return 1;
        if(fmt.values==32&&src.find("and.b32 %r8,%r7,31;")==std::string::npos)return 1;
        auto tiled=t::cuda_detail::tiled_projection_ptx(type,4);
        auto wmma=t::cuda_detail::packed_wmma_ptx(type);
        auto wide=t::cuda_detail::tiled_projection_ptx(type,16);
        auto shared=t::cuda_detail::shared_wmma_ptx(type);
        if(wide.find("SKIP_15:")==std::string::npos||wide.find("shfl.sync.bfly.b32")==std::string::npos||shared.find("tile_a[1024]")==std::string::npos)return 1;
        if(tiled.find("SKIP_3:")==std::string::npos||wmma.find("wmma.mma.sync.aligned.row.col")==std::string::npos)return 1;
    }
    std::cout<<"CUDA tensor PTX generation contract passed (not driver JIT)\n";
}
