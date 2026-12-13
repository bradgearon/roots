#include "tensor-cuda-ptx.h"
#include <iostream>
namespace t=roots::memory::compute::tensor;
int main(){
    auto interp=t::cuda_detail::interpreter_ptx();
    if(interp.find("sum_ordered")==std::string::npos||interp.find("OP10:")==std::string::npos)return 1;
    std::vector<t::cuda_detail::encoded> code;
    code.push_back(t::cuda_detail::encode({t::op::add,0,1,2}));
    code.push_back(t::cuda_detail::encode({t::op::scale,0,0,t::none,0.5f}));
    auto ptx=t::cuda_detail::compiled_ptx(code,0,2);
    if(ptx.find("add.rn.f32")==std::string::npos||ptx.find("0x3f000000")==std::string::npos||
       ptx.find("mul.rn.f32")==std::string::npos||ptx.find("bra NEXT")!=std::string::npos)return 1;
    std::cout<<"CUDA tensor PTX generation contract passed (not driver JIT)\n";
}
