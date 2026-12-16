#include "tensor-ggml-bridge.h"
#include <iostream>
namespace t=roots::memory::compute::tensor;
int main(){
    try{
        ggml_tensor w{},a{},d{};
        auto init=[](ggml_tensor& t,ggml_type type,int64_t cols,int64_t rows,size_t unit,size_t stride){
            t.type=type;t.ne[0]=cols;t.ne[1]=rows;t.ne[2]=t.ne[3]=1;
            t.nb[0]=unit;t.nb[1]=stride;t.nb[2]=t.nb[3]=stride*rows;
        };
        init(w,GGML_TYPE_Q4_K,256,3,144,144);init(a,GGML_TYPE_F32,256,2,4,1024);init(d,GGML_TYPE_F32,3,2,4,12);
        d.op=GGML_OP_MUL_MAT;d.src[0]=&w;d.src[1]=&a;
        auto p=t::lower_native_ggml_nodes(std::vector<const ggml_tensor*>{&d},[&](const ggml_tensor& x){
            uint64_t id=&x==&w?1:&x==&a?2:3;
            return roots::memory::compute::range{id,0,uint64_t(x.nb[1])*uint64_t(x.ne[1])};
        });
        if(p.code.size()!=1||p.code[0].code!=t::op::matmul_quantized||p.registers[p.code[0].b].type!=t::dtype::q4_k)return 1;
        std::cout<<"native GGML header adapter validated\n";return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}
