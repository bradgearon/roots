// Execute the actual statically linked generated machine code, including
// deliberately unaligned SIMD spans, tails, zero length and u32 wraparound.
#include "cpu-dispatch.h"
#include <iostream>
namespace ca=roots::memory::container_assembly;
#include "rfc-embedded-plan.h"

static void require(bool yes,const char* why){if(!yes)throw std::runtime_error(why);}
int main(){
    try{
        const auto p=roots_embedded_plan();
        const bool avx2=ca::cpu_avx2_supported();
        size_t calls=0;
        for(const auto& c:p.commands){
            if(!c.cpu_affine&&!c.cpu_vector&&!c.cpu_fused)continue;
            const bool write=c.code==ca::op::exec;
            const auto f=write?ca::affine_coefficients(c):ca::a::affine{1,0};
            for(size_t n:{0u,1u,2u,7u,8u,9u,15u,16u,17u,31u,32u,33u,65u,4097u}){
                std::vector<uint32_t> input(n+2);
                uint32_t seed=0xdeadbeefu;
                for(auto& v:input){seed=seed*1664525u+1013904223u;v=seed;}
                if(n)input[1]=UINT32_MAX;
                if(n>1)input[2]=0x80000000u;
                auto expected=input;
                uint64_t sum=0;
                for(size_t i=1;i<=n;++i){
                    if(write)expected[i]=f.apply(expected[i]);
                    sum+=expected[i];
                }
                if(c.cpu_affine){
                    auto test=input;c.cpu_affine(test.data()+1,n);
                    require(test==expected,"scalar affine result or tail overwrite");++calls;
                }
                if(avx2&&c.cpu_vector){
                    auto test=input;auto result=c.cpu_vector(test.data()+1,n);
                    require(test==expected,"AVX2 affine/reduction buffer or tail overwrite");
                    require(result==(write?0:sum),"AVX2 unsigned reduction result");++calls;
                }
                if(avx2&&c.cpu_fused){
                    auto test=input;auto result=c.cpu_fused(test.data()+1,n);
                    require(test==expected&&result==sum,"AVX2 fused affine+sum mismatch");++calls;
                }
            }
        }
        // Byte APIs still support non-word-sized allocations. A typed view
        // must never expose rounded padding beyond the logical allocation.
        roots::memory::ram_allocation ram(13);
        uint32_t value=0xf1234567u;
        ram.write(4,&value,4);require(*ram.words(4,4)==value,"typed RAM alias");
        *ram.words(4,4)=17;ram.read(4,&value,4);require(value==17,"typed RAM write visibility");
        bool rejected=false;try{ram.words(12,4);}catch(const std::out_of_range&){rejected=true;}
        require(rejected,"rounded padding exposed");
        rejected=false;try{ram.words(1,4);}catch(const std::invalid_argument&){rejected=true;}
        require(rejected,"unaligned typed view");
        std::cout<<"native_cpu_code_contract validated=yes avx2="<<(avx2?"yes":"no")
                 <<" linked_kernel_calls="<<calls<<'\n';
        return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
