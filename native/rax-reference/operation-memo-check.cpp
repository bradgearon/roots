#include "operation-memo-layout.h"
#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <vector>
using namespace roots::rax2::operation_memo;
static void need(bool ok){if(!ok)throw std::runtime_error("operation memo regression");}
int main()try{
    constexpr unsigned nx=8,ni=2,ny=4;
    const auto words=record_words(nx,ni,ny);
    need(words==15&&slots_for(30*words*4*128,30,words)==128&&slots_for(0,30,words)==0);
    need(!record_words(0,ni,ny)&&!record_words(nx,1025,ny));
    std::uint64_t cases=0,collisions=0;
    for(unsigned count:{1u,2u,3u,7u,32u,128u}){
        std::vector<std::uint32_t> data(count*words,0);
        for(unsigned a=0;a<256;++a){
            std::uint32_t x[nx],ids[ni]={a%128,(a+1)%128};
            for(unsigned i=0;i<nx;++i)x[i]=(a<<i)^0x3f800000u;
            auto slot=[&](const std::uint32_t* q,const std::uint32_t* r){
                std::uint32_t h=0;for(unsigned i=0;i<nx+ni;++i)h^=mix(key_word(q,nx,r,i),i);
                return h%count;
            };
            auto* record=data.data()+slot(x,ids)*words;
            record[0]=valid_word;
            for(unsigned i=0;i<nx+ni;++i)record[1+i]=key_word(x,nx,ids,i);
            for(unsigned i=0;i<ny;++i)record[1+nx+ni+i]=a+i;
            for(unsigned b=0;b<256;++b){
                std::uint32_t q[nx],r[ni]={b%128,(b+1)%128};
                for(unsigned i=0;i<nx;++i)q[i]=(b<<i)^0x3f800000u;
                if(slot(q,r)!=slot(x,ids))continue;
                bool equal=record[0]==valid_word;
                for(unsigned i=0;i<nx+ni;++i)equal=equal&&equal_word(record,q,nx,r,i);
                need(equal==(a==b));if(a!=b)++collisions;
                ++cases;
            }
            std::swap(ids[0],ids[1]);need(!equal_word(record,x,nx,ids,nx));
            std::swap(ids[0],ids[1]);x[0]^=0x80000000u;need(!equal_word(record,x,nx,ids,0));
        }
    }
    need(collisions>0);
    std::cout<<"rax_operation_memo_validated=yes exact_key_cases="<<cases<<" collision_rejections="<<collisions
        <<" ordered_ids=yes bitwise_activations=yes\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
