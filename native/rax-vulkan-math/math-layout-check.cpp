#include "mask-compaction.h"
#include <array>
#include <iostream>
#include <random>
#include <stdexcept>
namespace rm=roots::vulkan_math;
static void check(bool ok){if(!ok)throw std::runtime_error("layout check failed");}
static void mask_checks(){
    rm::Bytes mask{0,0xfc,0,0,0,0xfc,0,0xfc,0,0xfc,0,0xfc,0,0,0,0xfc,0,0xfc,0,0xfc};
    auto keep=rm::retained_rows(mask,5,2);
    check(keep==std::vector<std::uint32_t>({1}));
    mask[8]=1; // finite or exceptional bias, not exact -inf
    mask[16]=1;
    keep=rm::retained_rows(mask,5,2);
    check(keep==std::vector<std::uint32_t>({1,3,4}));
    rm::Bytes values(5*2*3);
    for(std::size_t i=0;i<values.size();++i)values[i]=std::uint8_t(i);
    auto compact=rm::copy_rows(values,5,2,3,keep);
    for(unsigned h=0;h<2;++h)for(unsigned i=0;i<keep.size();++i)for(unsigned j=0;j<3;++j)
        check(compact[(h*keep.size()+i)*3+j]==values[(h*5+keep[i])*3+j]);
    for(std::size_t i=0;i<mask.size();i+=2){mask[i]=0;mask[i+1]=0xfc;}
    check(rm::retained_rows(mask,5,2)==std::vector<std::uint32_t>({0}));
    bool rejected=false;try{rm::copy_rows(values,5,2,3,std::array<std::uint32_t,2>{2,2});}
    catch(const std::invalid_argument&){rejected=true;}check(rejected);
}
static int signed8(unsigned a){return int(a)-(a>=128?256:0);}
static void q6_checks(){
    // Check shader address/scale transformations against a direct
    // GGML Q6_K scalar index decode; FP arithmetic is qualified on GPU.
    std::mt19937 rng(42);
    for(unsigned trial=0;trial<4096;++trial){
        std::array<std::uint8_t,210> b{};
        for(auto& x:b)x=std::uint8_t(rng());
        std::array<int,256> scalar{},packed{};
        std::array<unsigned,256> visits{};
        for(unsigned i=0;i<256;++i){
            unsigned h=i/128,g=(i%128)/32,l=i%32;
            unsigned lo=(b[h*64+(g%2)*32+l]>>((g/2)*4))&15;
            unsigned hi=(b[128+h*32+l]>>(g*2))&3;
            scalar[i]=(int(lo|(hi<<4))-32)*signed8(b[192+i/16]);
        }
        auto word=[&](unsigned at){
            std::uint32_t w=0;for(unsigned j=0;j<4;++j)w|=std::uint32_t(b[at+j])<<(8*j);return w;
        };
        for(unsigned part=0;part<16;++part){
            unsigned h=part/8,l=(part%8)*4;
            auto lo0=word(h*64+l),lo1=word(h*64+32+l),hi=word(128+h*32+l);
            for(unsigned g=0;g<4;++g)for(unsigned lane=0;lane<4;++lane){
                unsigned low=((g%2?lo1:lo0)>>(lane*8+(g/2)*4))&15;
                unsigned high=(hi>>(lane*8+g*2))&3;
                unsigned i=h*128+g*32+l+lane;
                packed[i]=(int(low+16*high)-32)*signed8(b[192+h*8+g*2+l/16]);++visits[i];
            }
        }
        check(scalar==packed);
        for(auto n:visits)check(n==1);
    }
}
int main()try{
    mask_checks();q6_checks();
    std::cout<<"rax_vk_layout_check=pass q6_blocks=4096 q6_codes=1048576 mask_union=yes all_masked=yes invalid_order_rejected=yes\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
