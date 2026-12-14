#include "ready-rcp.h"
#include <iostream>
using namespace roots::rax2::rcp_ready;
static void need(bool ok){if(!ok)throw std::runtime_error("ready RCP regression");}
int main()try{
    std::uint64_t cases=0,compressed=0,raw=0,planes=0;
    std::uint32_t rng=0x01234567;
    for(unsigned blocks=1;blocks<=300;++blocks)for(unsigned kind=0;kind<8;++kind){
        Words input(blocks*q4k_words);
        for(unsigned i=0;i<input.size();++i){
            rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;
            switch(kind){
                case 0:input[i]=0;break;
                case 1:input[i]=0x12345600u+(rng&255);break;
                case 2:input[i]=0xffff0000u+(rng&65535);break;
                case 3:input[i]=rng;break;
                case 4:input[i]=(i%q4k_words)*0x01010101u;break;
                case 5:input[i]=(i%q4k_words)*0x01010101u+(rng&31);break;
                case 6:input[i]=(i/256)%2?rng:0;break;
                default:input[i]=0xffffffffu;break;
            }
        }
        auto encoded=encode(input);need(encoded.size()<=input.size());
        Words restored(input.size());decode(encoded.data(),encoded.size()*4,restored.data(),restored.size()*4);
        need(restored==input);
        if(encoded.size()<input.size()){
            ++compressed;planes+=encoded[0]==1;
            auto bad=encoded;bad[0]=2;
            std::uint32_t value=0;need(!read_word(bad.data(),bad.size(),std::uint32_t(input.size()),0,value));
            bad=encoded;bad[2]=3;need(!read_word(bad.data(),bad.size(),std::uint32_t(input.size()),0,value));
        }else ++raw;
        ++cases;
    }
    need(compressed&&raw&&planes);
    std::cout<<"rax_ready_rcp_validated=yes cases="<<cases<<" compressed="<<compressed<<" raw="<<raw
        <<" transposed="<<planes<<" bitwise_roundtrip=yes invalid_directory_rejected=yes\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
