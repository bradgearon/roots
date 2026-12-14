#include "tensor-source-id.h"
#include "tensor-attention-ptx.h"
#include "tensor-epilogue-ptx.h"
#include "tensor-kv-ptx.h"
#include "tensor-token-ptx.h"
#include "tensor-predictor-sample-ptx.h"
#include "tensor-audio-matrix-ptx.h"
#include "tensor-position-ptx.h"
#include "tensor-cuda-ptx.h"
#include "tensor-optimized-ptx.h"
#include "quantized-cuda-gemv.h"
#include "../linux-fabric-pager/runtime-matrix-ptx.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
namespace t=roots::memory::compute::tensor;
namespace cd=t::cuda_detail;
int main(int argc,char** argv){
    try{
        if(argc!=2)throw std::invalid_argument("usage: roots-tensor-emit-ptx directory");
        auto dir=std::filesystem::u8path(argv[1]);std::filesystem::create_directories(dir);
        std::map<std::string,std::string> modules;
        auto add=[&](std::string source){
            auto id=t::tensor_source_id(source);auto it=modules.find(id);
            if(it!=modules.end()){if(it->second!=source)throw std::runtime_error("PTX filename collision");return;}
            modules.emplace(id,std::move(source));
        };
        add(cd::position_gather_ptx);add(cd::kv_store_ptx);add(cd::rms_epilogue_ptx(false));add(cd::rms_epilogue_ptx(true));add(cd::greedy_ptx);add(cd::argmax_token_ptx());add(cd::predictor_sample_ptx);add(cd::token_gather_ptx);add(cd::window_pack_ptx);add(cd::f16_weight_ptx);add(cd::audio_layout_ptx);add(cd::audio_f32_tile_ptx);for(int type:{0,1,30})add(cd::embedding_gather_ptx(type,type==1?t::dtype::f16:t::dtype::f32));
        add(cd::masked_attention_ptx());add(cd::multi_attention_ptx());add(cd::short_attention_ptx);add(cd::window_attention_ptx);add(cd::interpreter_ptx());add(cd::parallel_rows_ptx());
        add(roots::memory::assembly::matrix_tensor_ptx);add(roots::memory::assembly::matrix_scalar_ptx);
        add(roots::memory::quantized::q6_vector_rows_ptx);add(roots::memory::quantized::q4_ptx);add(roots::memory::quantized::q6_ptx);
        for(auto fmt:{roots::memory::quantized::format::q4_k,roots::memory::quantized::format::q6_k})add(roots::memory::quantized::warp_gemv_ptx(fmt));
        const std::vector<t::dtype> types{t::dtype::q2_k,t::dtype::q3_k,t::dtype::q4_k,t::dtype::q5_k,t::dtype::q6_k,
            t::dtype::q8_0,t::dtype::q4_0,t::dtype::q4_1,t::dtype::q5_0,t::dtype::q5_1};
        for(auto type:types){
            add(cd::embedding_gather_ptx(0,type)); // packed source depends only on dtype
            add(cd::transformer_ptx(type));add(cd::projection_residual_ptx(type));
            for(unsigned tile:{1u,4u,8u,16u})add(cd::tiled_projection_ptx(type,tile));
            add(cd::packed_wmma_ptx(type));add(cd::shared_wmma_ptx(type));
            for(auto other:types){
                // Common mixed K-format groups and same-format groups.
                auto common=[](t::dtype x){return x==t::dtype::q4_k||x==t::dtype::q5_k||x==t::dtype::q6_k;};
                if(other!=type&&!(common(type)&&common(other)))continue;
                for(bool warp:{false,true}){
                    add(cd::grouped_gelu_ptx(type,other,warp));
                    if(type==t::dtype::q6_k&&other==t::dtype::q6_k){add(cd::grouped_gelu_ptx(type,other,warp,true,false));add(cd::grouped_gelu_ptx(type,other,warp,false,true));}
                }
                for(bool gated:{false,true})for(bool warp:{false,true}){
                    add(cd::grouped_projection_ptx(type,other,gated,warp));
                    if(type==t::dtype::q6_k&&other==t::dtype::q6_k){
                        add(cd::grouped_projection_ptx(type,other,gated,warp,true,false));
                        add(cd::grouped_projection_ptx(type,other,gated,warp,false,true));
                    }
                }
            }
        }
        // Known fixed epilogues; arbitrary immediate-specialized programs
        // still use the existing bounded runtime compiler.
        for(auto code:{t::op::add,t::op::mul,t::op::silu,t::op::relu,t::op::gelu,t::op::tanh}){
            std::vector<cd::encoded> words{cd::encode({code,0,0,0})};
            add(cd::compiled_ptx(words,0,1));
        }
        std::vector<cd::encoded> gate{cd::encode({t::op::silu,0,0}),cd::encode({t::op::mul,0,0,1})};
        add(cd::compiled_ptx(gate,0,gate.size()));
        std::ofstream manifest(dir/"modules.txt",std::ios::trunc);
        for(const auto& item:modules){
            std::ofstream out(dir/(item.first+".ptx"),std::ios::binary|std::ios::trunc);
            out.write(item.second.data(),static_cast<std::streamsize>(item.second.size()));
            if(!out)throw std::runtime_error("write PTX module");
            manifest<<item.first<<"\n";
        }
        if(!manifest)throw std::runtime_error("write PTX manifest");
        std::cout<<"tensor_ptx_modules="<<modules.size()<<"\n";return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}
