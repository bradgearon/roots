#pragma once
#include "tensor-cuda-ptx.h"
#include "tensor-source-id.h"
#include "tensor-projection-group.h"
#include <filesystem>
#include <fstream>
#include <set>
#include <map>
#include <iterator>
namespace roots::memory::compute::tensor {
// Collect exact pointwise sources from validated symbolic programs. No
// physical bindings or GPU context are needed for model-specific AOT.
inline void emit_program_modules(const std::vector<program>& programs,const std::filesystem::path& directory){
    namespace fs=std::filesystem;
    fs::create_directories(directory);
    std::map<std::string,std::string> modules;
    auto add=[&](std::string source){
        auto id=tensor_source_id(source);auto found=modules.find(id);
        if(found!=modules.end()){if(found->second!=source)throw std::runtime_error("PTX source collision");return;}
        if(modules.size()>=512)throw std::length_error("model AOT inventory limit");
        modules.emplace(id,std::move(source));
    };
    auto inventory=directory/"modules.txt";
    if(fs::exists(inventory)){
        std::ifstream in(inventory);
        std::string id;
        while(in>>id){
            if(id.size()!=16||id.find_first_not_of("0123456789abcdef")!=std::string::npos)throw std::runtime_error("invalid existing PTX inventory");
            auto path=directory/(id+".ptx");
            if(fs::file_size(path)>4u<<20)throw std::length_error("PTX extent");
            std::ifstream src(path,std::ios::binary);
            std::string data((std::istreambuf_iterator<char>(src)),{});
            if(tensor_source_id(data)!=id)throw std::runtime_error("existing PTX source mismatch");
            add(std::move(data));
        }
        if(!in.eof())throw std::runtime_error("read PTX inventory");
    }
    // Include both original and safely grouped graph specializations.
    // Static projection kernels are emitted by tensor-emit-ptx.cpp.
    std::vector<program> variants;
    for(const auto& p:programs){
        variants.push_back(p);
        auto grouped=lower_contiguous_q8_groups(p);
        if(grouped.groups)variants.push_back(std::move(grouped.graph));
    }
    for(auto& p:variants)for(bool fuse:{false,true}){
        auto plan=compile(p,fuse);
        std::vector<cuda_detail::encoded> words;words.reserve(p.code.size());
        for(auto i:p.code)words.push_back(cuda_detail::encode(i));
        for(auto pass:plan.passes)for(size_t j=1;j<pass.count;++j){
            auto i=p.code[pass.first+j];
            if(binary(i.code)&&same_view(reg(p,i.b),reg(p,i.dst)))words[pass.first+j].code+=12;
        }
        for(size_t j=0;j<plan.passes.size();++j){
            auto pass=plan.passes[j];auto i=p.code[pass.first];
            if(transformer(i.code)||reduction(i.code)||i.code==op::matmul||(i.code==op::copy&&pass.count==1)||pass.count>64)continue;
            add(cuda_detail::compiled_ptx(words,pass.first,pass.count));
            if((i.code==op::silu||i.code==op::gelu)&&pass.count==1&&j+1<plan.passes.size()&&plan.passes[j+1].count==1){
                auto next=p.code[plan.passes[j+1].first];
                if(next.code==op::mul&&next.dst==i.dst&&next.a==i.dst)
                    add(cuda_detail::compiled_ptx(words,pass.first,2));
            }
        }
    }
    // Single trusted build writer, no concurrent consumers while publishing.
    for(auto& item:modules){
        auto path=directory/(item.first+".ptx");
        if(fs::exists(path)){
            std::ifstream in(path,std::ios::binary);std::string existing((std::istreambuf_iterator<char>(in)),{});
            if(existing!=item.second)throw std::runtime_error("PTX source collision on disk");
            continue;
        }
        std::ofstream out(path,std::ios::binary|std::ios::trunc);
        out.write(item.second.data(),static_cast<std::streamsize>(item.second.size()));
        if(!out)throw std::runtime_error("write model PTX");
    }
    std::ofstream out(inventory,std::ios::trunc);
    for(auto& item:modules)out<<item.first<<"\n";
    out.close();if(!out)throw std::runtime_error("publish PTX inventory");
}
}
