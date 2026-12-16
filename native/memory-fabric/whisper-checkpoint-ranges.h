#pragma once
// Read-only legacy Whisper GGML range inventory. No tensor payload copied.
#include "tensor-assembly.h"
#include <filesystem>
#include <fstream>
#include <map>
namespace roots::memory::compute::tensor::audio {
struct checkpoint_tensor {
    uint64_t offset=0,bytes=0;
    dtype type=dtype::f32;
    std::vector<uint64_t> shape;
};
class whisper_checkpoint_ranges {
    std::filesystem::path path_;
    uint64_t size_=0;
    std::map<std::string,checkpoint_tensor> tensors_;
public:
    explicit whisper_checkpoint_ranges(std::filesystem::path path):path_(std::move(path)),size_(std::filesystem::file_size(path_)){
        std::ifstream in(path_,std::ios::binary);
        uint64_t at=0;
        auto read=[&](void* dest,uint64_t n){
            if(n>size_-at||n>uint64_t(std::numeric_limits<std::streamsize>::max())||
               !in.read(static_cast<char*>(dest),static_cast<std::streamsize>(n)))
                throw std::runtime_error("truncated Whisper checkpoint metadata");
            at+=n;
        };
        auto u32=[&](){unsigned char b[4];read(b,4);return uint32_t(b[0])|(uint32_t(b[1])<<8)|(uint32_t(b[2])<<16)|(uint32_t(b[3])<<24);};
        auto skip=[&](uint64_t n){
            if(n>size_-at||n>uint64_t(std::numeric_limits<std::streamoff>::max())||
               !in.seekg(static_cast<std::streamoff>(n),std::ios::cur))
                throw std::runtime_error("Whisper checkpoint range outside source");
            at+=n;
        };
        if(u32()!=0x67676d6c)throw std::invalid_argument("not legacy Whisper GGML");
        std::array<uint32_t,11> hp{};for(auto& v:hp)v=u32();
        for(size_t i=0;i<10;++i)if(!hp[i]||hp[i]>1000000)throw std::invalid_argument("Whisper hparams");
        auto mels=u32(),bins=u32();
        if(mels!=hp[9]||bins!=201||(mels!=80&&mels!=128))throw std::invalid_argument("Whisper filters");
        skip(uint64_t(mels)*bins*4);
        auto vocab=u32();if(!vocab||vocab>1000000)throw std::invalid_argument("Whisper vocab");
        for(uint32_t i=0;i<vocab;++i){auto n=u32();if(n>1048576)throw std::invalid_argument("Whisper vocab piece");skip(n);}
        while(at<size_){
            if(tensors_.size()>=16384)throw std::invalid_argument("Whisper tensor count");
            auto rank=u32(),name_len=u32(),type=u32();
            if(!rank||rank>4||!name_len||name_len>65536||type>1)throw std::invalid_argument("Whisper tensor descriptor");
            checkpoint_tensor t;t.type=type?dtype::f16:dtype::f32;t.shape.resize(rank);
            uint64_t count=1;
            for(uint32_t i=0;i<rank;++i){
                auto dim=u32();
                if(!dim||dim>max_work/count)throw std::invalid_argument("Whisper tensor extent");
                t.shape[rank-i-1]=dim;count*=dim;
            }
            std::string name(name_len,'\0');read(name.data(),name_len);
            t.offset=at;t.bytes=storage_bytes(t.type,count);
            if(!tensors_.emplace(name,t).second)throw std::invalid_argument("duplicate Whisper tensor");
            skip(t.bytes);
        }
        if(tensors_.empty())throw std::invalid_argument("empty Whisper checkpoint");
    }
    const checkpoint_tensor& tensor(const std::string& name)const{return tensors_.at(name);}
    const checkpoint_tensor& matrix(const std::string& name,uint64_t rows,uint64_t cols)const{
        const auto& t=tensors_.at(name);
        if(t.shape!=std::vector<uint64_t>{rows,cols})throw std::invalid_argument("Whisper projection shape mismatch: "+name);
        return t;
    }
    const std::filesystem::path& path()const{return path_;}
    uint64_t size()const{return size_;}
};
}
