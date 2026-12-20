#pragma once
// Independent little-endian GGUF v2/v3 directory reader. No GGUF tensor
// constructor, model allocation, GPU initialization or weight decoding.
#include "model-format-registry.h"
#include "../roots-llama/roots-model-byte-source.h"
#include <algorithm>
#include <fstream>
#include <map>
#include <set>
#include <vector>
#include <iomanip>
#include <iostream>
#include <sstream>
namespace roots::formats {
namespace fs=std::filesystem;
class Reader {
    std::unique_ptr<roots::memory::rootsmap_reader> map_;
    std::ifstream file_;
    std::uint64_t size_=0,offset_=0;
    std::vector<std::uint8_t> page_=std::vector<std::uint8_t>(1024*1024);
    std::uint64_t page_at_=0;
    std::size_t page_len_=0;
public:
    explicit Reader(const fs::path& path){
        if(roots::model_bytes::is_map(path)){
            map_=roots::model_bytes::open_map(path);size_=map_->size();
        }else{
            size_=fs::file_size(path);file_.open(path,std::ios::binary);
            if(!file_)throw std::runtime_error("cannot open GGUF for inspection");
        }
    }
    std::uint64_t size()const{return size_;}
    std::uint64_t position()const{return offset_;}
    void read_at(std::uint64_t at,void* dst,std::size_t n){
        if(at>size_||n>size_-at)throw std::runtime_error("GGUF truncated read");
        if(!n)return;
        if(map_)map_->read_at(at,dst,n);
        else{
            if(at>std::uint64_t(INT64_MAX)||n>std::uint64_t(INT64_MAX))
                throw std::runtime_error("GGUF file extent");
            file_.seekg(static_cast<std::streamoff>(at));file_.read(static_cast<char*>(dst),static_cast<std::streamsize>(n));
            if(!file_)throw std::runtime_error("GGUF read failed");
        }
    }
    void skip(std::uint64_t n){
        constexpr std::uint64_t directory_limit=512ull*1024*1024;
        if(offset_>size_||n>size_-offset_||offset_>directory_limit||n>directory_limit-offset_)
            throw std::runtime_error("GGUF directory extent exceeds inspection bounds");
        offset_+=n;
    }
    void take(void* dst,std::size_t n){
        const auto begin=offset_;skip(n);
        auto* out=static_cast<std::uint8_t*>(dst);
        for(std::size_t done=0;done<n;){
            const auto at=begin+done;
            if(!page_len_||at<page_at_||at-page_at_>=page_len_){
                page_at_=at/page_.size()*page_.size();
                page_len_=static_cast<std::size_t>(std::min<std::uint64_t>(page_.size(),size_-page_at_));
                read_at(page_at_,page_.data(),page_len_);
            }
            const auto rel=static_cast<std::size_t>(at-page_at_);
            const auto count=std::min(n-done,page_len_-rel);
            std::memcpy(out+done,page_.data()+rel,count);done+=count;
        }
    }
    std::uint64_t number(unsigned width){
        std::uint8_t b[8]{};take(b,width);std::uint64_t v=0;
        for(unsigned i=0;i<width;++i)v|=std::uint64_t(b[i])<<(8*i);
        return v;
    }
    std::string string(){
        const auto n=number(8);
        if(n>1024*1024)throw std::runtime_error("GGUF directory name/string too long");
        std::string s(static_cast<std::size_t>(n),'\0');take(s.data(),s.size());return s;
    }
    void skip_string(){skip(number(8));}
};
inline unsigned scalar_bytes(unsigned type){
    constexpr unsigned bytes[]={1,1,2,2,4,4,4,1,0,0,8,8,8};
    if(type>=sizeof(bytes)/sizeof(bytes[0]))throw std::runtime_error("unknown GGUF metadata value type");
    return bytes[type];
}
inline void skip_value(Reader& r,unsigned type){
    if(type==8){r.skip_string();return;}
    if(type==9){
        const auto element=static_cast<unsigned>(r.number(4));const auto n=r.number(8);
        if(element==9)throw std::runtime_error("nested GGUF array");
        if(element==8){
            if(n>r.size()/8)throw std::runtime_error("GGUF string array extent");
            for(std::uint64_t i=0;i<n;++i)r.skip_string();
        }else r.skip(multiply(n,scalar_bytes(element)));
        return;
    }
    r.skip(scalar_bytes(type));
}
struct Tensor {
    std::string name;
    std::vector<std::uint64_t> dims;
    std::uint32_t type=0;
    std::uint64_t offset=0,bytes=0,type_at=0,offset_at=0;
};
struct Directory {
    std::uint32_t version=0,alignment=32;
    std::uint64_t data_at=0,file_type_at=0;
    std::uint32_t file_type=0,hadamard_version=0;
    bool has_file_type=false,split=false;
    std::string architecture,hadamard_transform,hadamard_axis,hadamard_sign;
    std::uint32_t hadamard_block=0;
    std::vector<Tensor> tensors;
};
inline Directory inspect(Reader& r){
    Directory d;
    if(r.number(4)!=0x46554747u)throw std::runtime_error("not a little-endian GGUF");
    d.version=static_cast<unsigned>(r.number(4));
    if(d.version!=2&&d.version!=3)throw std::runtime_error("unsupported GGUF directory version");
    const auto nt=r.number(8),nk=r.number(8);
    if(nt>1000000||nk>1000000||nt>r.size()/32||nk>r.size()/12)
        throw std::runtime_error("GGUF directory count");
    std::set<std::string> keys;
    for(std::uint64_t i=0;i<nk;++i){
        auto key=r.string();
        if(!keys.insert(key).second)throw std::runtime_error("duplicate GGUF metadata key");
        const auto type=static_cast<unsigned>(r.number(4));
        if(key=="general.architecture"||key=="prism.hadamard.transform"||key=="prism.hadamard.axis"||key=="prism.hadamard.sign_mode"){
            if(type!=8)throw std::runtime_error("invalid GGUF architecture/transform metadata");
            auto v=r.string();
            if(key=="general.architecture")d.architecture=std::move(v);
            else if(key=="prism.hadamard.transform")d.hadamard_transform=std::move(v);
            else if(key=="prism.hadamard.axis")d.hadamard_axis=std::move(v);
            else d.hadamard_sign=std::move(v);
        }else if(key=="general.alignment"||key=="general.file_type"||key=="prism.hadamard.version"||key=="prism.hadamard.block_size"){
            if(type!=4)throw std::runtime_error("invalid GGUF integer metadata");
            const auto pos=r.position();const auto v=static_cast<unsigned>(r.number(4));
            if(key=="general.alignment")d.alignment=v;
            else if(key=="general.file_type"){d.has_file_type=true;d.file_type=v;d.file_type_at=pos;}
            else if(key=="prism.hadamard.version")d.hadamard_version=v;
            else d.hadamard_block=v;
        }else{
            if(key=="split.count"||key=="split.no")d.split=true;
            skip_value(r,type);
        }
    }
    if(!d.alignment||d.alignment>1024*1024||(d.alignment&(d.alignment-1)))
        throw std::runtime_error("unsupported GGUF alignment");
    std::set<std::string> names;d.tensors.reserve(static_cast<std::size_t>(nt));
    for(std::uint64_t i=0;i<nt;++i){
        Tensor t;t.name=r.string();
        if(!names.insert(t.name).second)throw std::runtime_error("duplicate GGUF tensor");
        const auto n=r.number(4);
        if(!n||n>4)throw std::runtime_error("GGUF tensor rank");
        for(unsigned j=0;j<n;++j){const auto dim=r.number(8);if(!dim||dim>INT64_MAX)throw std::runtime_error("GGUF tensor dimension");t.dims.push_back(dim);}
        t.type_at=r.position();t.type=static_cast<unsigned>(r.number(4));
        t.offset_at=r.position();t.offset=r.number(8);
        const auto f=format(t.type);
        if(f){
            if(t.dims[0]%f.values)throw std::runtime_error("GGUF tensor row not aligned to quantization block: "+t.name);
            t.bytes=multiply(t.dims[0]/f.values,f.bytes);
            for(std::size_t j=1;j<t.dims.size();++j)t.bytes=multiply(t.bytes,t.dims[j]);
        }
        d.tensors.push_back(std::move(t));
    }
    d.data_at=align(r.position(),d.alignment);
    if(d.data_at>r.size())throw std::runtime_error("GGUF data offset");
    std::vector<const Tensor*> order;
    for(const auto& t:d.tensors)order.push_back(&t);
    std::sort(order.begin(),order.end(),[](auto a,auto b){return a->offset<b->offset;});
    for(std::size_t i=0;i<order.size();++i){
        const auto& t=*order[i];const auto at=add(d.data_at,t.offset);
        const auto end=i+1<order.size()?add(d.data_at,order[i+1]->offset):r.size();
        if(t.offset%d.alignment||at>=end||end>r.size()||(t.bytes&&t.bytes>end-at))
            throw std::runtime_error("GGUF tensor range invalid: "+t.name);
    }
    return d;
}
inline bool native_directory(const Directory& d){
    return std::all_of(d.tensors.begin(),d.tensors.end(),[](const Tensor& t){return format(t.type).native;});
}
inline std::uint64_t checksum(const std::uint8_t* p,std::size_t n){
    std::uint64_t h=14695981039346656037ull;
    for(std::size_t i=0;i<n;++i){h^=p[i];h*=1099511628211ull;}return h;
}
inline void report(Reader& r,const Directory& d,bool samples){
    std::map<unsigned,std::pair<std::uint64_t,std::uint64_t>> totals;
    for(const auto& t:d.tensors){auto& a=totals[t.type];++a.first;a.second=add(a.second,t.bytes);}
    std::cout<<"rax_model_format_inspection=yes architecture="<<std::quoted(d.architecture)
        <<" gguf_version="<<d.version<<" logical_bytes="<<r.size()<<" data_offset="<<d.data_at
        <<" tensor_count="<<d.tensors.size()<<" file_type="<<(d.has_file_type?std::to_string(d.file_type):"unknown")
        <<" hadamard_version="<<d.hadamard_version<<" hadamard_block="<<d.hadamard_block
        <<" hadamard_sign="<<std::quoted(d.hadamard_sign)
        <<" native_types="<<(native_directory(d)?"yes":"no")<<std::endl;
    for(const auto& [id,total]:totals){
        const auto f=format(id);
        std::cout<<"rax_model_format id="<<id<<" name="<<f.name<<" tensors="<<total.first
            <<" known_payload_bytes="<<total.second<<" block_values="<<f.values<<" block_bytes="<<f.bytes
            <<" route="<<(f.native?"stock_or_qualified_rax":f.bridge?"lossless_q2_bridge":"unsupported")<<std::endl;
    }
    if(!samples)return;
    // A few aligned windows per representative layer and per format.
    // They are diagnostic checksums, never operation-owner/cache identity.
    std::set<std::string> layers;std::set<unsigned> types;
    std::vector<std::uint8_t> buf(16*1024);
    std::uint64_t read=0;
    for(const auto& t:d.tensors){
        if(!t.bytes||t.dims.size()<2)continue;
        std::string layer;
        if(t.name.compare(0,4,"blk.")==0){const auto pos=t.name.find('.',4);if(pos!=std::string::npos)layer=t.name.substr(0,pos);}
        const bool first_layer=!layer.empty()&&layers.insert(layer).second;
        const bool first_type=types.insert(t.type).second;
        if(!first_layer&&!first_type)continue;
        const auto n=static_cast<std::size_t>(std::min<std::uint64_t>(buf.size(),t.bytes));
        const auto block=format(t.type).bytes;
        std::set<std::uint64_t> offsets{0,((t.bytes-n)/2/block)*block,((t.bytes-n)/block)*block};
        for(const auto rel:offsets){
            r.read_at(add(add(d.data_at,t.offset),rel),buf.data(),n);read=add(read,n);
            std::ostringstream hex;hex<<std::hex<<std::setw(16)<<std::setfill('0')<<checksum(buf.data(),n);
            std::cout<<"rax_model_sample tensor="<<std::quoted(t.name)<<" type="<<t.type
                <<" relative_offset="<<rel<<" bytes="<<n<<" fnv1a64="<<hex.str()<<std::endl;
        }
    }
    std::cout<<"rax_model_sample_summary payload_bytes_read="<<read<<" identity=diagnostic_only"<<std::endl;
}
}
