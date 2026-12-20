#pragma once
#include "model-format-inspection.h"
namespace roots::formats {
struct Patch{std::uint64_t at,value;unsigned bytes;};
inline void write_bytes(std::ofstream& out,const void* p,std::size_t n){
    if(n)out.write(static_cast<const char*>(p),static_cast<std::streamsize>(n));
    if(!out)throw std::runtime_error("GGUF conversion write failed");
}
inline void write_number(std::ofstream& out,std::uint64_t n,unsigned width){
    std::uint8_t b[8]{};for(unsigned i=0;i<width;++i)b[i]=std::uint8_t(n>>(8*i));write_bytes(out,b,width);
}
inline void copy_bytes(Reader& r,std::ofstream& out,std::uint64_t at,std::uint64_t count,std::vector<std::uint8_t>& buf){
    while(count){
        const auto n=static_cast<std::size_t>(std::min<std::uint64_t>(buf.size(),count));
        r.read_at(at,buf.data(),n);write_bytes(out,buf.data(),n);at+=n;count-=n;
    }
}
inline void pad(std::ofstream& out,std::uint64_t count){
    const std::array<std::uint8_t,4096> zeros{};
    while(count){const auto n=static_cast<std::size_t>(std::min<std::uint64_t>(zeros.size(),count));write_bytes(out,zeros.data(),n);count-=n;}
}
inline void convert_prism(const fs::path& input,const fs::path& output){
    Reader r(input);const auto d=inspect(r);
    const auto q2=format(42);
    if(!q2.native||q2.values!=64||q2.bytes!=18)
        throw std::runtime_error("pinned Q2_0 ABI unavailable");
    if(d.split)throw std::runtime_error("Prism bridge requires a single-file GGUF");
    if(!d.has_file_type)throw std::runtime_error("missing general.file_type");
    // Keep every Hadamard metadata value byte-for-byte. The pinned
    // upstream implements both supported metadata versions, explicit
    // signs, folded matmul and inverse embedding graph transformations.
    if((d.hadamard_version!=1&&d.hadamard_version!=2)||!d.hadamard_block||
       (d.hadamard_block&(d.hadamard_block-1))||
       d.hadamard_transform!="normalized-sylvester-walsh-hadamard"||
       d.hadamard_axis!="input-last-dimension"||
       (d.hadamard_sign!="identity"&&d.hadamard_sign!="explicit"))
        throw std::runtime_error("Prism bridge requires recognized Hadamard metadata");
    if(d.architecture!="llama"&&d.architecture!="qwen3"&&d.architecture!="qwen3moe"&&
       d.architecture!="qwen35"&&d.architecture!="qwen35moe"&&d.architecture!="qwen3next")
        throw std::runtime_error("Prism bridge architecture not verified by pinned Hadamard loader");
    std::vector<Patch> patches{{d.file_type_at,41,4}}; // LLAMA_FTYPE_MOSTLY_Q2_0
    std::vector<std::uint64_t> sizes;std::uint64_t end=0,converted=0;
    for(const auto& t:d.tensors){
        const auto f=format(t.type);
        if(!f||(!f.native&&!f.bridge))throw std::runtime_error("unknown tensor format: "+t.name);
        const auto n=f.bridge?multiply(t.bytes/f.bytes,36):t.bytes;
        if(f.bridge){patches.push_back({t.type_at,42,4});++converted;}
        patches.push_back({t.offset_at,end,8});sizes.push_back(n);
        end=align(add(end,n),d.alignment);
    }
    if(!converted)throw std::runtime_error("no Prism 142/143 tensors to convert");
    if(output.extension()!=".gguf"||fs::exists(output))throw std::runtime_error("output must be a new .gguf path");
    auto temp=output;temp+=".partial";
    if(fs::exists(temp))throw std::runtime_error("partial output exists; choose a new destination");
    struct Cleanup{fs::path p;~Cleanup(){std::error_code ec;fs::remove(p,ec);}} cleanup{temp};
    std::ofstream out(temp,std::ios::binary|std::ios::trunc);
    if(!out)throw std::runtime_error("cannot create converted GGUF");
    std::vector<std::uint8_t> buf(4*1024*1024);
    std::sort(patches.begin(),patches.end(),[](const Patch& a,const Patch& b){return a.at<b.at;});
    std::uint64_t at=0;
    for(const auto& patch:patches){
        if(patch.at<at||add(patch.at,patch.bytes)>d.data_at)throw std::runtime_error("GGUF header patch extent");
        copy_bytes(r,out,at,patch.at-at,buf);write_number(out,patch.value,patch.bytes);at=patch.at+patch.bytes;
    }
    copy_bytes(r,out,at,d.data_at-at,buf);
    // Bounded sequential conversion: no full-size FP16 intermediate,
    // no original model/shard mutation, no cache aliasing.
    std::vector<std::uint8_t> decoded((buf.size()/28)*36);
    for(std::size_t i=0;i<d.tensors.size();++i){
        const auto& t=d.tensors[i];const auto f=format(t.type);auto src=add(d.data_at,t.offset);
        if(!f.bridge)copy_bytes(r,out,src,t.bytes,buf);
        else{
            auto remaining=t.bytes/f.bytes;
            while(remaining){
                const auto count=static_cast<std::size_t>(std::min<std::uint64_t>(buf.size()/f.bytes,remaining));
                r.read_at(src,buf.data(),count*f.bytes);
                for(std::size_t j=0;j<count;++j)repack_q2(t.type,buf.data()+j*f.bytes,decoded.data()+j*36);
                write_bytes(out,decoded.data(),count*36);src+=count*f.bytes;remaining-=count;
            }
        }
        pad(out,align(sizes[i],d.alignment)-sizes[i]);
        if(f.bridge)std::cout<<"rax_format_bridge tensor="<<std::quoted(t.name)<<" source_type="<<t.type
            <<" target_type=42 input_bytes="<<t.bytes<<" output_bytes="<<sizes[i]<<std::endl;
    }
    out.flush();if(!out)throw std::runtime_error("GGUF flush failed");out.close();if(!out)throw std::runtime_error("GGUF close failed");
    {Reader check(temp);const auto target=inspect(check);
     if(!native_directory(target)||target.tensors.size()!=d.tensors.size()||target.data_at!=d.data_at||
        check.size()!=add(d.data_at,end))throw std::runtime_error("converted directory validation failed");
     for(std::size_t i=0;i<d.tensors.size();++i){
        const auto& a=d.tensors[i];const auto& b=target.tensors[i];
        if(a.name!=b.name||a.dims!=b.dims||b.bytes!=sizes[i]||b.type!=(format(a.type).bridge?42:a.type))
            throw std::runtime_error("converted tensor metadata mismatch");
     }}
    if(fs::exists(output))throw std::runtime_error("destination appeared during conversion");
    fs::rename(temp,output);
    std::cout<<"rax_format_bridge_complete=yes tensors="<<converted<<" output="<<output
        <<" decoded_weights_preserved=yes hadamard_metadata_preserved=yes native_prism_kernels=no"<<std::endl;
}
inline void check(){
    const auto need=[](bool ok){if(!ok)throw std::runtime_error("format adapter self-test failed");};
    for(unsigned type:{142u,143u}){
        std::array<std::uint8_t,34> src{};std::array<std::uint8_t,36> dst{};
        for(unsigned seed=0;seed<256;++seed){
            for(unsigned i=0;i<src.size();++i)src[i]=std::uint8_t(seed+i*37);
            const auto reference=decode_prism(type,src.data());
            repack_q2(type,src.data(),dst.data());
            for(unsigned g=0;g<2;++g){
                need(dst[g*18]==reference.scale[0]&&dst[g*18+1]==reference.scale[1]);
                for(unsigned j=0;j<64;++j)
                    need(((dst[g*18+2+j/4]>>(2*(j%4)))&3)==reference.codes[g*64+j]);
            }
        }
    }
    // Independent fixtures: PQ2 includes +2; PTQ's all-zero codes
    // represent -1, all-0xff codes represent +1 at digit zero.
    std::array<std::uint8_t,34> p{};p[2]=0xe4;
    auto q=decode_prism(142,p.data());for(unsigned i=0;i<4;++i)need(q.codes[i]==i);
    auto t=decode_prism(143,p.data());need(t.codes[0]==0&&t.codes[2]==2);
    p.fill(0);t=decode_prism(143,p.data());for(auto c:t.codes)need(c==0);
    need(format(142).bytes==34&&format(143).bytes==28&&!format(999));
    need(format(42).values==64&&format(42).bytes==18);
    // Check the independent mathematical base-3 encoder against the
    // reference decoder for every canonical five-trit codeword.
    for(unsigned digits=0;digits<243;++digits){
        const auto byte=std::uint8_t((digits*256+242)/243);
        unsigned rem=digits;
        for(unsigned n=0;n<5;++n){
            const auto power=n==0?81:n==1?27:n==2?9:n==3?3:1;
            need(ptq_decode_table[byte][n]==rem/power);
            rem%=power;
        }
    }
    std::cout<<"rax_model_format_check=yes prism_repack=exact_codes_and_scales canonical_trit_words=243"<<std::endl;
}
}
