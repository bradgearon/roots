#pragma once
#include "model-format-inspection.h"
#include <chrono>
#include <cerrno>
#include <system_error>
namespace roots::formats {
struct Patch{std::uint64_t at,value;unsigned bytes;};
inline void write_bytes(std::ofstream& out,const void* p,std::size_t n){
    if(!out)throw std::runtime_error("GGUF conversion output stream is not writable");
    errno=0;
    if(n)out.write(static_cast<const char*>(p),static_cast<std::streamsize>(n));
    const int write_error=errno;
    if(!out)throw std::runtime_error("GGUF conversion write failed: requested_bytes="+std::to_string(n)+
        " errno="+std::to_string(write_error)+
        (write_error?" ("+std::error_code(write_error,std::generic_category()).message()+")":
                     " (no CRT error reported; check disk space, quota, filesystem and device)"));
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
    const auto required=add(d.data_at,end);
    const auto destination_dir=fs::absolute(output).parent_path();
    std::error_code space_error;
    const auto disk=fs::space(destination_dir,space_error);
    std::cout<<"rax_format_bridge_plan input_bytes="<<r.size()<<" output_bytes="<<required
        <<" destination="<<std::quoted(output.string());
    if(!space_error&&disk.available!=static_cast<std::uintmax_t>(-1))
        std::cout<<" available_bytes="<<disk.available;
    else std::cout<<" available_bytes=unknown";
    std::cout<<std::endl;
    if(!space_error&&disk.available!=static_cast<std::uintmax_t>(-1)&&disk.available<required)
        throw std::runtime_error("insufficient destination space: required_bytes="+std::to_string(required)+
            " available_bytes="+std::to_string(disk.available)+" destination="+destination_dir.string());
    auto temp=output;temp+=".partial";
    if(fs::exists(temp))throw std::runtime_error("partial output exists; choose a new destination");
    struct Cleanup{fs::path p;~Cleanup(){std::error_code ec;fs::remove(p,ec);}} cleanup{temp};
    errno=0;
    std::ofstream out(temp,std::ios::binary|std::ios::trunc);
    const int open_error=errno;
    if(!out)throw std::runtime_error("cannot create converted GGUF: "+temp.string()+
        " errno="+std::to_string(open_error)+
        (open_error?" ("+std::error_code(open_error,std::generic_category()).message()+")":""));
    std::vector<std::uint8_t> buf(4*1024*1024);
    std::sort(patches.begin(),patches.end(),[](const Patch& a,const Patch& b){return a.at<b.at;});
    std::uint64_t at=0;
    std::string stage="header";
    std::uint64_t output_offset=0;
    try {
    for(const auto& patch:patches){
        if(patch.at<at||add(patch.at,patch.bytes)>d.data_at)throw std::runtime_error("GGUF header patch extent");
        copy_bytes(r,out,at,patch.at-at,buf);write_number(out,patch.value,patch.bytes);at=patch.at+patch.bytes;
    }
    copy_bytes(r,out,at,d.data_at-at,buf);
    // Bounded sequential conversion: no full-size FP16 intermediate,
    // no original model/shard mutation, no cache aliasing.
    output_offset=d.data_at;
    std::vector<std::uint8_t> decoded((buf.size()/28)*36);
    for(std::size_t i=0;i<d.tensors.size();++i){
        const auto& t=d.tensors[i];const auto f=format(t.type);auto src=add(d.data_at,t.offset);
        stage=t.name;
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
        output_offset=add(output_offset,align(sizes[i],d.alignment));
        if(f.bridge)std::cout<<"rax_format_bridge tensor="<<std::quoted(t.name)<<" source_type="<<t.type
            <<" target_type=42 input_bytes="<<t.bytes<<" output_bytes="<<sizes[i]<<std::endl;
    }
    stage="flush";
    errno=0;out.flush();const int flush_error=errno;
    if(!out)throw std::runtime_error("GGUF flush failed: errno="+std::to_string(flush_error)+
        (flush_error?" ("+std::error_code(flush_error,std::generic_category()).message()+")":""));
    stage="close";
    errno=0;out.close();const int close_error=errno;
    if(!out)throw std::runtime_error("GGUF close failed: errno="+std::to_string(close_error)+
        (close_error?" ("+std::error_code(close_error,std::generic_category()).message()+")":""));
    } catch(const std::exception& e) {
        if(out.is_open())out.close();
        std::error_code ec;
        const auto partial_bytes=fs::file_size(temp,ec);
        throw std::runtime_error(std::string(e.what())+" stage="+stage+
            " stage_output_offset="+std::to_string(output_offset)+
            " partial_bytes="+(ec?std::string("unknown"):std::to_string(partial_bytes))+
            " expected_bytes="+std::to_string(required)+" destination="+output.string());
    }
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
// Synthetic mixed-format GGUF exercises the independent directory parser,
// metadata patching, offsets, copy-through and both block adapters.
inline void check_file_bridge(){
    const auto stamp=std::chrono::steady_clock::now().time_since_epoch().count();
    const auto dir=fs::temp_directory_path()/("roots-format-check-"+std::to_string(stamp));
    if(!fs::create_directory(dir))throw std::runtime_error("format check scratch exists");
    struct Cleanup{fs::path p;~Cleanup(){std::error_code ec;fs::remove_all(p,ec);}} cleanup{dir};
    const auto input=dir/"prism.gguf",output=dir/"q2.gguf";
    std::array<std::uint8_t,28> ptq{};std::array<std::uint8_t,34> pq{};
    for(unsigned i=0;i<ptq.size();++i)ptq[i]=std::uint8_t(i*17+3);
    for(unsigned i=0;i<pq.size();++i)pq[i]=std::uint8_t(i*23+5);
    ptq[26]=0;ptq[27]=0x3c;pq[0]=0;pq[1]=0x38;
    const std::array<std::uint8_t,16> other{1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16};
    {
        std::ofstream f(input,std::ios::binary);
        const auto u32=[&](unsigned v){write_number(f,v,4);};
        const auto u64=[&](std::uint64_t v){write_number(f,v,8);};
        const auto str=[&](std::string_view s){u64(s.size());write_bytes(f,s.data(),s.size());};
        const auto kvs=[&](std::string_view key,std::string_view value){str(key);u32(8);str(value);};
        const auto kvu=[&](std::string_view key,unsigned value){str(key);u32(4);u32(value);};
        u32(0x46554747);u32(3);u64(3);u64(9);
        kvs("general.architecture","qwen35");
        kvu("general.file_type",143);kvu("general.alignment",32);
        kvu("prism.hadamard.version",1);kvu("prism.hadamard.block_size",128);
        kvs("prism.hadamard.transform","normalized-sylvester-walsh-hadamard");
        kvs("prism.hadamard.axis","input-last-dimension");kvs("prism.hadamard.sign_mode","identity");
        str("prism.hadamard.weight_names");u32(9);u32(8);u64(2);str("output.weight");str("blk.0.attn_q.weight");
        str("output.weight");u32(2);u64(128);u64(1);u32(143);u64(0);
        str("blk.0.attn_q.weight");u32(2);u64(128);u64(1);u32(142);u64(32);
        str("blk.0.attn_norm.weight");u32(1);u64(4);u32(0);u64(96);
        const auto at=static_cast<std::uint64_t>(static_cast<std::streamoff>(f.tellp()));
        pad(f,align(at,32)-at);
        write_bytes(f,ptq.data(),ptq.size());pad(f,32-ptq.size());
        write_bytes(f,pq.data(),pq.size());pad(f,64-pq.size());
        write_bytes(f,other.data(),other.size());pad(f,32-other.size());
        f.close();if(!f)throw std::runtime_error("format check fixture write failed");
    }
    convert_prism(input,output);
    Reader a(input),b(output);
    const auto old=inspect(a),next=inspect(b);
    const auto need=[](bool ok){if(!ok)throw std::runtime_error("mixed GGUF bridge self-test failed");};
    need(native_directory(old)==format(143).native&&native_directory(next)&&next.file_type==41);
    need(old.hadamard_version==next.hadamard_version&&old.hadamard_block==next.hadamard_block);
    need(next.tensors[0].offset==0&&next.tensors[1].offset==64&&next.tensors[2].offset==128);
    // Metadata and tensor directory change only the required fixed-width
    // file type, tensor type and offset fields. All other bytes survive.
    std::vector<std::uint8_t> old_header(old.data_at),new_header(next.data_at);
    need(old_header.size()==new_header.size());
    a.read_at(0,old_header.data(),old_header.size());b.read_at(0,new_header.data(),new_header.size());
    const auto mask=[&](std::uint64_t at,unsigned width){
        for(unsigned i=0;i<width;++i)old_header[at+i]=new_header[at+i];
    };
    mask(old.file_type_at,4);
    for(const auto& t:old.tensors){if(format(t.type).bridge)mask(t.type_at,4);mask(t.offset_at,8);}
    need(old_header==new_header);
    for(unsigned i=0;i<2;++i){
        std::array<std::uint8_t,36> packed{};b.read_at(next.data_at+next.tensors[i].offset,packed.data(),packed.size());
        const auto decoded=decode_prism(i?142:143,i?pq.data():ptq.data());
        for(unsigned g=0;g<2;++g){
            need(packed[g*18]==decoded.scale[0]&&packed[g*18+1]==decoded.scale[1]);
            for(unsigned j=0;j<64;++j)need(((packed[g*18+2+j/4]>>(2*(j%4)))&3)==decoded.codes[g*64+j]);
        }
    }
    std::array<std::uint8_t,16> unchanged{};
    b.read_at(next.data_at+next.tensors[2].offset,unchanged.data(),unchanged.size());
    need(unchanged==other);
    std::cout<<"rax_format_file_bridge_check=yes mixed_types=yes metadata_preserved=yes offsets=yes"<<std::endl;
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
    check_file_bridge();
    std::cout<<"rax_model_format_check=yes prism_repack=exact_codes_and_scales canonical_trit_words=243"<<std::endl;
}
}
