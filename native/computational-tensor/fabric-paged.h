#pragma once
#include "resident-graph.h"
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <type_traits>

namespace roots::rct::assembly {
// Trusted compiler-side image catalog. Every array is aligned for typed GPU
// access. Layout metadata stays on host; no pointers are stored in the file.
// Version 1 is a local image, not a portable or authenticated archive.
struct ImageRange {std::size_t offset=0,bytes=0;};
struct ImageStream {ImageRange data,desc,offsets;};
struct ImageLayout {
    Shape shape{};
    bool wide=false;
    ImageRange dict,residual;
    ImageStream codes,extra,scales;
    std::size_t bytes=0;
    std::uint64_t fingerprint=0;
};
struct CompiledImage {
    ImageLayout layout;
    std::vector<U8> data;
};
inline std::uint64_t fingerprint(const void* p,std::size_t n){
    // Non-cryptographic corruption detection, not a signature or adversarial
    // integrity guarantee. Expected value is retained by the trusted compiler.
    auto b=static_cast<const U8*>(p);
    std::uint64_t v=14695981039346656037ull;
    for(std::size_t i=0;i<n;++i){v^=b[i];v*=1099511628211ull;}
    return v;
}
template<class T> inline ImageRange append_image(std::vector<U8>& out,const std::vector<T>& v){
    static_assert(std::is_trivially_copyable_v<T>);
    if(v.empty())return {};
    const auto start=(out.size()+7)&~std::size_t(7),n=v.size()*sizeof(T);
    if(start>SIZE_MAX-n)throw std::length_error("RCT image length");
    out.resize(start+n,0);std::memcpy(out.data()+start,v.data(),n);
    return {start,n};
}
inline ImageStream append_image_stream(std::vector<U8>& out,const Stream& s){
    ImageStream r;
    if(s.compressed){
        r.data=append_image(out,s.packed.payload);
        r.desc=append_image(out,s.packed.desc);
        r.offsets=append_image(out,s.packed.offset);
    }else r.data=append_image(out,s.raw);
    return r;
}
inline CompiledImage compile_image(const Object& o){
    // Input is a validated bound RCP-RVQ object, not an external descriptor.
    CompiledImage c;auto& l=c.layout;auto& b=c.data;
    l.shape=o.shape;l.wide=o.scales.wide;
    l.dict=append_image(b,o.dict);l.residual=append_image(b,o.residual);
    l.codes=append_image_stream(b,o.codes);l.extra=append_image_stream(b,o.extra);
    l.scales=append_image_stream(b,o.scales.stream);
    l.bytes=b.size();l.fingerprint=fingerprint(b.data(),b.size());
    return c;
}
inline void save_image(const CompiledImage& c,const std::filesystem::path& path){
    if(c.data.size()!=c.layout.bytes || fingerprint(c.data.data(),c.data.size())!=c.layout.fingerprint)
        throw std::runtime_error("RCT compiled image mismatch");
    std::ofstream f(path,std::ios::binary|std::ios::trunc);
    f.write(reinterpret_cast<const char*>(c.data.data()),std::streamsize(c.data.size()));
    f.close();if(!f)throw std::runtime_error("RCT image write");
}
struct ImageSource {
    std::string version;
    std::filesystem::path path;
    ImageLayout layout;
};
struct PagerMetrics {
    std::uint64_t source_bytes=0,promoted_bytes=0,provider_copy_bytes=0,ram_bytes=0,device_bytes=0;
    std::uint64_t device_hits=0,device_evictions=0,ram_evictions=0;
    std::uint64_t execution_weight_upload_bytes=0,intermediate_transfer_bytes=0;
    std::uint64_t input_bytes=0,output_bytes=0,requests=0,replays=0;
};
struct PagedResult {std::vector<float> output;double device_ms=0;};
class FabricPagedGraph {
    struct Impl;
    std::unique_ptr<Impl> p_;
public:
    FabricPagedGraph(std::vector<ImageSource> sources,std::size_t ram_budget,std::size_t device_budget,std::size_t scratch_budget);
    ~FabricPagedGraph();
    FabricPagedGraph(const FabricPagedGraph&)=delete;
    FabricPagedGraph& operator=(const FabricPagedGraph&)=delete;
    PagedResult run(const std::vector<Stage>& stages,const std::vector<float>& input,unsigned repeats);
    PagerMetrics metrics()const;
    void trim_device();
    void trim_ram();
};
}
