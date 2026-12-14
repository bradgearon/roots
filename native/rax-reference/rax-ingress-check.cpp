// Qualification bridge: physically compact RootsMap -> RCP1/raw DMA ->
// original packed quant bytes -> existing RAX projection. Not a live decoder.
#include "../memory-fabric/rootsmap-reader.h"
#include "../memory-fabric/transfer-compression/compression-assembly.h"
#include "rax-runtime.h"
#include "qk-ingress.h"
#include "gguf.h"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>
extern "C" cudaError_t roots_rcp1_unpack_device(const void*,void*,unsigned,unsigned,cudaStream_t);
namespace mem=roots::memory;
namespace ss=mem::striped;
namespace rcp=mem::compression;
namespace rt=roots::rax2::runtime;
namespace qk=roots::rax2::qk_ingress;
extern "C" cudaError_t roots_qk_unpack_device(const void*,void*,unsigned,unsigned,cudaStream_t);
using clock_type=std::chrono::steady_clock;
static void need(bool ok,const char* msg){if(!ok)throw std::runtime_error(msg);}
static void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
static double ms(clock_type::time_point a){return std::chrono::duration<double,std::milli>(clock_type::now()-a).count();}
struct Device{
    void* p=nullptr;
    explicit Device(size_t n){ck(cudaMalloc(&p,std::max<size_t>(1,n)));}
    ~Device(){if(p)cudaFree(p);}
    Device(const Device&)=delete;Device& operator=(const Device&)=delete;
};
struct Pinned{
    void* p=nullptr;
    explicit Pinned(size_t n){ck(cudaMallocHost(&p,std::max<size_t>(1,n)));}
    ~Pinned(){if(p)cudaFreeHost(p);}
    Pinned(const Pinned&)=delete;Pinned& operator=(const Pinned&)=delete;
};
struct Stream{
    cudaStream_t p=nullptr;
    Stream(){ck(cudaStreamCreateWithFlags(&p,cudaStreamNonBlocking));}
    ~Stream(){if(p){cudaStreamSynchronize(p);cudaStreamDestroy(p);}}
    Stream(const Stream&)=delete;Stream& operator=(const Stream&)=delete;
};
struct Matrix{
    std::string name;
    unsigned type=0,rows=0,cols=0;
    mem::bytes at=0,n=0;
    rt::Plan ordered{},paired{};
};
static bool live(const ss::packed_layout& map,mem::bytes at,mem::bytes n){
    if(!n||at>map.logical.size||n>map.logical.size-at)return false;
    for(auto i=at/map.block;i<=(at+n-1)/map.block;++i)
        if(map.zeros.at(size_t(i)))return false;
    return true;
}
static Matrix select_matrix(const std::filesystem::path& base,const ss::packed_layout& map,const std::string& name){
    gguf_init_params params{};params.no_alloc=true;params.ctx=nullptr;
    const auto path=base.string();
    std::unique_ptr<gguf_context,decltype(&gguf_free)> g(gguf_init_from_file(path.c_str(),params),gguf_free);
    need(bool(g),"GGUF metadata");
    Matrix best{};
    for(int64_t t=0;t<gguf_get_n_tensors(g.get());++t){
        const auto* tensor=gguf_get_tensor_name(g.get(),t);
        const auto* ne=gguf_get_tensor_ne(g.get(),t);
        const unsigned type=unsigned(gguf_get_tensor_type(g.get(),t));
        if(!tensor||!ne||(!name.empty()&&name!=tensor)||(type!=12&&type!=13)||
            ne[0]<=0||ne[0]>65536||ne[1]<=0||ne[1]>65536||ne[2]!=1||ne[3]!=1)continue;
        rt::Plan whole{},ordered{},paired{};
        if(!rt::prepare(whole,type,unsigned(ne[1]),unsigned(ne[0]),1,rt::Route::q8_1_ordered))continue;
        if(whole.weight_bytes!=gguf_get_tensor_size(g.get(),t))continue;
        unsigned rows=unsigned(std::min<int64_t>(ne[1],4096));
        if(!rt::prepare(ordered,type,rows,unsigned(ne[0]),1,rt::Route::q8_1_ordered)||
           !rt::prepare(paired,type,rows,unsigned(ne[0]),1,rt::Route::q8_1_paired))continue;
        const auto off=gguf_get_tensor_offset(g.get(),t),data=gguf_get_data_offset(g.get());
        if(data>map.logical.size||off>map.logical.size-data)continue;
        const auto at=mem::bytes(data)+off,n=mem::bytes(ordered.weight_bytes);
        if(n>64*ss::mib||n%4||!live(map,at,n))continue;
        if(n>best.n)best={tensor,type,rows,unsigned(ne[0]),at,n,ordered,paired};
    }
    need(best.n!=0,"no live Q4_K/Q5_K matrix sample");return best;
}
static void qualify(const Matrix& m,const unsigned char* bytes,const char* label){
    const size_t n=size_t(m.n);
    std::vector<rcp::word> words(n/4);std::memcpy(words.data(),bytes,n);
    const auto pack_begin=clock_type::now();
    auto image=rcp::execute(rcp::pack_u32{unsigned(words.size())},words);
    const auto pack_ms=ms(pack_begin);
    const auto pages=unsigned(image.desc.size());
    auto decoded=rcp::execute(rcp::unpack_u32{0,pages},image);
    need(decoded==words,"RCP1 CPU byte parity");
    const size_t stored=size_t(image.bytes());
    Pinned packed(stored),raw(n);
    std::memcpy(raw.p,bytes,n);
    auto* p=static_cast<unsigned char*>(packed.p);
    const auto descriptors=image.desc.size()*sizeof(rcp::page_desc),offsets=image.offset.size()*sizeof(rcp::word);
    need(descriptors+offsets+image.payload.size()*4==stored,"RCP1 encoded extent");
    std::memcpy(p,image.desc.data(),descriptors);std::memcpy(p+descriptors,image.offset.data(),offsets);
    if(!image.payload.empty())std::memcpy(p+descriptors+offsets,image.payload.data(),image.payload.size()*4);
    Device input(size_t(m.cols)*4),out1(size_t(m.rows)*4),out2(size_t(m.rows)*4),
        work(std::max(m.ordered.workspace_bytes,m.paired.workspace_bytes)),raw_device(n),packed_device(stored),restored(n);
    Stream stream;
    std::vector<float> x(m.cols);
    for(unsigned i=0;i<m.cols;++i)x[i]=float(int(i%31)-15)/16.0f;
    ck(cudaMemcpyAsync(input.p,x.data(),x.size()*4,cudaMemcpyHostToDevice,stream.p));
    ck(cudaStreamSynchronize(stream.p));
    constexpr unsigned repeat=5;
    double raw_ms=0,compressed_ms=0;
    for(unsigned i=0;i<repeat;++i){
        auto t=clock_type::now();
        ck(cudaMemcpyAsync(raw_device.p,raw.p,n,cudaMemcpyHostToDevice,stream.p));
        ck(cudaStreamSynchronize(stream.p));raw_ms+=ms(t);
        t=clock_type::now();
        ck(cudaMemcpyAsync(packed_device.p,packed.p,stored,cudaMemcpyHostToDevice,stream.p));
        ck(roots_rcp1_unpack_device(packed_device.p,restored.p,unsigned(words.size()),pages,stream.p));
        ck(cudaStreamSynchronize(stream.p));compressed_ms+=ms(t);
    }
    std::vector<unsigned char> roundtrip(n);
    ck(cudaMemcpy(roundtrip.data(),restored.p,n,cudaMemcpyDeviceToHost));
    need(!std::memcmp(roundtrip.data(),bytes,n),"RCP1 GPU byte parity");
    auto project=[&](const rt::Plan& plan,Device& weights,Device& output){
        ck(rt::submit(plan,0,weights.p,plan.weight_bytes,static_cast<float*>(input.p),x.size()*4,
            static_cast<float*>(output.p),size_t(m.rows)*4,work.p,plan.workspace_bytes,stream.p));
    };
    project(m.ordered,raw_device,out1);project(m.ordered,restored,out2);
    ck(cudaStreamSynchronize(stream.p));
    std::vector<float> a(m.rows),b(m.rows);
    ck(cudaMemcpy(a.data(),out1.p,a.size()*4,cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(b.data(),out2.p,b.size()*4,cudaMemcpyDeviceToHost));
    for(float v:a)need(std::isfinite(v),"nonfinite projection");
    need(!std::memcmp(a.data(),b.data(),a.size()*4),"RAX raw/compressed projection parity");
    project(m.paired,restored,out2);ck(cudaStreamSynchronize(stream.p));
    ck(cudaMemcpy(b.data(),out2.p,b.size()*4,cudaMemcpyDeviceToHost));
    need(!std::memcmp(a.data(),b.data(),a.size()*4),"RAX ordered/paired projection parity");
    double ordered_ms=0,paired_ms=0;
    constexpr unsigned projections=50;
    for(unsigned i=0;i<projections;++i){
        auto t=clock_type::now();project(m.ordered,raw_device,out1);ck(cudaStreamSynchronize(stream.p));ordered_ms+=ms(t);
        t=clock_type::now();project(m.paired,restored,out2);ck(cudaStreamSynchronize(stream.p));paired_ms+=ms(t);
    }
    std::cout<<"rax_ingress_qualified=yes fixture="<<label<<" original_bytes="<<n
        <<" rcp1_bytes="<<stored<<" selected_bytes="<<std::min(n,stored)
        <<" selected_transfer="<<(stored<n?"rcp1":"raw")<<" cpu_pack_ms="<<pack_ms
        <<" raw_dma_ms="<<raw_ms/repeat<<" forced_rcp1_dma_unpack_ms="<<compressed_ms/repeat
        <<" ordered_projection_ms="<<ordered_ms/projections<<" paired_projection_ms="<<paired_ms/projections
        <<" gpu_byte_parity=yes projection_bitwise=yes dense_fp32_weights=no live_decoder=no\n";
    const auto qbegin=clock_type::now();
    const auto qi=qk::pack(m.type,bytes,n);
    const double qpack_ms=ms(qbegin);
    const auto host=qk::unpack(qi);
    need(host.size()==n&&!std::memcmp(host.data(),bytes,n),"RQK1 CPU byte parity");
    Pinned qhost(qi.bytes());Device qdevice(qi.bytes());
    std::memcpy(qhost.p,qi.words.data(),qi.bytes());
    auto raw_copy=[&](){
        ck(cudaMemcpyAsync(raw_device.p,raw.p,n,cudaMemcpyHostToDevice,stream.p));
        ck(cudaStreamSynchronize(stream.p));
    };
    auto qcopy=[&](){
        ck(cudaMemcpyAsync(qdevice.p,qhost.p,qi.bytes(),cudaMemcpyHostToDevice,stream.p));
        ck(roots_qk_unpack_device(qdevice.p,restored.p,m.type,qi.blocks,stream.p));
        ck(cudaStreamSynchronize(stream.p));
    };
    raw_copy();qcopy();
    std::vector<double> raw_samples,q_samples;
    for(unsigned i=0;i<9;++i){
        auto measure=[&](auto&& copy,std::vector<double>& samples){
            const auto t=clock_type::now();copy();samples.push_back(ms(t));
        };
        if(i%2){measure(qcopy,q_samples);measure(raw_copy,raw_samples);}
        else{measure(raw_copy,raw_samples);measure(qcopy,q_samples);}
    }
    std::sort(raw_samples.begin(),raw_samples.end());std::sort(q_samples.begin(),q_samples.end());
    ck(cudaMemcpy(roundtrip.data(),restored.p,n,cudaMemcpyDeviceToHost));
    need(!std::memcmp(roundtrip.data(),bytes,n),"RQK1 GPU byte parity");
    project(m.paired,raw_device,out1);project(m.paired,restored,out2);
    ck(cudaStreamSynchronize(stream.p));
    ck(cudaMemcpy(a.data(),out1.p,a.size()*4,cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(b.data(),out2.p,b.size()*4,cudaMemcpyDeviceToHost));
    need(!std::memcmp(a.data(),b.data(),a.size()*4),"RQK1 RAX projection parity");
    const auto raw_med=raw_samples[4],q_med=q_samples[4];
    std::cout<<"rax_qk_ingress_qualified=yes fixture="<<label<<" tensor="<<m.name
        <<" type="<<m.type<<" original_bytes="<<n<<" rqk1_bytes="<<qi.bytes()
        <<" rcp1_bytes="<<stored<<" quant_code_bytes="<<size_t(qi.blocks)*(qk::block_bytes(m.type)-16)
        <<" saving_pct="<<(100.0*(1.0-double(qi.bytes())/n))
        <<" cpu_pack_ms="<<qpack_ms<<" raw_dma_median_ms="<<raw_med
        <<" rqk1_dma_unpack_median_ms="<<q_med<<" transfer_speedup="<<raw_med/q_med
        <<" size_preferred="<<(qi.bytes()<n?"rqk1":"raw")
        <<" latency_preferred="<<(q_med<raw_med?"rqk1":"raw")
        <<" samples=9 cpu_byte_parity=yes gpu_byte_parity=yes projection_bitwise=yes live_decoder=no\n";
}
int main(int argc,char** argv)try{
    need(argc==3||argc==4,"usage: rax-ingress-check PACKED_MAP COMPACT_BASE.gguf [TENSOR]");
    ck(cudaSetDevice(0));
    const auto map=ss::read_packed_map(std::filesystem::u8path(argv[1]));
    const auto base=std::filesystem::u8path(argv[2]);
    need(std::filesystem::file_size(base)==map.logical.size,"compact base size");
    const auto m=select_matrix(base,map,argc==4?argv[3]:"");
    ss::scratch data(m.n),reference(m.n);
    mem::rootsmap_reader reader(map,true,true,8,8*ss::mib);
    const auto begin=clock_type::now();
    reader.read_at(m.at,data.data(),size_t(m.n),nullptr,nullptr,map.zeros.data(),map.block,map.zeros.size());
    const auto read_ms=ms(begin);
    ss::file original(base,false);
    original.read(m.at,reference.data(),size_t(m.n));
    need(reader.read_bytes()==m.n&&!std::memcmp(data.data(),reference.data(),size_t(m.n)),"packed map tensor byte parity");
    std::cout<<"rax_ingress_source=yes tensor="<<m.name<<" type="<<m.type<<" rows="<<m.rows<<" cols="<<m.cols
        <<" logical_offset="<<m.at<<" read_bytes="<<m.n<<" rootsmap_read_ms="<<read_ms<<" local_reference_parity=yes\n";
    qualify(m,data.data(),"actual_tensor");
    // A compressible, valid all-zero quant matrix forces the compressed
    // branch even when real quantization codes are effectively incompressible.
    std::memset(reference.data(),0,size_t(m.n));
    qualify(m,reference.data(),"synthetic_zero_quant");
    return 0;
}catch(const std::exception& e){std::cerr<<"rax-ingress-check: "<<e.what()<<"\n";return 1;}
