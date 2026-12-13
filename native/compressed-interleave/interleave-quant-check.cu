#include "interleave-cuda.cuh"
#include "../memory-fabric/transfer-compression/affine-rate-distortion.h"
#include <fstream>
#include <iomanip>
#include <iostream>
namespace a=roots::memory::affine;
namespace r=a::interleave;
using a::word;using a::integer;using a::u64;
static void require(bool b,const char* why){if(!b)throw std::runtime_error(why);}
int main(int argc,char** argv)try{
    require(argc==4,"usage: roots-rix-quant-check tile.bin type source_bytes");
    std::ifstream f(argv[1],std::ios::binary|std::ios::ate);
    require(bool(f),"quant tile open");
    const auto length=f.tellg();f.seekg(0);
    word rows=0,k=0;
    require(bool(f.read(reinterpret_cast<char*>(&rows),4).read(reinterpret_cast<char*>(&k),4)),"quant tile header");
    require(rows&&rows<=256&&k&&k<=4096&&k%256==0&&length==std::streamoff(8+u64(rows)*k*4),"quant tile extent");
    std::vector<float> source(size_t(rows)*k);
    require(bool(f.read(reinterpret_cast<char*>(source.data()),std::streamsize(source.size()*4))),"quant tile read");
    const u64 source_bytes=std::stoull(argv[3]);
    int devices=0;a::gpu::check(cudaGetDeviceCount(&devices),"quant GPU count");
    int gpu=-1;
    for(int i=0;i<devices;++i){
        cudaDeviceProp p{};a::gpu::check(cudaGetDeviceProperties(&p,i),"quant device");
        if(std::string(p.name).find("RTX 5080")!=std::string::npos&&p.major==12&&p.minor==0){gpu=i;break;}
    }
    require(gpu>=0,"RTX 5080 not found");a::gpu::check(cudaSetDevice(gpu),"quant GPU select");
    std::vector<std::int32_t> activation(k);
    for(word i=0;i<k;++i)activation[i]=int(i%251)-125;
    auto x=a::image::pack(activation,-12,0,true);
    std::vector<double> original(rows);
    double norm=0;
    for(word i=0;i<rows;++i){
        for(word j=0;j<k;++j)original[i]+=double(source[size_t(i)*k+j])*std::ldexp(double(activation[j]),-12);
        norm+=original[i]*original[i];
    }
    // A single shared exponent per tile. All rows are encoded once,
    // and row chunks slice the packed descriptors, never re-quantize.
    a::rate_plan planner(source,{.05,.20,1u<<20,true});
    unsigned accepted=0;
    for(double target:{.01,.025,.05}){
        std::optional<a::rate_image> encoded;
        try{encoded=planner.encode(source,target);}
        catch(const std::invalid_argument& e){
            std::cout<<"rix_quant_profile=reject type="<<argv[2]<<" target="<<target<<" reason="<<e.what()<<'\n';continue;
        }
        const auto& w=encoded->encoded.tensor;
        const auto ref=a::matvec(w,rows,k,x);
        std::vector<integer> expected;expected.reserve(rows);
        for(auto y:ref)expected.push_back(y.grid);
        std::vector<r::record> records;
        u64 wire=0,inner=0;
        for(word first=0;first<rows;first+=32){
            const word n=std::min<word>(32,rows-first),b0=first*(k/256),b1=(first+n)*(k/256);
            std::vector<a::descriptor> d(w.descriptors().begin()+b0,w.descriptors().begin()+b1);
            const word begin=d.front().offset,end=b1==w.descriptors().size()?word(w.payload().size()):w.descriptors()[b1].offset;
            for(auto& e:d)e.offset-=begin;
            std::vector<word> p(w.payload().begin()+begin,w.payload().begin()+end);
            auto tile=a::image::from_packed(n*k,w.transform().get().exponent,w.transform().error_bound(),std::move(d),std::move(p));
            auto record=r::record::prepare(first,n,k,tile);
            wire+=record.wire_bytes();inner+=record.flat_bytes();
            records.push_back(std::move(record));
        }
        r::session session(records,x,rows,2);
        double sse=0,max_error=0;
        for(word i=0;i<rows;++i){
            const double diff=std::fabs(ref[i].real()-original[i]);sse+=diff*diff;max_error=std::max(max_error,diff);
        }
        for(auto mode:{r::mode::host_unwrap,r::mode::device_unwrap,r::mode::mixed_cpu_gpu}){
            std::vector<double> times;r::report last;
            for(int i=0;i<5;++i){
                auto got=session.execute(records,mode,2);
                require(got.result==expected&&got.exponent==ref.front().exponent,"quant tile CPU/GPU exact encoded parity");
                require(max_error<=got.absolute_error+1e-10*(1+max_error),"quant tile error envelope");
                if(i>=1)times.push_back(got.wall_ms);
                last=std::move(got);
            }
            std::sort(times.begin(),times.end());
            std::cout<<std::setprecision(8)<<"rix_quant_profile=accept type="<<argv[2]<<" target="<<target
                <<" policy="<<(mode==r::mode::host_unwrap?"host":mode==r::mode::device_unwrap?"device":"mixed")
                <<" source_bytes="<<source_bytes<<" inner_bytes="<<inner<<" wire_bytes="<<wire
                <<" ratio_vs_source="<<double(source_bytes)/wire<<" measured_weight_nrmse="<<encoded->weight_nrmse
                <<" output_nrmse="<<(norm>0?std::sqrt(sse/norm):sse==0?0:1e300)
                <<" absolute_bound="<<last.absolute_error<<" median_ms="<<times[times.size()/2]
                <<" h2d_bytes="<<last.weight_h2d+last.cpu_result_h2d<<" exact_encoded_parity=yes validated=yes\n";
        }
        ++accepted;
    }
    // Conversion is optional: smaller source quants may be more compact
    // than RAC1, or may not satisfy the requested error budget.
    std::cout<<"rix_quant_summary=yes type="<<argv[2]<<" accepted_profiles="<<accepted<<" fallback_original="<<(accepted?"available":"required")<<"\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
