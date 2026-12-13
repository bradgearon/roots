#include "interleave-cuda.cuh"
#include <fstream>
#include <iostream>
#include <sstream>
namespace a=roots::memory::affine;
namespace r=a::interleave;
using a::word;using a::integer;using a::u64;
static void require(bool b,const char* why){if(!b)throw std::runtime_error(why);}
template<class F>static void reject(F f){bool ok=false;try{f();}catch(const std::invalid_argument&){ok=true;}require(ok,"expected RIX1 rejection");}
int main(int argc,char** argv)try{
    require(argc==2,"usage: roots-compressed-interleave-check fixture.rix");
    int devices=0;a::gpu::check(cudaGetDeviceCount(&devices),"RIX1 devices");
    if(!devices)return 77;
    int selected=-1;
    for(int i=0;i<devices;++i){
        cudaDeviceProp p{};a::gpu::check(cudaGetDeviceProperties(&p,i),"RIX1 device props");
        if(std::string(p.name).find("RTX 5080")!=std::string::npos&&p.major==12&&p.minor==0){selected=i;break;}
    }
    if(std::getenv("ROOTS_RCP_REQUIRE_5080"))require(selected>=0,"RIX1 RTX 5080 missing");
    a::gpu::check(cudaSetDevice(selected<0?0:selected),"RIX1 select GPU");
    constexpr word rows=2081,k=4096,tile=128;
    std::vector<std::int32_t> av(k);
    for(word j=0;j<k;++j)av[j]=int(j%17)-8;
    const auto x=a::image::pack(av,-8,0,true);
    std::vector<integer> reference;reference.reserve(rows);
    u64 wire=0,flat=0;word wrapped=0,raw=0;
    {
        std::ofstream file(argv[1],std::ios::binary|std::ios::trunc);
        require(bool(file),"RIX1 fixture open");
        for(word first=0;first<rows;first+=tile){
            const word n=std::min(tile,rows-first);
            std::vector<std::int32_t> v(size_t(n)*k);
            word seed=0x12345678u+first;
            for(word i=0;i<v.size();++i){
                const word block=i/256,lane=i%256;
                seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;
                const word width=1+block%8;
                const word q=first/tile%3==1?seed&((1u<<width)-1):lane%2;
                v[i]=int(q)*3-11;
            }
            auto w=a::image::pack(v,-5,0,true);
            const auto ref=a::matvec(w,n,k,x);
            for(auto y:ref)reference.push_back(y.grid);
            auto rec=r::record::prepare(first,n,k,w,first/tile%5!=4);
            require(rec.decode().payload()==w.payload(),"RIX1 outer lossless parity");
            rec.write(file);wire+=rec.wire_bytes();flat+=rec.flat_bytes();
            if(rec.wrapped())++wrapped;else ++raw;
        }
        file.flush();require(bool(file),"RIX1 fixture flush");
    }
    require(wrapped&&raw&&wire<flat,"RIX1 wrapper and raw routes");
    std::vector<r::record> records;
    {
        std::ifstream in(argv[1],std::ios::binary);
        for(word first=0;first<rows;){
            auto rec=r::record::read(in,first,k,64*1024*1024);
            require(rec.rows()<=rows-first,"RIX1 record extent");
            first+=rec.rows();records.push_back(std::move(rec));
        }
        require(in.peek()==std::char_traits<char>::eof(),"RIX1 trailing data");
    }
    {
        std::ostringstream s(std::ios::binary|std::ios::out);
        records.front().write(s);auto blob=s.str();
        reject([&]{std::istringstream in(blob);(void)r::record::read(in,1,k,64*1024*1024);});
        reject([&]{std::istringstream in(blob);(void)r::record::read(in,0,k,0);});
        blob.back()^=1;
        reject([&]{std::istringstream in(blob);(void)r::record::read(in,0,k,64*1024*1024);});
    }
    r::session session(records,x,rows,2);
    std::cout<<"rix_fixture=yes rows="<<rows<<" k="<<k<<" chunks="<<records.size()
             <<" wrapped_chunks="<<wrapped<<" raw_chunks="<<raw<<" storage_payload_bytes="<<wire
             <<" inner_packed_bytes="<<flat<<" pinned_reserved_bytes="<<session.pinned_bytes()
             <<" gpu_reserved_bytes="<<session.device_reserved_bytes()<<" validated=yes\n";
    for(auto m:{r::mode::host_unwrap,r::mode::device_unwrap,r::mode::mixed_cpu_gpu}){
        for(unsigned slots:{1u,2u}){
            std::vector<double> times;r::report last;
            for(int i=0;i<7;++i){
                auto run=session.execute(records,m,slots);
                require(run.result==reference&&run.exponent==-13&&run.absolute_error==0,"RIX1 all-route exact parity");
                require(run.cpu_chunks+run.gpu_chunks==records.size(),"RIX1 chunk coverage");
                if(m==r::mode::host_unwrap)require(run.weight_h2d==flat,"RIX1 host byte accounting");
                if(m==r::mode::device_unwrap)require(run.weight_h2d==wire,"RIX1 device byte accounting");
                if(m==r::mode::mixed_cpu_gpu)require(run.cpu_chunks&&run.gpu_chunks&&run.cpu_result_h2d>0&&run.weight_h2d<wire,"RIX1 mixed route accounting");
                if(i>=2)times.push_back(run.wall_ms);
                last=std::move(run);
            }
            std::sort(times.begin(),times.end());
            std::cout<<"rix_interleave=yes policy="<<(m==r::mode::host_unwrap?"host_unwrap":m==r::mode::device_unwrap?"device_unwrap":"mixed_cpu_gpu")
                     <<" slots="<<slots<<" median_ms="<<times[times.size()/2]<<" weight_h2d="<<last.weight_h2d
                     <<" cpu_result_h2d="<<last.cpu_result_h2d<<" final_d2h_excluded="<<last.final_d2h
                     <<" host_unwrapped_bytes="<<last.host_unwrapped_bytes<<" device_unwrapped_bytes="<<last.device_unwrapped_bytes
                     <<" cpu_chunks="<<last.cpu_chunks<<" gpu_chunks="<<last.gpu_chunks
                     <<" dense_weight_materializations=0 exact_parity=yes validated=yes\n";
        }
    }
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
