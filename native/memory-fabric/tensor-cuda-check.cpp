#include "tensor-cuda-executor.h"
#include <iostream>
#include <iomanip>
#include <algorithm>
using namespace roots::memory;
namespace t=compute::tensor;
using t::op;
static void require(bool ok){if(!ok)throw std::runtime_error("CUDA tensor check failed");}
template<class F>static void rejects(F fn){bool ok=false;try{fn();}catch(const std::exception&){ok=true;}require(ok);}
static t::view view(uint64_t id,uint64_t n,uint64_t off=0,t::dtype type=t::dtype::f32){return {{id,off,n*4},type,1,{n,0,0,0}};}
static t::host_binding host(uint64_t id,std::vector<float>& v){return {id,reinterpret_cast<unsigned char*>(v.data()),v.size()*4};}
static void close(float a,float b){require(std::abs(a-b)<=2e-5f*(1+std::abs(b)));}
int main(int argc,char** argv){
    int devices=0;if(cuInit(0)!=CUDA_SUCCESS||cuDeviceGetCount(&devices)!=CUDA_SUCCESS||!devices)return 77;
    try{
        const uint64_t mib=argc==2?std::stoull(argv[1]):0;
        if(argc>2||mib>1024||(argc==2&&!mib))throw std::invalid_argument("benchmark MiB 1..1024");
        auto ctx=std::make_shared<native_cuda_context>();
        const uint64_t n=mib?mib*1024*1024/4:257;
        fabric f;f.add_device("gpu",std::make_shared<native_cuda_provider>(ctx,false),3*n*4+4096);
        auto a=f.allocate("gpu",n*4),b=f.allocate("gpu",n*4),d=f.allocate("gpu",n*4),s=f.allocate("gpu",4);
        std::vector<t::cuda_binding> binds{{1,a,n*4,false},{2,b,n*4,false},{3,d,n*4,true},{4,s,4,true}};
        t::cuda_executor exec(ctx);
        // Bounded host staging, independent of measured resident execution.
        const uint64_t chunk=std::min<uint64_t>(n,65536);
        std::vector<float> ha(chunk,2),hb(chunk,3),hd(chunk),hs(1);
        for(uint64_t at=0;at<n;at+=chunk){
            auto count=std::min<uint64_t>(chunk,n-at);
            f.upload(fabric::offset(a,at*4),ha.data(),host_size(count*4));
            f.upload(fabric::offset(b,at*4),hb.data(),host_size(count*4));
        }
        if(!mib){
            t::program p{{view(1,n),view(2,n),view(3,n),view(4,1)},{
                {op::add,2,0,1},{op::scale,2,2,t::none,0.5f},{op::exp,2,2},
                {op::log,2,2},{op::rsqrt,2,2},{op::relu,2,2},{op::sum,3,2}}};
            auto cpu=t::execute_reference(p,{host(1,ha),host(2,hb),host(3,hd),host(4,hs)});
            require(cpu.passes==2);
            for(auto route:{t::cuda_route::interpreter,t::cuda_route::compiled,t::cuda_route::automatic}){
                auto stats=exec.execute(f,p,binds,route);
                require(stats.launches==2&&stats.payload_h2d==0&&stats.payload_d2h==0);
                std::vector<float> actual(n);float sum=0;
                f.download(d,actual.data(),host_size(n*4));f.download(s,&sum,4);
                for(size_t k=0;k<actual.size();++k)close(actual[k],hd[k]);close(sum,hs[0]);
            }
            // Remaining primitive ops and native copy preserve input bit patterns.
            p.code={{op::copy,2,0},{op::mul,2,2,1},{op::div,2,2,1},{op::sub,2,2,0},{op::fill,2,t::none,t::none,7}};
            exec.execute(f,p,binds,t::cuda_route::interpreter);
            float x=0;f.download(d,&x,4);require(x==7);
            p.registers[0].type=t::dtype::u32;p.registers[2].type=t::dtype::u32;p.code={{op::copy,2,0}};
            uint32_t raw=0xdeadbeef,copy=0;f.upload(a,&raw,4);
            exec.execute(f,p,binds);f.download(d,&copy,4);require(copy==raw);
            auto bad=binds;bad[2].writable=false;rejects([&]{exec.execute(f,p,bad);});
            bad=binds;bad[2].base=a;rejects([&]{exec.execute(f,p,bad);});
            bad=binds;bad[2].extent=4;rejects([&]{exec.execute(f,p,bad);});
            f.download(d,&copy,4);require(copy==raw);
            // 5001 instructions on 257 elements: no JIT for oversized passes.
            t::program chain{{view(3,n)},{{op::fill,0,t::none,t::none,1}}};
            for(int i=0;i<5000;++i)chain.code.push_back({op::scale,0,0,t::none,1});
            auto large=exec.execute(f,chain,binds,t::cuda_route::interpreter);
            require(large.launches==1&&large.instructions==5001);
            f.download(d,&x,4);require(x==1);
            // Fresh pattern promotes on second automatic submission.
            chain.code={{op::fill,0,t::none,t::none,8},{op::scale,0,0,t::none,0.25f}};
            auto first=exec.execute(f,chain,binds),second=exec.execute(f,chain,binds),third=exec.execute(f,chain,binds);
            require(first.interpreted==1&&second.compiled==1&&second.jit_misses==1&&third.jit_hits==1);
            f.download(d,&x,4);require(x==2);
            std::cout<<"resident CUDA tensor parity, 5001 instructions, adaptive JIT, validation passed\n";
        }else{
            // Max work is 2^28 element-ops per program: large tensors are
            // processed in bounded disjoint chunks, never host materialized.
            const uint64_t tile=uint64_t(1)<<26;
            for(int mode=0;mode<3;++mode){
                auto route=mode==2?t::cuda_route::compiled:t::cuda_route::interpreter;
                for(int trial=0;trial<4;++trial){
                    t::cuda_stats total;
                    for(uint64_t at=0;at<n;at+=tile){
                        auto count=std::min<uint64_t>(tile,n-at);
                        t::program p{{view(1,count,at*4),view(2,count,at*4),view(3,count,at*4)},
                            {{op::add,2,0,1},{op::scale,2,2,t::none,0.5f},{op::relu,2,2}}};
                        auto q=exec.execute(f,p,binds,route,mode!=0);
                        total.launches+=q.launches;total.kernel_ms+=q.kernel_ms;total.wall_ms+=q.wall_ms;
                        total.jit_ms+=q.jit_ms;total.jit_hits+=q.jit_hits;total.jit_misses+=q.jit_misses;
                        total.logical_bytes+=q.logical_bytes;total.metadata_bytes+=q.metadata_bytes;
                        require(q.payload_h2d==0&&q.payload_d2h==0);
                    }
                    // Full result validation outside the reported compute interval.
                    for(uint64_t at=0;at<n;at+=chunk){
                        auto count=std::min<uint64_t>(chunk,n-at);
                        f.download(fabric::offset(d,at*4),hd.data(),host_size(count*4));
                        for(uint64_t i=0;i<count;++i)require(hd[i]==2.5f);
                    }
                    std::cout<<std::fixed<<std::setprecision(4)<<"mib="<<mib<<" mode="
                        <<(mode==0?"unfused":mode==1?"interpreter":"compiled")<<" trial="<<trial
                        <<" launches="<<total.launches<<" kernel_ms="<<total.kernel_ms<<" wall_ms="<<total.wall_ms
                        <<" logical_GBps="<<(total.kernel_ms>0?total.logical_bytes/total.kernel_ms/1e6:0)
                        <<" useful_GBps="<<(total.kernel_ms>0?double(n)*12/total.kernel_ms/1e6:0)
                        <<" metadata_bytes="<<total.metadata_bytes<<" jit_ms="<<total.jit_ms
                        <<" jit_hits="<<total.jit_hits<<" jit_misses="<<total.jit_misses
                        <<" payload_h2d=0 payload_d2h=0 verification_d2h="<<n*4<<" validated=yes\n";
                }
            }
        }
        f.release(s);f.release(d);f.release(b);f.release(a);return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}
