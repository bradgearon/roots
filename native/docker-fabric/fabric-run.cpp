#include "container-assembly.h"
#include "../linux-fabric-pager/runtime-cuda-provider.h"
#include <fstream>
#include <iomanip>
using namespace roots::memory;
namespace ca=roots::memory::container_assembly;
using clock_type=std::chrono::steady_clock;
static std::string source(const char* path){
    std::ifstream f(path,std::ios::binary|std::ios::ate);
    const auto n=f.tellg();
    if(n<=0||n>static_cast<std::streamoff>(ca::max_source))throw std::runtime_error("source unavailable or too large");
    std::string s(static_cast<size_t>(n),'\0');f.seekg(0);
    if(!f.read(s.data(),static_cast<std::streamsize>(s.size())))throw std::runtime_error("source read failed");
    return s;
}
static void execute(const ca::plan& p,uint64_t budget){
    fabric memory;memory.add_device("cuda0",std::make_shared<cuda_provider>(),budget);
    std::unordered_map<std::string,address> objects;
    auto get=[&](const std::string& name){return objects.at(name);};
    using router=linux_execution_router;
    for(const auto& c:p.commands){
        try{
            auto start=clock_type::now();std::ostringstream metrics;
            switch(c.code){
            case ca::op::alloc: {
                auto h=memory.allocate("cuda0",c.size);objects.emplace(c.x,h);break;
            }
            case ca::op::fill:
                memory.with_allocation(get(c.x),c.size,[&](allocation& a,bytes off,bytes n){
                    dynamic_cast<cuda_allocation&>(a).fill_u32(off,n,static_cast<uint32_t>(c.value));
                });break;
            case ca::op::exec:case ca::op::sum:{
                router::request req;
                if(c.code==ca::op::exec){
                    auto fused=assembly::compile(c.instructions);req.op=router::operation::affine_u32;
                    req.multiplier=fused.mul;req.addend=fused.add;
                }else req.op=router::operation::sum_u32;
                router::native_result r;
                memory.with_allocations({{fabric::offset(get(c.x),c.offset),c.size,c.code==ca::op::exec}},[&](const std::vector<fabric::native_span>& spans){
                    const auto& s=spans.front();r=dynamic_cast<cuda_allocation&>(*s.data).fused(s.offset,s.length,req);
                });
                if(c.code==ca::op::sum&&r.scalar!=c.value)throw std::runtime_error("sum mismatch");
                metrics<<" route=native instructions="<<c.instructions.size()<<" kernel_launches="<<r.launches
                       <<" cache_hit="<<(r.cache_hit?"yes":"no")<<" setup_ms="<<r.setup_ms<<" kernel_ms="<<r.execution_ms;
                if(c.code==ca::op::sum)metrics<<" result="<<r.scalar<<" result_bytes=8";
                break;
            }
            case ca::op::gemm:{
                cuda_allocation::matrix_execution r;
                memory.with_allocations({{get(c.x),c.shape.a_bytes(),false},{get(c.y),c.shape.b_bytes(),false},{get(c.z),c.shape.c_bytes(),true}},
                    [&](const std::vector<fabric::native_span>& s){
                        r=cuda_allocation::gemm(dynamic_cast<cuda_allocation&>(*s[0].data),s[0].offset,
                            dynamic_cast<cuda_allocation&>(*s[1].data),s[1].offset,
                            dynamic_cast<cuda_allocation&>(*s[2].data),s[2].offset,c.shape,c.route);
                    });
                if(c.route==assembly::matrix_route::tensor&&!r.tensor)throw std::runtime_error("tensor route required");
                metrics<<" route="<<(r.tensor?"tensor":"scalar")<<" cache_hit="<<(r.cache_hit?"yes":"no")
                       <<" kernel_launches=1 setup_ms="<<r.setup_ms<<" kernel_ms="<<r.kernel_ms<<" tensor_jit_error="<<r.tensor_jit_error;
                break;
            }
            case ca::op::check:{
                std::vector<uint32_t> scratch(256*1024);
                auto h=fabric::offset(get(c.x),c.offset);
                for(bytes at=0;at<c.size;){
                    auto n=std::min<bytes>(scratch.size()*sizeof(uint32_t),c.size-at);
                    memory.download(fabric::offset(h,at),scratch.data(),host_size(n));
                    for(size_t i=0;i<n/4;++i)if(scratch[i]!=c.value)throw std::runtime_error("word mismatch at "+std::to_string(at/4+i));
                    at+=n;
                }
                metrics<<" validated=yes readback_bytes="<<c.size;break;
            }
            case ca::op::free:{
                auto r=memory.release_and_trim(get(c.x));objects.erase(c.x);
                metrics<<" logical_released="<<r.logical_released<<" cached_capacity_trimmed="<<r.cached_capacity_trimmed;break;
            }
            }
            std::cout<<"line="<<c.line<<" object="<<c.x<<metrics.str()
                     <<" offset_bytes="<<c.offset<<" range_bytes="<<c.size<<" elapsed_ms="<<std::chrono::duration<double,std::milli>(clock_type::now()-start).count()
                     <<" allocated_bytes="<<memory.stats("cuda0").allocated<<'\n';
        }catch(const std::exception& e){throw std::runtime_error("line "+std::to_string(c.line)+": "+e.what());}
    }
    if(!objects.empty()||memory.stats("cuda0").allocated)throw std::runtime_error("allocation leak");
    std::cout<<"validated=yes allocated_bytes=0\n";
}
int main(int argc,char** argv){
    try{
        bool validate=argc>1&&std::string_view(argv[1])=="--validate";int at=validate?2:1;
        if(argc<at+1||argc>at+2)throw std::invalid_argument("usage: fabric-run [--validate] FILE [BUDGET_MIB]");
        auto budget=argc==at+2?ca::number(argv[at+1],4096):1024;
        auto p=ca::compile(source(argv[at]),budget*ca::mib);
        std::cout<<"commands="<<p.commands.size()<<" expanded_instructions="<<p.expanded<<" peak_bytes="<<p.peak_bytes<<'\n';
        if(!validate)execute(p,budget*ca::mib);
        else std::cout<<"validated=source-only\n";
        return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
