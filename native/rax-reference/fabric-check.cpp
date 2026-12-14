// Real packed expert regions through the existing immutable memory fabric.
// This standalone fixture is not live decoder paging. It borrows the
// existing fabric regions and executes the indirect routed primitive.
#include "rax-runtime.h"
#include "../memory-fabric/native-cuda-provider.h"
#include <bit>
#include <cmath>
#include <iostream>
#include <set>
#include <sstream>

namespace rt=roots::rax2::runtime;
using namespace roots::memory;
using clock_type=std::chrono::steady_clock;
static void need(bool b,const char* why){if(!b)throw std::runtime_error(why);}
static void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
static double ms(clock_type::time_point t){return std::chrono::duration<double,std::milli>(clock_type::now()-t).count();}
struct Fixture {
    bytes file_bytes{},offset{},expert_bytes{};
    unsigned type{},rows{},cols{},experts{};
    std::vector<std::vector<unsigned>> groups;
    rt::Plan shared,ordered;
};
static Fixture read_fixture(const std::filesystem::path& path){
    need(std::filesystem::file_size(path)<1024*1024,"fixture too large");
    std::ifstream in(path);Fixture a;std::string magic;unsigned count=0;
    need(bool(in>>magic>>a.file_bytes>>a.offset>>a.type>>a.rows>>a.cols>>a.experts>>a.expert_bytes>>count)&&magic=="RFX1","fixture header");
    need(count&&count<=32,"fixture group count");
    need(rt::prepare(a.shared,a.type,a.rows,a.cols,1,rt::Route::q8_1_shared)&&
         rt::prepare(a.ordered,a.type,a.rows,a.cols,1,rt::Route::q8_1_ordered),"fixture format");
    need(a.experts&&a.experts<=1024&&a.expert_bytes==a.shared.expert_bytes&&a.expert_bytes<=64ull*1024*1024,"fixture expert extent");
    check_range(a.file_bytes,a.offset,a.expert_bytes*a.experts);
    for(unsigned i=0;i<count;++i){
        unsigned n=0;need(bool(in>>magic>>n)&&magic=="B"&&n&&n<=32&&n<=a.experts,"fixture group");
        std::vector<unsigned> ids(n);std::set<unsigned> unique;
        for(auto& id:ids)need(bool(in>>id)&&id<a.experts&&unique.insert(id).second,"fixture ID");
        a.groups.push_back(std::move(ids));
    }
    need(bool(in>>magic)&&magic=="END"&&!(in>>magic),"fixture footer");
    return a;
}
struct Source {
    std::filesystem::path path;
    bytes length;
    std::filesystem::file_time_type stamp;
    Source(std::filesystem::path p,bytes n):path(std::move(p)),length(n),stamp(std::filesystem::last_write_time(path)){check();}
    void check()const{
        need(std::filesystem::file_size(path)==length&&std::filesystem::last_write_time(path)==stamp,"model changed during fixture");
    }
    void read(bytes off,void* dst,bytes n)const{
        check_range(length,off,n);check();
        std::ifstream f(path,std::ios::binary);
        need(off<=std::uint64_t((std::numeric_limits<std::streamoff>::max)())&&
            n<=std::uint64_t((std::numeric_limits<std::streamsize>::max)()),"file range");
        need(bool(f.seekg(static_cast<std::streamoff>(off)))&&bool(f.read(static_cast<char*>(dst),static_cast<std::streamsize>(n))),"packed expert read");
        check();
    }
};
// Device scratch is separate from cache budget, retained across phases.
// Allocations use the same retained primary context as the fabric.
struct Scratch {
    std::shared_ptr<native_cuda_context> context;
    cudaStream_t stream=nullptr;
    float* input=nullptr,*output=nullptr;
    void* workspace=nullptr,*reference_weight=nullptr;
    rt::ExpertRegion* table=nullptr;
    std::int32_t* ids=nullptr;
    std::uint32_t* status=nullptr;
    Scratch(std::shared_ptr<native_cuda_context> c,const Fixture& a,unsigned slots):context(std::move(c)){
        native_cuda_context::scope scope(*context);
        try{
            ck(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
            ck(cudaMalloc(reinterpret_cast<void**>(&input),std::size_t(a.cols)*4));
            ck(cudaMalloc(reinterpret_cast<void**>(&output),std::size_t(a.rows)*slots*4));
            ck(cudaMalloc(&workspace,a.shared.workspace_bytes));
            ck(cudaMalloc(&reference_weight,host_size(a.expert_bytes)));
            ck(cudaMalloc(reinterpret_cast<void**>(&table),std::size_t(a.experts)*sizeof(rt::ExpertRegion)));
            ck(cudaMalloc(reinterpret_cast<void**>(&ids),std::size_t(slots)*sizeof(std::int32_t)));
            ck(cudaMalloc(reinterpret_cast<void**>(&status),std::size_t(slots)*sizeof(std::uint32_t)));
        }catch(...){cleanup();throw;}
    }
    void retire()noexcept{if(stream&&cudaStreamSynchronize(stream)!=cudaSuccess)std::abort();}
    void cleanup()noexcept{
        retire();if(status)(void)cudaFree(status);if(ids)(void)cudaFree(ids);if(table)(void)cudaFree(table);
        if(reference_weight)(void)cudaFree(reference_weight);
        if(workspace)(void)cudaFree(workspace);if(output)(void)cudaFree(output);
        if(input)(void)cudaFree(input);if(stream)(void)cudaStreamDestroy(stream);
    }
    ~Scratch(){try{native_cuda_context::scope scope(*context);cleanup();}catch(...){std::abort();}}
    Scratch(const Scratch&)=delete;Scratch& operator=(const Scratch&)=delete;
};
static std::string key(unsigned id){return "expert:"+std::to_string(id);}
static bool same(const std::vector<float>& a,const std::vector<float>& b){
    return a.size()==b.size()&&std::equal(a.begin(),a.end(),b.begin(),[](float x,float y){
        return std::isfinite(x)&&std::isfinite(y)&&std::bit_cast<std::uint32_t>(x)==std::bit_cast<std::uint32_t>(y);
    });
}
int main(int argc,char** argv)try{
    need(argc==3,"usage: rax-fabric-check model.gguf fixture.rfx");
    const auto a=read_fixture(argv[2]);auto source=std::make_shared<Source>(argv[1],a.file_bytes);
    std::set<unsigned> unique;unsigned max_slots=0;
    for(const auto& ids:a.groups){unique.insert(ids.begin(),ids.end());max_slots=std::max(max_slots,unsigned(ids.size()));}
    const bytes payload=a.expert_bytes*unique.size();
    need(payload<=512ull*1024*1024,"fixture working set exceeds 512 MiB");
    auto ctx=std::make_shared<native_cuda_context>();
    auto engine=std::make_shared<native_cuda_engine>(ctx);
    Scratch scratch(ctx,a,max_slots);
    using tier=tiered_residency::tier;
    tiered_residency cache("ram",std::make_shared<native_cuda_provider>(ctx,true),payload,
        "gpu",std::make_shared<native_cuda_provider>(ctx,false),payload,1024,
        [engine](fabric& f,const address& src,const address& dst,bytes n){return engine->promote(f,src,dst,n);});
    cache.register_source("fixture-model",a.file_bytes,[source](fabric& f,const std::string& hw,bytes off,bytes n){
        auto addr=f.allocate(hw,n);
        try{
            f.with_allocation(addr,n,[&](allocation& owner,bytes at,bytes len){
                auto* dst=owner.mapped_write(at,len);need(dst!=nullptr,"pinned source mapping");
                source->read(off,dst,len);owner.finish_mapped_write();
            });return addr;
        }catch(...){f.release(addr);throw;}
    }).get();
    for(unsigned id:unique)cache.register_region(key(id),"fixture-model",a.offset+bytes(id)*a.expert_bytes,a.expert_bytes).get();

    // Separate reference: directly read each original expert extent
    // and run the already verified ordered dense route on synthetic
    // activations. Reference ingress is excluded from cache metrics.
    std::vector<std::vector<float>> expected;
    std::vector<float> input(a.cols);
    std::vector<std::uint8_t> raw(host_size(a.expert_bytes));
    auto fill_input=[&](unsigned group){
        for(unsigned j=0;j<a.cols;++j)input[j]=float(int((std::uint64_t(j)*71+group*193)%2049)-1024)/511.f;
    };
    {
        native_cuda_context::scope scope(*ctx);
        try{
            for(unsigned g=0;g<a.groups.size();++g){
                fill_input(g);native_cuda_upload_retired(reinterpret_cast<CUdeviceptr>(scratch.input),input.data(),input.size()*4);
                std::vector<float> ref(std::size_t(a.rows)*a.groups[g].size());
                for(unsigned slot=0;slot<a.groups[g].size();++slot){
                    source->read(a.offset+bytes(a.groups[g][slot])*a.expert_bytes,raw.data(),a.expert_bytes);
                    native_cuda_upload_retired(reinterpret_cast<CUdeviceptr>(scratch.reference_weight),raw.data(),raw.size());
                    ck(rt::submit(a.ordered,0,scratch.reference_weight,raw.size(),scratch.input,input.size()*4,
                         scratch.output+std::size_t(slot)*a.rows,std::size_t(a.rows)*4,
                         scratch.workspace,a.shared.workspace_bytes,scratch.stream));
                    ck(cudaStreamSynchronize(scratch.stream));
                }
                ck(cudaMemcpy(ref.data(),scratch.output,ref.size()*4,cudaMemcpyDeviceToHost));
                expected.push_back(std::move(ref));
            }
        }catch(...){scratch.retire();throw;}
    }
    std::uint64_t comparisons=0;
    auto phase=[&](const char* name,bool indirect=true){
        auto before=cache.stats().get();auto begin=clock_type::now();
        std::uint64_t launches=0,preparations=0,slots_total=0,metadata_upload=0,table_clear=0;
        for(unsigned g=0;g<a.groups.size();++g){
            fill_input(g);std::vector<std::string> keys;
            for(auto id:a.groups[g])keys.push_back(key(id));
            std::vector<float> got(std::size_t(a.rows)*keys.size());
            cache.use_many(keys,tier::device,[&](fabric& f,const std::vector<tiered_residency::region_view>& regions){
                std::vector<fabric::native_binding> bindings;
                for(const auto& v:regions)bindings.push_back({v.location,v.length,false});
                f.with_allocations(bindings,[&](const std::vector<fabric::native_span>& spans){
                    native_cuda_context::scope scope(*ctx);
                    // Keep host upload buffers alive even when a submission
                    // fails and the catch path must retire outstanding work.
                    std::vector<rt::ExpertRegion> table(indirect?a.experts:0);
                    std::vector<std::int32_t> ids;
                    ids.reserve(indirect?spans.size():0);
                    try{
                        native_cuda_upload_retired(reinterpret_cast<CUdeviceptr>(scratch.input),input.data(),input.size()*4);
                        slots_total+=spans.size();
                        for(unsigned slot=0;slot<spans.size();++slot){
                            const auto& v=spans[slot];auto* gpu=dynamic_cast<native_cuda_buffer*>(v.data);
                            need(gpu&&gpu->context()==ctx.get()&&v.length==a.expert_bytes,"expert lease");
                            auto address=gpu->native_range(v.offset,v.length);
                            if(indirect){
                                auto id=a.groups[g][slot];
                                table.at(id)={std::uint64_t(address),v.length};
                                ids.push_back(static_cast<std::int32_t>(id));
                                continue;
                            }
                            auto* ptr=reinterpret_cast<const void*>(address);
                            auto fn=slot?rt::submit_prepared:rt::submit;
                            ck(fn(a.shared,0,ptr,host_size(v.length),scratch.input,input.size()*4,
                                scratch.output+std::size_t(slot)*a.rows,std::size_t(a.rows)*4,
                                scratch.workspace,a.shared.workspace_bytes,scratch.stream));
                            ++launches;if(!slot)++preparations;
                        }
                        if(indirect){
                            rt::RoutedPlan routed;
                            need(rt::prepare_routed(routed,a.type,a.rows,a.cols,a.experts,
                                unsigned(ids.size()),1,rt::Route::q8_1_shared),"indirect fabric plan");
                            need(routed.workspace_bytes==a.shared.workspace_bytes,"broadcast workspace");
                            const auto tb=table.size()*sizeof(rt::ExpertRegion),ib=ids.size()*sizeof(std::int32_t);
                            // Host data and leased native addresses live through
                            // synchronization. No expert payload is repacked.
                            ck(cudaMemcpyAsync(scratch.table,table.data(),tb,cudaMemcpyHostToDevice,scratch.stream));
                            ck(cudaMemcpyAsync(scratch.ids,ids.data(),ib,cudaMemcpyHostToDevice,scratch.stream));
                            ck(rt::submit_routed_indirect(routed,scratch.table,tb,scratch.input,input.size()*4,
                                scratch.ids,ib,scratch.output,got.size()*4,scratch.status,routed.status_bytes,
                                scratch.workspace,a.shared.workspace_bytes,scratch.stream));
                            ++launches;++preparations;metadata_upload+=tb+ib;
                            // Invalidate all borrowed addresses before returning
                            // the lease. The clear is ordered after the kernel.
                            ck(cudaMemsetAsync(scratch.table,0,tb,scratch.stream));table_clear+=tb;
                        }
                        // Retire before the read lease ends, even on failure.
                        ck(cudaStreamSynchronize(scratch.stream));
                        if(indirect){
                            std::vector<std::uint32_t> flags(ids.size());
                            ck(cudaMemcpy(flags.data(),scratch.status,flags.size()*sizeof(std::uint32_t),cudaMemcpyDeviceToHost));
                            for(auto flag:flags)need(flag==0,"indirect fabric region status");
                        }
                        ck(cudaMemcpy(got.data(),scratch.output,got.size()*4,cudaMemcpyDeviceToHost));
                    }catch(...){scratch.retire();throw;}
                });
            }).get();
            need(same(got,expected[g]),"fabric expert output differs from original ordered projection");
            comparisons+=got.size();
        }
        auto after=cache.stats().get();
        std::cout<<"rax_fabric_phase="<<name<<" source_bytes="<<after.source_bytes-before.source_bytes
            <<" uploaded_bytes="<<after.promoted_bytes-before.promoted_bytes
            <<" provider_copy_bytes="<<after.provider_copy_bytes-before.provider_copy_bytes
            <<" gpu_hits="<<after.device_hits-before.device_hits
            <<" gpu_resident_bytes="<<after.device_bytes<<" ram_resident_bytes="<<after.ram_bytes
            <<" route="<<(indirect?"indirect":"loop")<<" preparation_launches="<<preparations
            <<" preparation_reuses="<<slots_total-preparations<<" selected_slots="<<slots_total
            <<" projection_launches="<<launches<<" metadata_upload_bytes="<<metadata_upload
            <<" table_clear_bytes="<<table_clear<<" wall_ms="<<ms(begin)<<" exact=yes\n";
        return after;
    };
    auto cold=phase("cold");
    need(cold.source_bytes==payload&&cold.promoted_bytes==payload&&cold.provider_copy_bytes==payload,"cold byte accounting");
    auto hot=phase("hot");
    need(hot.source_bytes==cold.source_bytes&&hot.promoted_bytes==cold.promoted_bytes,"hot reread or upload");
    auto control=phase("hot_loop_control",false);
    need(control.source_bytes==hot.source_bytes&&control.promoted_bytes==hot.promoted_bytes,"loop control reread or upload");
    cache.trim(tier::device).get();
    auto warm=phase("ram_repromotion");
    need(warm.source_bytes==cold.source_bytes&&warm.promoted_bytes==2*payload&&warm.provider_copy_bytes==2*payload,"RAM repromotion accounting");
    source->check();
    std::cout<<"rax_fabric_validated=yes type="<<a.type<<" groups="<<a.groups.size()
        <<" unique_experts="<<unique.size()<<" expert_payload_bytes="<<payload<<" exact_values="<<comparisons
        <<" original_gguf=yes actual_cuda_promotions=yes direct_nvme_to_gpu=no serialized_leases=yes"
        <<" synthetic_activations=yes indirect_routed=yes matched_hot_loop=yes production_enabled=no\n";
    return 0;
}catch(const std::exception& e){std::cerr<<"rax-fabric-check: "<<e.what()<<'\n';return 1;}
