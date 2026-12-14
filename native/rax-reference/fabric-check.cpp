// Real packed expert regions through the existing immutable memory fabric.
// This standalone fixture is not live decoder paging. It borrows the
// existing fabric regions and executes the indirect routed primitive.
#include "fixture-source.h"
#include "rax-runtime.h"
#include "../memory-fabric/native-cuda-provider.h"
#include <bit>
#include <cmath>
#include <cstring>
#include <array>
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
using roots::rax2::fixture::Source;
// Device scratch is separate from cache budget, retained across phases.
// Allocations use the same retained primary context as the fabric.
struct Scratch {
    std::shared_ptr<native_cuda_context> context;
    cudaStream_t stream=nullptr;
    float* input=nullptr,*output=nullptr;
    void* workspace=nullptr,*reference_weight=nullptr;
    // One pinned host and one device packet in each direction.
    // Ingress: [FP32 activation][expert table][int32 IDs].
    // Egress: [FP32 results for this group][uint32 status for this group].
    // K-block column count is divisible by 256, hence input_bytes is
    // 1024-byte aligned; table and ID starts need no extra padding.
    std::uint8_t* ingress=nullptr,*egress=nullptr;
    void* host_ingress=nullptr,*host_egress=nullptr;
    rt::ExpertRegion* table=nullptr;
    std::int32_t* ids=nullptr;
    const std::size_t input_bytes,table_bytes,ingress_bytes,egress_bytes;
    Scratch(std::shared_ptr<native_cuda_context> c,const Fixture& a,unsigned slots):
        context(std::move(c)),input_bytes(std::size_t(a.cols)*sizeof(float)),
        table_bytes(std::size_t(a.experts)*sizeof(rt::ExpertRegion)),
        ingress_bytes(input_bytes+table_bytes+std::size_t(slots)*sizeof(std::int32_t)),
        egress_bytes(std::size_t(a.rows)*slots*sizeof(float)+std::size_t(slots)*sizeof(std::uint32_t)){
        need(input_bytes%alignof(rt::ExpertRegion)==0&&table_bytes%alignof(std::int32_t)==0,"packet alignment");
        native_cuda_context::scope scope(*context);
        try{
            ck(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
            ck(cudaMalloc(reinterpret_cast<void**>(&ingress),ingress_bytes));
            ck(cudaMalloc(reinterpret_cast<void**>(&egress),egress_bytes));
            ck(cudaMallocHost(&host_ingress,ingress_bytes));
            ck(cudaMallocHost(&host_egress,egress_bytes));
            input=reinterpret_cast<float*>(ingress);
            table=reinterpret_cast<rt::ExpertRegion*>(ingress+input_bytes);
            ids=reinterpret_cast<std::int32_t*>(ingress+input_bytes+table_bytes);
            output=reinterpret_cast<float*>(egress);
            ck(cudaMalloc(&workspace,a.shared.workspace_bytes));
            ck(cudaMalloc(&reference_weight,host_size(a.expert_bytes)));
        }catch(...){cleanup();throw;}
    }
    void retire()noexcept{if(stream&&cudaStreamSynchronize(stream)!=cudaSuccess)std::abort();}
    void cleanup()noexcept{
        retire();
        if(reference_weight)(void)cudaFree(reference_weight);
        if(workspace)(void)cudaFree(workspace);
        if(ingress)(void)cudaFree(ingress);if(egress)(void)cudaFree(egress);
        if(host_ingress)(void)cudaFreeHost(host_ingress);if(host_egress)(void)cudaFreeHost(host_egress);
        if(stream)(void)cudaStreamDestroy(stream);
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
#include "fabric-pipeline.h"
int main(int argc,char** argv)try{
    need(argc==3||(argc==4&&std::string(argv[3])=="--pipeline"),"usage: rax-fabric-check model.gguf fixture.rfx [--pipeline]");
    const bool pipeline=argc==4;
    const auto a=read_fixture(argv[2]);auto source=std::make_shared<Source>(argv[1],a.file_bytes);
    std::cout<<"rax_fabric_source_validated=yes expected_model_bytes="<<a.file_bytes
        <<" persistent_read_handle=yes"<<std::endl;
    std::set<unsigned> unique;unsigned max_slots=0;
    for(const auto& ids:a.groups){unique.insert(ids.begin(),ids.end());max_slots=std::max(max_slots,unsigned(ids.size()));}
    const bytes payload=a.expert_bytes*unique.size();
    need(payload<=512ull*1024*1024,"fixture working set exceeds 512 MiB");
    auto ctx=std::make_shared<native_cuda_context>();
    auto engine=std::make_shared<native_cuda_engine>(ctx);
    Scratch scratch(ctx,a,max_slots);
    std::cout<<"rax_fabric_packet_staging=yes pinned_host_bytes="<<scratch.ingress_bytes+scratch.egress_bytes
        <<" device_packet_bytes="<<scratch.ingress_bytes+scratch.egress_bytes
        <<" one_stream=yes"<<std::endl;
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
        std::uint64_t ingress_copies=0,egress_copies=0,ingress_payload=0,egress_payload=0,retirements=0;
        for(unsigned g=0;g<a.groups.size();++g){
            fill_input(g);std::vector<std::string> keys;
            for(auto id:a.groups[g])keys.push_back(key(id));
            std::vector<float> got(std::size_t(a.rows)*keys.size());
            cache.use_many(keys,tier::device,[&](fabric& f,const std::vector<tiered_residency::region_view>& regions){
                std::vector<fabric::native_binding> bindings;
                for(const auto& v:regions)bindings.push_back({v.location,v.length,false});
                f.with_allocations(bindings,[&](const std::vector<fabric::native_span>& spans){
                    native_cuda_context::scope scope(*ctx);
                    // Pack activation and routing metadata in a single
                    // persistent pinned buffer. Resolve every native pointer
                    // under the fabric lock and keep the entire group leased
                    // until all stream work, including table clear, retires.
                    try{
                        need(spans.size()==keys.size()&&spans.size()==a.groups[g].size(),"fabric slot count");
                        const auto slots=spans.size();
                        const auto out_bytes=got.size()*sizeof(float);
                        const auto id_bytes=slots*sizeof(std::int32_t);
                        const auto status_bytes=indirect?slots*sizeof(std::uint32_t):0;
                        const auto upload_bytes=scratch.input_bytes+(indirect?scratch.table_bytes+id_bytes:0);
                        const auto download_bytes=out_bytes+status_bytes;
                        need(input.size()*sizeof(float)==scratch.input_bytes&&
                            upload_bytes<=scratch.ingress_bytes&&download_bytes<=scratch.egress_bytes,"packet extent");
                        auto* host_in=static_cast<std::uint8_t*>(scratch.host_ingress);
                        auto* host_out=static_cast<const std::uint8_t*>(scratch.host_egress);
                        std::memcpy(host_in,input.data(),scratch.input_bytes);
                        if(indirect)std::memset(host_in+scratch.input_bytes,0,scratch.table_bytes);
                        // Max slots is bounded by fixture validation (32).
                        const void* pointers[32]{};
                        slots_total+=slots;
                        for(unsigned slot=0;slot<slots;++slot){
                            const auto& v=spans[slot];auto* gpu=dynamic_cast<native_cuda_buffer*>(v.data);
                            need(gpu&&gpu->context()==ctx.get()&&v.length==a.expert_bytes,"expert lease");
                            auto address=gpu->native_range(v.offset,v.length);
                            pointers[slot]=reinterpret_cast<const void*>(address);
                            if(indirect){
                                const auto id=static_cast<std::int32_t>(a.groups[g][slot]);
                                const rt::ExpertRegion region{std::uint64_t(address),v.length};
                                std::memcpy(host_in+scratch.input_bytes+std::size_t(id)*sizeof(region),&region,sizeof(region));
                                std::memcpy(host_in+scratch.input_bytes+scratch.table_bytes+std::size_t(slot)*sizeof(id),&id,sizeof(id));
                            }
                        }
                        rt::RoutedPlan routed;
                        if(indirect){
                            need(rt::prepare_routed(routed,a.type,a.rows,a.cols,a.experts,
                                unsigned(slots),1,rt::Route::q8_1_shared),"indirect fabric plan");
                            need(routed.workspace_bytes==a.shared.workspace_bytes&&
                                routed.input_bytes==scratch.input_bytes&&routed.output_bytes==out_bytes&&
                                routed.id_bytes==id_bytes&&routed.status_bytes==status_bytes,"packet plan geometry");
                        }
                        // One asynchronous ingress copy for BOTH controls;
                        // the loop only uploads the activation prefix.
                        ck(cudaMemcpyAsync(scratch.ingress,host_in,upload_bytes,cudaMemcpyHostToDevice,scratch.stream));
                        ++ingress_copies;ingress_payload+=upload_bytes;
                        if(indirect){
                            auto* status=reinterpret_cast<std::uint32_t*>(scratch.egress+out_bytes);
                            ck(rt::submit_routed_indirect(routed,scratch.table,scratch.table_bytes,
                                scratch.input,scratch.input_bytes,scratch.ids,id_bytes,
                                scratch.output,out_bytes,status,status_bytes,scratch.workspace,
                                a.shared.workspace_bytes,scratch.stream));
                            ++launches;++preparations;metadata_upload+=scratch.table_bytes+id_bytes;
                            // Retain the device-side invalidation before
                            // ending the lease. It is not counted as a dot
                            // kernel; the extra memset remains in the timing.
                            ck(cudaMemsetAsync(scratch.table,0,scratch.table_bytes,scratch.stream));
                            table_clear+=scratch.table_bytes;
                        }else{
                            for(unsigned slot=0;slot<slots;++slot){
                                auto fn=slot?rt::submit_prepared:rt::submit;
                                ck(fn(a.shared,0,pointers[slot],host_size(a.expert_bytes),scratch.input,scratch.input_bytes,
                                    scratch.output+std::size_t(slot)*a.rows,std::size_t(a.rows)*sizeof(float),
                                    scratch.workspace,a.shared.workspace_bytes,scratch.stream));
                                ++launches;if(!slot)++preparations;
                            }
                        }
                        // Output and status share one contiguous result
                        // packet. One readback, one stream retirement;
                        // no separate default-stream sync or status copy.
                        ck(cudaMemcpyAsync(scratch.host_egress,scratch.egress,download_bytes,cudaMemcpyDeviceToHost,scratch.stream));
                        ++egress_copies;egress_payload+=download_bytes;
                        ck(cudaStreamSynchronize(scratch.stream));++retirements;
                        if(indirect){
                            for(unsigned slot=0;slot<slots;++slot){
                                std::uint32_t flag;
                                std::memcpy(&flag,host_out+out_bytes+std::size_t(slot)*sizeof(flag),sizeof(flag));
                                need(flag==0,"indirect fabric region status");
                            }
                            // Do not keep borrowed pointers in host staging
                            // beyond the successful lease.
                            std::memset(host_in+scratch.input_bytes,0,scratch.table_bytes+id_bytes);
                        }
                        std::memcpy(got.data(),host_out,out_bytes);
                    }catch(...){scratch.retire();throw;}
                });
            }).get();
            need(same(got,expected[g]),"fabric expert output differs from original ordered projection");
            comparisons+=got.size();
        }
        need(ingress_copies==a.groups.size()&&egress_copies==a.groups.size()&&
            retirements==a.groups.size()&&preparations==a.groups.size()&&
            launches==(indirect?std::uint64_t(a.groups.size()):slots_total),"packet operation accounting");
        auto after=cache.stats().get();
        std::cout<<"rax_fabric_phase="<<name<<" source_bytes="<<after.source_bytes-before.source_bytes
            <<" uploaded_bytes="<<after.promoted_bytes-before.promoted_bytes
            <<" provider_copy_bytes="<<after.provider_copy_bytes-before.provider_copy_bytes
            <<" gpu_hits="<<after.device_hits-before.device_hits
            <<" gpu_resident_bytes="<<after.device_bytes<<" ram_resident_bytes="<<after.ram_bytes
            <<" route="<<(indirect?"indirect":"loop")<<" preparation_launches="<<preparations
            <<" preparation_reuses="<<slots_total-preparations<<" selected_slots="<<slots_total
            <<" projection_launches="<<launches<<" metadata_upload_bytes="<<metadata_upload
            <<" table_clear_bytes="<<table_clear
            <<" ingress_copies="<<ingress_copies<<" egress_copies="<<egress_copies
            <<" ingress_payload_bytes="<<ingress_payload<<" egress_payload_bytes="<<egress_payload
            <<" stream_retirements="<<retirements<<" pinned_packets=yes"
            <<" wall_ms="<<ms(begin)<<" exact=yes\n";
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
    if(pipeline){
        cache.trim(tier::device).get();
        comparisons+=run_fabric_pipeline(cache,ctx,a,scratch,unique,input,fill_input,expected);
    }
    source->check();
    std::cout<<"rax_fabric_validated=yes type="<<a.type<<" groups="<<a.groups.size()
        <<" unique_experts="<<unique.size()<<" expert_payload_bytes="<<payload<<" exact_values="<<comparisons
        <<" original_gguf=yes actual_cuda_promotions=yes direct_nvme_to_gpu=no serialized_leases=yes"
        <<" synthetic_activations=yes indirect_routed=yes matched_hot_loop=yes production_enabled=no\n";
    return 0;
}catch(const std::exception& e){std::cerr<<"rax-fabric-check: "<<e.what()<<'\n';return 1;}
