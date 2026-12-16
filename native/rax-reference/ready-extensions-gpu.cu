#include "rax-runtime.h"
#include "ready-rcp.h"
#include "operation-memo-layout.h"
#include "hierarchical-memo.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>
namespace rt=roots::rax2::runtime;
namespace rcp=roots::rax2::rcp_ready;
namespace memo=roots::rax2::operation_memo;
static void ck(cudaError_t s){if(s!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(s));}
static void need(bool b,const char* why){if(!b)throw std::runtime_error(why);}
template<class T> struct Buffer{
    T* p=nullptr;std::size_t n;
    explicit Buffer(std::size_t count):n(count){ck(cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(T)));}
    ~Buffer(){if(p)(void)cudaFree(p);}
    Buffer(const Buffer&)=delete;Buffer& operator=(const Buffer&)=delete;
    std::size_t bytes()const{return n*sizeof(T);}
    void set(const T* src){ck(cudaMemcpy(p,src,bytes(),cudaMemcpyHostToDevice));}
    std::vector<T> get()const{std::vector<T> out(n);ck(cudaMemcpy(out.data(),p,bytes(),cudaMemcpyDeviceToHost));return out;}
};
struct Pinned{
    std::uint32_t* host=nullptr,*alias=nullptr;
    explicit Pinned(std::size_t bytes){
        ck(cudaHostAlloc(reinterpret_cast<void**>(&host),bytes,cudaHostAllocMapped));
        try{ck(cudaHostGetDevicePointer(reinterpret_cast<void**>(&alias),host,0));std::memset(host,0,bytes);}
        catch(...){(void)cudaFreeHost(host);throw;}
    }
    ~Pinned(){if(host)(void)cudaFreeHost(host);}
};
int main()try{
    ck(cudaSetDevice(0));
    rt::RoutedPlan plan;need(rt::prepare_routed(plan,12,64,256,4,2,1,rt::Route::q8_1_shared),"fixture plan");
    const auto one=plan.matrix.expert_bytes;
    std::vector<rcp::Words> raw(4),encoded(4);
    // Exact finite Q4_K block data: two FP16 scale words, 12 bytes
    // of packed scale metadata, and repeated but nonzero code words.
    for(unsigned e=0;e<4;++e){
        raw[e].resize(one/4);
        for(std::size_t b=0;b<raw[e].size()/36;++b){
            auto* w=raw[e].data()+b*36;
            w[0]=0x00003c00u;w[1]=w[2]=w[3]=0x01010101u;
            for(unsigned j=4;j<36;++j)w[j]=0x11111111u*(e+1);
        }
        encoded[e]=rcp::encode(raw[e]);need(encoded[e].size()<raw[e].size(),"fixture compression");
    }
    std::vector<std::uint32_t> original;for(auto& e:raw)original.insert(original.end(),e.begin(),e.end());
    Buffer<std::uint32_t> weights(original.size());weights.set(original.data());
    // Actual mapped host compact source, plus one raw VRAM entry.
    std::size_t total=0;for(auto& e:encoded)total+=e.size()*4;
    Pinned packed(total);
    std::array<rt::ExpertRegion,4> regions{};
    std::size_t at=0;
    for(unsigned e=0;e<4;++e){
        std::memcpy(packed.host+at/4,encoded[e].data(),encoded[e].size()*4);
        regions[e]={std::uint64_t(reinterpret_cast<std::uintptr_t>(packed.alias+at/4)),encoded[e].size()*4};
        at+=encoded[e].size()*4;
    }
    regions[3]={std::uint64_t(reinterpret_cast<std::uintptr_t>(weights.p+3*one/4)),one};
    Buffer<rt::ExpertRegion> table(4),materialized(4);table.set(regions.data());
    Buffer<std::uint32_t> staging(plan.slots*one/4),expanded(one/4),error(1),state(2),status(plan.slots);
    Buffer<std::uint8_t> workspace(plan.workspace_bytes);
    Buffer<float> input(plan.input_bytes/4),out(plan.output_bytes/4),reference(plan.output_bytes/4);
    Buffer<std::int32_t> ids(plan.slots);
    const auto record_bytes=memo::record_words(plan.input_bytes/4,plan.id_bytes/4,plan.output_bytes/4)*4;
    Pinned records(record_bytes);rt::OperationMemoView view{records.alias,record_bytes,1};
    const std::uint32_t zero=0;error.set(&zero);
    ck(rt::expand_ready_rcp1(regions[0],expanded.p,one,error.p,nullptr));
    ck(cudaDeviceSynchronize());need(expanded.get()==raw[0]&&error.get()[0]==0,"GPU lossless source expansion");
    std::vector<float> x(input.n);for(unsigned i=0;i<x.size();++i)x[i]=float(int(i%13)-6)*0.125f;
    std::array<std::int32_t,2> route{0,3};
    auto run=[&](bool expected_hit){
        input.set(x.data());ids.set(route.data());
        ck(rt::submit_routed(plan,weights.p,weights.bytes(),input.p,input.bytes(),ids.p,ids.bytes(),
            reference.p,reference.bytes(),status.p,status.bytes(),workspace.p,workspace.bytes(),nullptr));
        ck(rt::submit_routed_indirect_memo(plan,table.p,table.bytes(),input.p,input.bytes(),ids.p,ids.bytes(),
            out.p,out.bytes(),status.p,status.bytes(),workspace.p,workspace.bytes(),view,state.p,
            materialized.p,materialized.bytes(),staging.p,staging.bytes(),error.p,nullptr));
        ck(cudaDeviceSynchronize());
        auto a=reference.get(),b=out.get();auto s=status.get();
        need(std::memcmp(a.data(),b.data(),out.bytes())==0,"GPU routed exact output");
        need(std::all_of(s.begin(),s.end(),[](auto v){return v==0;})&&error.get()[0]==0,"GPU routed audit");
        need(state.get()[0]==unsigned(expected_hit),"GPU operation memo hit/miss");
    };
    run(false);run(true);
    std::swap(route[0],route[1]);run(false);run(true); // same set, ordered IDs changed
    x[0]+=0.125f;run(false);run(true); // different activation, same one-slot hash
    route={1,1};run(false);run(true); // duplicate IDs materialize once
    // All four keys map to a single four-way bucket; they must survive
    // an interleaved sequence rather than overwrite each other.
    Pinned associative(4*record_bytes);
    view={associative.alias,4*record_bytes,4};
    route={0,3};
    for(unsigned i=0;i<4;++i){x[0]=float(i+1)*0.125f;run(false);}
    for(unsigned i=0;i<4;++i){x[0]=float(i+1)*0.125f;run(true);}
    Buffer<std::uint32_t> scores(4);ck(cudaMemset(scores.p,0,scores.bytes()));
    view.reuse_scores=scores.p;
    x[0]=0.125f;for(unsigned i=0;i<8;++i)run(true);
    // A new key in the same bucket must not displace the proven hot key.
    x[0]=1.5f;run(false);x[0]=0.125f;run(true);
    // Exercise the production CUDA API, not a simulated lookup.
    {
        constexpr unsigned count=4;
        Pinned hot(count*record_bytes);
        Buffer<std::uint32_t> priorities(count),directory(count);
        ck(cudaMemset(priorities.p,0,priorities.bytes()));
        ck(cudaMemset(directory.p,0,directory.bytes()));
        view={hot.alias,count*record_bytes,count,priorities.p,1,directory.p};
        route={0,3};
        for(unsigned i=0;i<count;++i){x[0]=float(i+1)*0.125f;run(false);}
        for(unsigned i=0;i<count;++i){x[0]=float(i+1)*0.125f;run(true);}
        auto original=std::vector<std::uint32_t>(hot.host,hot.host+count*record_bytes/4);
        for(unsigned i=count;i<count+32;++i){
            x[0]=float(i+1)*0.125f;run(false);
            need(state.get()[1]==count,"hot bucket: new key evicted repeated record");
        }
        need(std::equal(original.begin(),original.end(),hot.host),"rejected admission changed records");
        x[0]=0.125f;run(true);
        const float saved=x[1];x[1]+=0.125f;run(false);
        need(state.get()[1]==count,"fingerprint collision hit or evicted hot record");
        x[1]=saved;run(true);
        Pinned restored(count*record_bytes);
        std::memcpy(restored.host,original.data(),count*record_bytes);
        std::vector<std::uint32_t> metadata(count*2);
        memo::restore_metadata(reinterpret_cast<const std::uint8_t*>(restored.host),count,record_bytes,metadata.data());
        priorities.set(metadata.data());directory.set(metadata.data()+count);
        view.records=restored.alias;
        for(unsigned i=0;i<count;++i){x[0]=float(i+1)*0.125f;run(true);}
        // Simulate a GPU pool epoch replacement: RAM records survive,
        // sidecars are newly allocated. Rebuild with the exact same
        // helper that the MappedExecutor constructor invokes.
        {
            Buffer<std::uint32_t> rebound(count*2);
            std::fill(metadata.begin(),metadata.end(),0);
            const auto retained=memo::restore_metadata(
                reinterpret_cast<const std::uint8_t*>(restored.host),count,record_bytes,metadata.data());
            need(retained==count,"pool rebind retained record count");
            rebound.set(metadata.data());
            view.reuse_scores=rebound.p;view.fingerprints=rebound.p+count;
            for(unsigned i=0;i<count;++i){x[0]=float(i+1)*0.125f;run(true);}
            view.reuse_scores=priorities.p;view.fingerprints=directory.p;
            priorities.set(metadata.data());directory.set(metadata.data()+count);
        }
        const auto slot=state.get()[1];restored.host[slot*record_bytes/4]=0;
        run(false); // stale directory must not authorize an invalid record
        std::cout<<"rax_routed_directory=validated exact_collision_rejected=yes restored_hits=4/4 rebound_hits=4/4 scan_rejected=32\n";
    }
    view={records.alias,record_bytes,1};
    // Hierarchical partial dots: raw immutable experts, reordered routes,
    // changed activation scales, sparse and wide signed-code changes.
    {
        std::array<rt::ExpertRegion,4> raw_table{};
        for(unsigned e=0;e<4;++e)raw_table[e]={std::uint64_t(reinterpret_cast<std::uintptr_t>(weights.p+e*one/4)),one};
        Buffer<rt::ExpertRegion> raw_regions(4);raw_regions.set(raw_table.data());
        const auto bytes=rt::routed_partial_memo_bytes(plan);
        need(bytes>0,"partial cache geometry");
        Buffer<std::uint8_t> partial(bytes);ck(cudaMemset(partial.p,0,bytes));
        auto check_partial=[&](){
            input.set(x.data());ids.set(route.data());
            ck(rt::submit_routed(plan,weights.p,weights.bytes(),input.p,input.bytes(),ids.p,ids.bytes(),
                reference.p,reference.bytes(),status.p,status.bytes(),workspace.p,workspace.bytes(),nullptr));
            ck(rt::submit_routed_indirect_partial(plan,raw_regions.p,raw_regions.bytes(),input.p,input.bytes(),ids.p,ids.bytes(),
                out.p,out.bytes(),status.p,status.bytes(),workspace.p,workspace.bytes(),{partial.p,bytes},nullptr));
            ck(cudaDeviceSynchronize());
            const auto a=reference.get(),b=out.get();const auto s=status.get();
            need(std::memcmp(a.data(),b.data(),out.bytes())==0&&
                std::all_of(s.begin(),s.end(),[](auto v){return v==0;}),"hierarchical partial bitwise parity");
        };
        route={0,3};check_partial();std::swap(route[0],route[1]);check_partial();
        for(auto& v:x)v*=2;check_partial();
        x[0]+=0.125f;check_partial();x[1]=-x[1];check_partial();
        route={1,3};check_partial();route={1,1};check_partial();
        // An exact top-tier hit must leave the lower-tier history
        // untouched, while a top-tier miss may update it.
        Pinned top_records(4*record_bytes);
        rt::OperationMemoView top{top_records.alias,4*record_bytes,4};
        auto cascade=[&](bool hit){
            input.set(x.data());ids.set(route.data());
            ck(rt::submit_routed(plan,weights.p,weights.bytes(),input.p,input.bytes(),ids.p,ids.bytes(),
                reference.p,reference.bytes(),status.p,status.bytes(),workspace.p,workspace.bytes(),nullptr));
            ck(rt::submit_routed_indirect_memo(plan,raw_regions.p,raw_regions.bytes(),input.p,input.bytes(),ids.p,ids.bytes(),
                out.p,out.bytes(),status.p,status.bytes(),workspace.p,workspace.bytes(),top,state.p,
                nullptr,0,nullptr,0,error.p,nullptr,{partial.p,bytes}));
            ck(cudaDeviceSynchronize());
            const auto a=reference.get(),b=out.get();
            need(std::memcmp(a.data(),b.data(),out.bytes())==0&&state.get()[0]==unsigned(hit),"hierarchical cascade parity");
        };
        cascade(false);auto snapshot=partial.get();cascade(true);
        need(partial.get()==snapshot,"exact hit leaves lower-tier cache unchanged");
        roots::rax2::hierarchical::Counters counts{};
        ck(cudaMemcpy(&counts,partial.p,sizeof(counts),cudaMemcpyDeviceToHost));
        need(counts.unchanged_pairs&&counts.reused_experts&&counts.eligible_pairs,"hierarchical actual reuse coverage");
        std::cout<<"rax_hierarchical_gpu=exact unchanged_pairs="<<counts.unchanged_pairs
            <<" delta_pairs="<<counts.delta_pairs<<" reused_experts="<<counts.reused_experts<<'\n';
    }
    // A valid hit cannot be stored for corrupt compact bytes.
    ck(cudaDeviceSynchronize());records.host[0]=0;
    packed.host[0]=2;route={0,3};ids.set(route.data());input.set(x.data());
    ck(rt::submit_routed_indirect_memo(plan,table.p,table.bytes(),input.p,input.bytes(),ids.p,ids.bytes(),
        out.p,out.bytes(),status.p,status.bytes(),workspace.p,workspace.bytes(),view,state.p,
        materialized.p,materialized.bytes(),staging.p,staging.bytes(),error.p,nullptr));
    ck(cudaDeviceSynchronize());need(error.get()[0]!=0&&records.host[0]==0,"GPU malformed source not memoized");
    std::cout<<"rax_ready_extensions_gpu=exact compact_expansion=yes ordered_id_collision_rejected=yes"
        <<" activation_collision_rejected=yes duplicate_ids=yes memo_hits=8 four_way_interleave=yes invalid_source_rejected=yes\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
