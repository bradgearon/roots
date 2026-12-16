#pragma once
// Real-data, read-only RAX diagnostic. Include after model-runtime-api.h.
// No ResidentModel, llama context, tokenizer, full model hash or expert preload.
// An archive candidate is never treated as trusted arithmetic until replayed
// with actual immutable GGUF expert bytes and the current uncached kernel.
#include <cstdlib>
#include <fstream>
#include <memory>
#include <numeric>
namespace rax_page::diagnostic {
namespace fs=std::filesystem;
namespace om=roots::rax2::operation_memo;
namespace ps=roots::rax2::persist;
namespace rg=roots::rax2::ready;
struct Device {
    void* ptr=nullptr;std::size_t bytes;
    explicit Device(std::size_t n):bytes(n){need(n!=0,"diagnostic buffer extent");ck(cudaMalloc(&ptr,n));}
    ~Device(){if(ptr)(void)cudaFree(ptr);}
    Device(const Device&)=delete;Device& operator=(const Device&)=delete;
    template<class T> T* as()const{return static_cast<T*>(ptr);}
    void put(const void* data){ck(cudaMemcpy(ptr,data,bytes,cudaMemcpyHostToDevice));}
    void get(void* data)const{ck(cudaMemcpy(data,ptr,bytes,cudaMemcpyDeviceToHost));}
    void zero(){ck(cudaMemset(ptr,0,bytes));}
};
struct Records {
    std::uint32_t* host=nullptr,*device=nullptr;std::size_t bytes;
    explicit Records(std::size_t n):bytes(n){
        ck(cudaHostAlloc(reinterpret_cast<void**>(&host),bytes,cudaHostAllocMapped));
        try{ck(cudaHostGetDevicePointer(reinterpret_cast<void**>(&device),host,0));std::memset(host,0,bytes);}
        catch(...){(void)cudaFreeHost(host);throw;}
    }
    ~Records(){if(host)(void)cudaFreeHost(host);}
    Records(const Records&)=delete;Records& operator=(const Records&)=delete;
};
struct Candidate {fs::path path;unsigned slots=0;fs::file_time_type time{};};
inline Candidate candidate(const fs::path& path,const Catalog& catalog,std::size_t stride){
    std::ifstream file(path,std::ios::binary);
    ps::IndexedArchive::Header h{};
    if(!file.read(reinterpret_cast<char*>(h.data()),sizeof(h))||
        h[0]!=ps::IndexedArchive::magic||h[1]!=1||
        h[22]!=ps::checksum(h.data(),sizeof(h)-8)||h[13]!=catalog.file_bytes||
        h[3]!=stride||!h[2]||h[2]%catalog.specs.size())return {};
    const auto slots=h[2]/catalog.specs.size();
    // Limit diagnostic resources, not the production cache capacity.
    if(!slots||slots>UINT32_MAX||slots>64ull*1024*1024/stride)return {};
    ps::LegacyOperations reader(path,catalog.file_bytes,h[2],stride);
    if(!reader)return {};
    std::error_code ec;const auto time=fs::last_write_time(path,ec);
    return ec?Candidate{}:Candidate{path,unsigned(slots),time};
}
inline fs::path root_directory(){
    if(const auto* env=std::getenv("ROOTS_RAX_PERSIST_DIR");env&&*env&&std::string_view(env)!="0")return fs::u8path(env);
#ifdef _WIN32
    if(const auto* env=std::getenv("LOCALAPPDATA"))return fs::u8path(env)/"Roots"/"RaxModelCache"/"v1";
#endif
    return {};
}
inline std::vector<std::size_t> layers(const Catalog& catalog){
    std::vector<std::size_t> result{0,catalog.specs.size()/2,catalog.specs.size()-1};
    result.erase(std::unique(result.begin(),result.end()),result.end());return result;
}
inline Candidate choose(const Catalog& catalog,std::size_t stride,const char* explicit_path){
    if(!explicit_path||!*explicit_path)explicit_path=std::getenv("ROOTS_RAX_PERSIST_ARCHIVE");
    if(explicit_path&&*explicit_path)return candidate(fs::u8path(explicit_path),catalog,stride);
    std::vector<Candidate> candidates;
    const auto root=root_directory();
    if(root.empty())return {};
    std::error_code ec;
    for(fs::recursive_directory_iterator it(root,fs::directory_options::skip_permission_denied,ec),end;!ec&&it!=end;it.increment(ec)){
        if(it->path().filename()=="routing-v2"&&it->is_directory(ec)){it.disable_recursion_pending();continue;}
        if(it->path().filename()!="model.rax")continue;
        auto found=candidate(it->path(),catalog,stride);
        if(found.slots)candidates.push_back(std::move(found));
    }
    std::sort(candidates.begin(),candidates.end(),[](const auto& a,const auto& b){return a.time>b.time;});
    // Prefer the newest geometry-compatible archive that actually has
    // indexed records in a sampled layer; do not pick an empty new file.
    for(const auto& found:candidates){
        ps::LegacyOperations reader(found.path,catalog.file_bytes,std::uint64_t(found.slots)*catalog.specs.size(),stride);
        for(auto layer:layers(catalog)){
            const auto r=reader.sample(layer*std::uint64_t(found.slots),found.slots,1,[](auto,const auto&){});
            if(r.indexed)return found;
        }
    }
    return {};
}
inline std::size_t directory(const Records& records,Device& metadata,unsigned slots,std::size_t stride){
    std::vector<std::uint32_t> words(std::size_t(slots)*2);
    const auto n=om::restore_metadata(reinterpret_cast<const std::uint8_t*>(records.host),slots,stride,words.data());
    metadata.put(words.data());return n;
}
inline bool route_profile(const Catalog& catalog,const Source& source,const Candidate& archive){
    const auto* prediction=std::getenv("ROOTS_RAX_CROSS_LAYER_PREDICT");
    const bool predictive=catalog.elastic_workers&&prediction&&std::string_view(prediction)=="1";
    rg::Groups profile(catalog.specs.size(),predictive,catalog.experts(),catalog.active_experts());
    fs::path path=archive.path;
    ps::Bytes raw;
#ifdef _WIN32
    const auto root=root_directory();const auto file_key=source.routing_profile_identity();
    if(!root.empty()&&!file_key.empty()){
        std::ostringstream geometry;
        geometry<<"RAX_ROUTE_GEOMETRY_V2|"<<catalog.experts()<<'|'<<catalog.active_experts()
            <<'|'<<profile.profile_bytes()<<'|'<<profile.predictive();
        for(const auto& spec:catalog.specs)geometry<<'|'<<spec.name<<':'<<spec.offset<<':'<<spec.weight_bytes;
        const auto id=ps::routing_identity(file_key,geometry.str(),"routing-only-v2");
        path=root/"routing-v2"/id/"model.rax";
        raw=ps::legacy_routing_profile(path,catalog.file_bytes,profile.profile_bytes());
    }
#endif
    if(raw.empty()){path=archive.path;raw=ps::legacy_routing_profile(path,catalog.file_bytes,profile.profile_bytes());}
    const bool restored=!raw.empty()&&profile.restore_profile(raw);
    const auto populated=std::count_if(profile.heat().begin(),profile.heat().end(),[](auto n){return n!=0;});
    std::cout<<"rax_actual_routing_profile="<<(restored?"restored":"not_found")
        <<" nonzero_heat="<<populated<<" profile_bytes="<<raw.size()<<" path="<<path<<std::endl;
    return restored;
}
struct Counts{
    unsigned compared=0,parity=0,archive_hits=0,cold_stores=0,warm_hits=0,rebound_hits=0,restart_hits=0,partial_checks=0,errors=0;
    std::uint64_t gguf_bytes=0;
};
inline void replay(const Spec& spec,const Source& source,unsigned slots,unsigned archive_slot,
        const ps::Bytes& bytes,const fs::path& temp,Counts& totals){
    const auto start=Clock::now();
    const auto& p=spec.ready_plan;
    const auto nx=unsigned(p.input_bytes/4),ni=unsigned(p.id_bytes/4),ny=unsigned(p.output_bytes/4);
    const auto words=om::record_words(nx,ni,ny),stride=words*4;
    need(bytes.size()==stride,"diagnostic record extent");
    std::vector<std::uint32_t> original(words);
    std::memcpy(original.data(),bytes.data(),stride);
    const auto* input=original.data()+1;const auto* ids=input+nx;
    const auto* expected=ids+ni;
    need(original[0]==om::fingerprint(input,nx,ids,ni),"archive fingerprint does not match real key");
    for(unsigned j=0;j<ni;++j)need(ids[j]<p.matrix.experts,"archive route out of model extent");
    // Only the experts actually selected by this recorded activation are
    // read; preserve original expert IDs and full canonical row/column geometry.
    need(p.matrix.expert_bytes<=128ull*1024*1024/ni,"sample expert transfer exceeds 128 MiB");
    Device weights(std::size_t(p.matrix.expert_bytes)*ni);
    Records mapped_weights(weights.bytes);
    std::vector<std::uint8_t> raw(std::size_t(p.matrix.expert_bytes));
    std::vector<rt::ExpertRegion> regions(p.matrix.experts),mapped_regions(p.matrix.experts);
    unsigned unique=0;
    for(unsigned j=0;j<ni;++j){
        const auto id=ids[j];
        if(regions[id].address)continue;
        source.read(spec.offset+std::uint64_t(id)*p.matrix.expert_bytes,raw.data(),raw.size());
        const auto offset=std::size_t(unique++)*raw.size();
        auto* dest=weights.as<std::uint8_t>()+offset;
        ck(cudaMemcpy(dest,raw.data(),raw.size(),cudaMemcpyHostToDevice));
        std::memcpy(reinterpret_cast<std::uint8_t*>(mapped_weights.host)+offset,raw.data(),raw.size());
        regions[id]={std::uint64_t(reinterpret_cast<std::uintptr_t>(dest)),raw.size()};
        mapped_regions[id]={std::uint64_t(reinterpret_cast<std::uintptr_t>(
            reinterpret_cast<std::uint8_t*>(mapped_weights.device)+offset)),raw.size()};
        totals.gguf_bytes+=raw.size();
    }
    Device table(regions.size()*sizeof(rt::ExpertRegion)),x(p.input_bytes),route(p.id_bytes),
        y(p.output_bytes),status(p.status_bytes),scratch(p.workspace_bytes),state(8),error(4);
    table.put(regions.data());x.put(input);route.put(ids);
    std::vector<std::uint32_t> output(ny),audit(p.status_bytes/4);
    auto check=[&]{
        y.get(output.data());status.get(audit.data());
        need(std::all_of(audit.begin(),audit.end(),[](auto n){return n==0;}),"actual routed projection status");
    };
    auto submit_ordinary=[&]{
        ck(rt::submit_routed_indirect(p,table.as<rt::ExpertRegion>(),table.bytes,x.as<float>(),x.bytes,
            route.as<std::int32_t>(),route.bytes,y.as<float>(),y.bytes,status.as<std::uint32_t>(),status.bytes,
            scratch.ptr,scratch.bytes,nullptr));
    };
    auto ordinary=[&]{submit_ordinary();ck(cudaDeviceSynchronize());check();};
    ordinary(); // warm CUDA before timing
    const auto t=Clock::now();ordinary();const auto uncached=elapsed(t);
    ++totals.compared;
    if(!std::equal(output.begin(),output.end(),expected)){
        ++totals.errors;
        std::cout<<"rax_actual_record=failed tensor="<<spec.name<<" slot="<<archive_slot
            <<" reason=archived_output_differs_from_current_uncached_projection"<<std::endl;
        return; // do not publish unqualified arithmetic
    }
    ++totals.parity;
    Records memo(std::size_t(slots)*stride);
    auto meta=std::make_unique<Device>(std::size_t(slots)*8);
    auto bind=[&]{return directory(memo,*meta,slots,stride);};
    auto submit_memo=[&](rt::RoutedPartialMemo partial={}){
        rt::OperationMemoView view{memo.device,memo.bytes,slots,meta->as<std::uint32_t>(),1,
            meta->as<std::uint32_t>()+slots};
        ck(rt::submit_routed_indirect_memo(p,table.as<rt::ExpertRegion>(),table.bytes,
            x.as<float>(),x.bytes,route.as<std::int32_t>(),route.bytes,y.as<float>(),y.bytes,
            status.as<std::uint32_t>(),status.bytes,scratch.ptr,scratch.bytes,view,state.as<std::uint32_t>(),
            nullptr,0,nullptr,0,error.as<std::uint32_t>(),nullptr,partial));
    };
    auto execute=[&](bool hit,rt::RoutedPartialMemo partial={}){
        submit_memo(partial);ck(cudaDeviceSynchronize());check();
        std::uint32_t s[2]{},err=0;state.get(s);error.get(&err);
        need(!err&&s[0]==unsigned(hit)&&s[1]<slots,"actual operation memo lookup/admission state");
        need(std::equal(output.begin(),output.end(),expected),"actual operation memo bitwise parity");
        return s[1];
    };
    // Preserve exact original slot placement, so a stale/incompatible
    // archive hash bucket is diagnosed rather than concealed by rehashing.
    std::memcpy(memo.host+std::size_t(archive_slot)*words,original.data(),stride);
    need(bind()==1,"actual archive directory count");
    execute(true);++totals.archive_hits;
    std::memset(memo.host,0,memo.bytes);need(bind()==0,"cold directory count");
    const auto cold=execute(false);++totals.cold_stores;
    need(std::memcmp(memo.host+std::size_t(cold)*words,original.data(),stride)==0,"cold real record differs from archived key/output");
    const auto hit_start=Clock::now();execute(true);const auto warm=elapsed(hit_start);++totals.warm_hits;
    // New sidecar owner, same retained RAM: production pool-rebind contract.
    meta.reset();meta=std::make_unique<Device>(std::size_t(slots)*8);
    need(bind()==1,"rebound directory count");execute(true);++totals.rebound_hits;
    // Actual writer -> flush -> reopen -> restore, on a temporary archive.
    {ps::Store writer(temp,slots,stride,0,0);need(writer.operation(cold,memo.host+std::size_t(cold)*words,true),"actual record queue");}
    std::memset(memo.host,0,memo.bytes);
    {ps::Store reader(temp,slots,stride,0,0);reader.restore_operations(memo.host);
        need(reader.op_restored()==1&&reader.operation_restore_report().rejected==0,"actual record restart");}
    need(bind()==1,"restart directory count");execute(true);++totals.restart_hits;
    // Measure the same real activation and expert bytes across placement
    // modes. Batched device events exclude per-call audit copies and
    // allocator noise; wall time includes launch and retirement overhead.
    struct Events{
        cudaEvent_t begin=nullptr,end=nullptr;
        Events(){ck(cudaEventCreate(&begin));try{ck(cudaEventCreate(&end));}
            catch(...){(void)cudaEventDestroy(begin);throw;}}
        ~Events(){(void)cudaEventDestroy(end);(void)cudaEventDestroy(begin);}
    } events;
    constexpr unsigned repeats=64;
    auto measure=[&](auto&& submit){
        std::array<double,3> gpu{},wall{};
        for(unsigned trial=0;trial<gpu.size();++trial){
            const auto t0=Clock::now();ck(cudaEventRecord(events.begin,nullptr));
            for(unsigned i=0;i<repeats;++i)submit();
            ck(cudaEventRecord(events.end,nullptr));ck(cudaEventSynchronize(events.end));
            wall[trial]=elapsed(t0)*1000/repeats;
            float ms=0;ck(cudaEventElapsedTime(&ms,events.begin,events.end));gpu[trial]=double(ms)*1000/repeats;
        }
        std::sort(gpu.begin(),gpu.end());std::sort(wall.begin(),wall.end());
        return std::pair<double,double>{gpu[1],wall[1]};
    };
    auto mixed=regions;
    unsigned mapped=0;
    // Approximate 75% resident routes, preserving repeated expert IDs.
    const unsigned target=std::max(1u,unique/4);
    for(unsigned j=0;j<ni&&mapped<target;++j){
        const auto id=ids[j];
        if(mixed[id].address==mapped_regions[id].address)continue;
        mixed[id]=mapped_regions[id];++mapped;
    }
    auto bench=[&](const char* placement,const auto& addresses){
        table.put(addresses.data());
        ordinary();need(std::equal(output.begin(),output.end(),expected),"placement baseline parity");
        const auto base=measure(submit_ordinary);check();
        need(std::equal(output.begin(),output.end(),expected),"batched ordinary parity");
        execute(true);
        const auto hit=measure([&]{submit_memo();});check();
        std::uint32_t flags[2];state.get(flags);
        need(flags[0]&&std::equal(output.begin(),output.end(),expected),"batched memo hit parity");
        // Force cold admission of the original real key by resetting
        // sidecars. The timing includes this explicit diagnostic reset.
        const auto miss=measure([&]{
            ck(cudaMemsetAsync(meta->ptr,0,meta->bytes,nullptr));submit_memo();
        });check();state.get(flags);
        need(!flags[0]&&flags[1]<slots&&std::equal(output.begin(),output.end(),expected),"batched cold memo parity");
        need(bind()==1,"benchmark directory count");
        execute(true);
        std::cout<<"rax_actual_timing tensor="<<spec.name<<" slot="<<archive_slot<<" placement="<<placement
            <<" repeats="<<repeats<<" trials=3"
            <<" ordinary_gpu_us="<<base.first<<" hit_gpu_us="<<hit.first
            <<" forced_cold_with_reset_gpu_us="<<miss.first
            <<" ordinary_wall_us="<<base.second<<" hit_wall_us="<<hit.second
            <<" forced_cold_with_reset_wall_us="<<miss.second<<std::endl;
    };
    bench("gpu",regions);bench("mixed",mixed);bench("mapped",mapped_regions);
    table.put(regions.data());
    // Partial bank is optional and bounded for this diagnostic; no
    // replacement of production admission policy or integer arithmetic.
    const auto partial_bytes=rt::routed_partial_memo_bytes(p);
    if(partial_bytes&&partial_bytes<=64ull*1024*1024){
        Device partial(partial_bytes);partial.zero();
        std::memset(memo.host,0,memo.bytes);bind();
        execute(false,{partial.ptr,partial.bytes});
        roots::rax2::hierarchical::Counters before{},after{};
        ck(cudaMemcpy(&before,partial.ptr,sizeof(before),cudaMemcpyDeviceToHost));
        execute(true,{partial.ptr,partial.bytes});
        ck(cudaMemcpy(&after,partial.ptr,sizeof(after),cudaMemcpyDeviceToHost));
        need(std::memcmp(&before,&after,sizeof(before))==0,"exact hit changed partial memo counters");
        ++totals.partial_checks;
    }
    std::cout<<"rax_actual_record=pass tensor="<<spec.name<<" slot="<<archive_slot<<" experts_read="<<unique
        <<" archive_hit=yes cold_store=yes warm_hit=yes rebound_hit=yes restart_hit=yes exact=yes"
        <<" uncached_ms="<<uncached<<" warm_ms="<<warm<<" partial_bytes="<<partial_bytes
        <<" partial_checked="<<(partial_bytes&&partial_bytes<=64ull*1024*1024?"yes":"no")
        <<" elapsed_ms="<<elapsed(start)<<std::endl;
}
inline int run(const char* path,unsigned gpu_layers,const char* explicit_archive){
    const auto start=Clock::now();
    // Prevent compilation and mutation of the user's native executable
    // cache. Replay uses the canonical production ordered CUDA kernels.
#ifdef _WIN32
    _putenv_s("ROOTS_RAX_NATIVE_CACHE","0");
#else
    setenv("ROOTS_RAX_NATIVE_CACHE","0",1);
#endif
    ck(cudaSetDevice(0));
    const auto catalog=inspect_catalog(path,"gpu@auto+elastic+workers",gpu_layers,false);
    need(!catalog.fixed_resident()&&!catalog.specs.empty(),"diagnostic requires a paged routed model");
    const auto& p=catalog.specs.front().ready_plan;
    const auto stride=om::record_words(p.input_bytes/4,p.id_bytes/4,p.output_bytes/4)*4;
    need(stride!=0,"diagnostic operation record geometry");
    Source source(path,catalog.file_bytes);
    const auto archive=choose(catalog,stride,explicit_archive);
    need(archive.slots!=0,"no compatible populated operation archive; specify the actual model.rax path or match the live GPU layer count");
    std::cout<<"rax_actual_cache_begin=yes model="<<path<<" archive="<<archive.path
        <<" projections="<<catalog.specs.size()<<" slots_per_tensor="<<archive.slots
        <<" record_bytes="<<stride<<" max_samples=6 full_model_loaded=no"<<std::endl;
    const bool routing=route_profile(catalog,source,archive);
    ps::LegacyOperations reader(archive.path,catalog.file_bytes,std::uint64_t(archive.slots)*catalog.specs.size(),stride);
    const auto temp=fs::temp_directory_path()/("rax-real-data-"+std::to_string(Clock::now().time_since_epoch().count()));
    struct Cleanup{fs::path path;~Cleanup(){std::error_code ec;fs::remove_all(path,ec);}} cleanup{temp};
    Counts totals;
    std::uint64_t indexed=0,readable=0,min_layer=archive.slots,max_layer=0,empty_layers=0,full_layers=0;
    for(std::size_t layer=0;layer<catalog.specs.size();++layer){
        const auto inv=reader.inventory(layer*std::uint64_t(archive.slots),archive.slots);
        indexed+=inv.indexed;readable+=inv.readable;
        min_layer=std::min(min_layer,inv.indexed);max_layer=std::max(max_layer,inv.indexed);
        empty_layers+=inv.indexed==0;full_layers+=inv.indexed==archive.slots;
    }
    const auto capacity=std::uint64_t(archive.slots)*catalog.specs.size();
    std::cout<<"rax_actual_archive_inventory indexed_records="<<indexed<<" readable_index_words="<<readable
        <<" capacity="<<capacity<<" min_per_projection="<<min_layer<<" max_per_projection="<<max_layer
        <<" empty_projections="<<empty_layers<<" full_projections="<<full_layers
        <<" payloads_validated=sample_only"<<std::endl;
    unsigned samples=0;
    for(auto layer:layers(catalog)){
        const auto report=reader.sample(layer*std::uint64_t(archive.slots),archive.slots,2,
            [&](std::uint64_t at,const ps::Bytes& data){
                try{replay(catalog.specs[layer],source,archive.slots,unsigned(at%archive.slots),data,
                    temp/std::to_string(samples++),totals);}
                catch(const std::exception& e){++totals.errors;std::cerr<<"rax_actual_record=failed tensor="
                    <<catalog.specs[layer].name<<" slot="<<at%archive.slots<<" reason="<<e.what()<<std::endl;}
            });
        totals.errors+=unsigned(report.rejected);
        std::cout<<"rax_actual_archive_sample tensor="<<catalog.specs[layer].name<<" indexed="<<report.indexed
            <<" valid="<<report.valid<<" corrupt="<<report.rejected<<std::endl;
    }
    source.check();
    std::cout<<"rax_actual_cache_summary compared="<<totals.compared<<" exact="<<totals.parity
        <<" archive_hits="<<totals.archive_hits<<" cold_stores="<<totals.cold_stores<<" warm_hits="<<totals.warm_hits
        <<" rebound_hits="<<totals.rebound_hits<<" restart_hits="<<totals.restart_hits<<" partial_checks="<<totals.partial_checks
        <<" routing_restored="<<(routing?"yes":"no")<<" gguf_weight_bytes_read="<<totals.gguf_bytes
        <<" errors="<<totals.errors<<" elapsed_ms="<<elapsed(start)
        <<" model_context_created=no kv_graph_tested=no native_executable_dispatch_tested=no"<<std::endl;
    return !totals.errors&&samples&&totals.restart_hits==samples?0:2;
}
} // namespace rax_page::diagnostic
