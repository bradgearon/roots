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
inline bool route_profile(const Catalog& catalog,const Source& source,const Candidate& archive,const fs::path& temp){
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
    if(!restored){
        std::cout<<"rax_cache_stage mechanism=routing_profile status=not_available"<<std::endl;return false;
    }
    {
        rg::Groups twin(catalog.specs.size(),predictive,catalog.experts(),catalog.active_experts());
        need(twin.restore_profile(profile.profile())&&twin.heat()==profile.heat(),"routing profile restored rank differs");
    }
    const auto stride=om::record_words(catalog.specs.front().ready_plan.input_bytes/4,
        catalog.specs.front().ready_plan.id_bytes/4,catalog.specs.front().ready_plan.output_bytes/4)*4;
    ps::LegacyOperations reader(archive.path,catalog.file_bytes,std::uint64_t(archive.slots)*catalog.specs.size(),stride);
    std::vector<std::size_t> touched;
    unsigned observed=0;
    profile.begin();
    for(auto layer:layers(catalog)){
        const auto& p=catalog.specs[layer].ready_plan;
        reader.sample(layer*std::uint64_t(archive.slots),archive.slots,1,[&](auto,const auto& data){
            std::vector<std::uint32_t> ids(p.slots);
            std::memcpy(ids.data(),data.data()+4+p.input_bytes,p.id_bytes);
            for(auto id:ids)need(id<catalog.experts(),"routing recorded expert range");
            for(unsigned i=0;i<2;++i)profile.observe(layer,ids.data(),ids.size());
            for(auto id:ids)touched.push_back(layer*catalog.experts()+id);
            ++observed;
        });
    }
    need(observed&&profile.lookups()==2*observed&&profile.hits()==observed,"routing actual group reuse");
    const auto checkpoint=profile.profile(true);profile.finish();
    const auto expected=profile.heat();
    for(auto i:touched)need(expected[i]!=0,"routing observation not learned");
    need(profile.profile()==checkpoint,"routing heat retirement/checkpoint");
    const auto count=std::max<std::size_t>(1,expected.size()/4);
    const auto order=profile.refill_order(count);
    std::vector<std::size_t> ranked;
    for(std::size_t i=0;i<expected.size();++i)if(expected[i])ranked.push_back(i);
    std::sort(ranked.begin(),ranked.end(),[&](auto a,auto b){return expected[a]!=expected[b]?expected[a]>expected[b]:a<b;});
    ranked.resize(std::min(count,ranked.size()));
    auto sorted=order;std::sort(sorted.begin(),sorted.end());std::sort(ranked.begin(),ranked.end());
    need(sorted==ranked,"routing refill does not select hottest expert set");
    {ps::Store writer(temp,0,0,0,profile.profile_bytes());need(writer.profile(checkpoint,true),"routing profile queue");}
    rg::Groups reopened(catalog.specs.size(),predictive,catalog.experts(),catalog.active_experts());
    {ps::Store reader2(temp,0,0,0,profile.profile_bytes());
        need(reopened.restore_profile(reader2.restore_profile(profile.profile_bytes())),"routing profile reopen");}
    need(reopened.profile()==checkpoint&&reopened.heat()==expected,"routing profile restart parity");
    std::cout<<"rax_cache_stage mechanism=routing_heat_group_refill_restart status=pass observations="<<2*observed
        <<" group_hits="<<profile.hits()<<" refill_count="<<order.size()
        <<" group_masks_persisted=no heat_persisted=yes"<<std::endl;
    return true;
}
inline bool verify_kv_prefix(ps::LegacyOperations& reader,const fs::path& temp){
    auto sample=reader.sample_kv(32ull*1024*1024);
    std::cout<<"rax_actual_kv_inventory bank_valid="<<(sample.bank_valid?"yes":"no")
        <<" indexed="<<sample.indexed<<" rejected="<<sample.rejected<<" oversized="<<sample.oversize<<std::endl;
    need(!sample.rejected,"actual KV archive checksum/extent");
    if(sample.data.empty()){
        std::cout<<"rax_cache_stage mechanism=kv_prefix_archive status=not_available"<<std::endl;return false;
    }
    std::uint64_t n=0,bytes=0;
    std::memcpy(&n,sample.data.data(),8);std::memcpy(&bytes,sample.data.data()+8,8);
    std::vector<std::int32_t> tokens(std::size_t(n)+1,0);
    std::memcpy(tokens.data(),sample.data.data()+16,std::size_t(n)*4);
    need(std::all_of(tokens.begin(),tokens.end(),[](auto token){return token>=0;}),"actual KV tokens negative");
    const auto* payload=sample.data.data()+16+std::size_t(n)*4;
    roots::rax2::prompt::MultiMemo memo(std::size_t(bytes)+std::size_t(n)*4+64);
    need(memo.prepare(tokens,std::size_t(n),std::size_t(bytes)),"actual KV prefix prepare");
    std::memcpy(memo.write_data(),payload,std::size_t(bytes));
    need(memo.commit(std::size_t(bytes))&&memo.match(tokens)==n&&memo.state_size()==bytes&&
        std::memcmp(memo.data(),payload,std::size_t(bytes))==0,"actual KV prefix exact lookup");
    auto unequal=tokens;unequal[0]=tokens[0]==0?1:0;
    need(!memo.match(unequal),"actual KV prefix mismatch accepted");
    tokens.pop_back();
    need(!memo.match(tokens)&&memo.match(tokens,true)==n,"KV leave-live-token rule");
    // Verify the actual payload through the ordinary asynchronous writer
    // and model-scoped restoration API using only a temporary archive.
    const auto cap=std::uint64_t(sample.data.size())+sizeof(ps::IndexedArchive::Entry)+4096;
    {ps::Store writer(temp,0,0,cap,0);need(writer.kv(tokens,payload,std::size_t(bytes),true),"actual KV checkpoint queue");}
    unsigned restored=0;
    {ps::Store reopened(temp,0,0,cap,0);
        reopened.restore_kv(std::size_t(n)+1,UINT32_MAX,[&](const auto& key,std::size_t count,const auto* data,std::size_t size){
            need(count==n&&size==bytes&&std::equal(tokens.begin(),tokens.end(),key.begin())&&
                std::memcmp(data,payload,size)==0,"KV checkpoint restart payload");
            ++restored;return true;
        });
    }
    need(restored==1,"actual KV checkpoint not restored");
    std::cout<<"rax_cache_stage mechanism=kv_prefix_archive status=pass tokens="<<n<<" bytes="<<bytes
        <<" exact_prefix=yes mismatch_rejected=yes live_tail=yes restart=yes opaque_state_only=yes"<<std::endl;
    return true;
}
struct Counts{
    unsigned compared=0,parity=0,archive_hits=0,cold_stores=0,warm_hits=0,rebound_hits=0,restart_hits=0,partial_checks=0,errors=0;
    unsigned bypass_checks=0,prepared_checks=0,pressure_checks=0,rehash_checks=0;
    std::uint64_t gguf_bytes=0;
};
inline void replay(const Spec& spec,const Source& source,unsigned slots,unsigned archive_slot,
        const ps::Bytes& bytes,const fs::path& temp,Counts& totals){
    const auto start=Clock::now();
    auto stage=[&](const char* name){
        std::cout<<"rax_cache_stage tensor="<<spec.name<<" slot="<<archive_slot<<" mechanism="<<name
            <<" status=pass"<<std::endl;
    };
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
    ++totals.parity;stage("archive_numeric_parity");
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
    auto execute=[&](bool hit,rt::RoutedPartialMemo partial={},const std::uint32_t* reference=nullptr,bool rejected=false){
        submit_memo(partial);ck(cudaDeviceSynchronize());check();
        std::uint32_t s[2]{},err=0;state.get(s);error.get(&err);
        need(!err&&s[0]==unsigned(hit)&&(rejected?s[1]==slots:s[1]<slots),"actual operation memo lookup/admission state");
        need(std::equal(output.begin(),output.end(),reference?reference:expected),"actual operation memo bitwise parity");
        return s[1];
    };
    // Preserve exact original slot placement, so a stale/incompatible
    // archive hash bucket is diagnosed rather than concealed by rehashing.
    std::memcpy(memo.host+std::size_t(archive_slot)*words,original.data(),stride);
    need(bind()==1,"actual archive directory count");
    execute(true);++totals.archive_hits;stage("archive_original_slot_lookup");
    // A real hit must not read weights or prepare the input. Make all
    // expert addresses absent and poison scratch: any recomputation
    // would return invalid-source status or change scratch.
    std::vector<rt::ExpertRegion> absent(regions.size());
    table.put(absent.data());
    std::vector<std::uint8_t> poison(scratch.bytes,0xa5),scratch_after(scratch.bytes);
    scratch.put(poison.data());
    execute(true);scratch.get(scratch_after.data());
    need(scratch_after==poison,"exact hit changed quantization scratch");
    ++totals.bypass_checks;stage("exact_hit_bypasses_weights_and_quantization");
    table.put(regions.data());
    std::memset(memo.host,0,memo.bytes);need(bind()==0,"cold directory count");
    const auto cold=execute(false);++totals.cold_stores;
    need(std::memcmp(memo.host+std::size_t(cold)*words,original.data(),stride)==0,"cold real record differs from archived key/output");
    stage("cold_store_exact_bytes");
    const auto hit_start=Clock::now();execute(true);const auto warm=elapsed(hit_start);++totals.warm_hits;stage("warm_lookup");
    // New sidecar owner, same retained RAM: production pool-rebind contract.
    meta.reset();meta=std::make_unique<Device>(std::size_t(slots)*8);
    need(bind()==1,"rebound directory count");execute(true);++totals.rebound_hits;stage("retained_ram_directory_rebind");
    // Actual writer -> flush -> reopen -> restore, on a temporary archive.
    {ps::Store writer(temp,slots,stride,0,0);need(writer.operation(cold,memo.host+std::size_t(cold)*words,true),"actual record queue");}
    std::memset(memo.host,0,memo.bytes);
    {ps::Store reader(temp,slots,stride,0,0);reader.restore_operations(memo.host);
        need(reader.op_restored()==1&&reader.operation_restore_report().rejected==0,"actual record restart");}
    need(bind()==1,"restart directory count");execute(true);++totals.restart_hits;stage("writer_flush_restart");
    // Rehash the actual record into a different bounded capacity and
    // verify both duplicate rejection and the production CUDA lookup.
    const unsigned resized=slots>1?slots-1:2;
    {
        Records other(std::size_t(resized)*stride);Device other_meta(std::size_t(resized)*8);
        unsigned at=0,duplicate=0;
        need(om::import_record(other.host,resized,words,original.data(),nx,ni,at),"actual capacity import");
        need(!om::import_record(other.host,resized,words,original.data(),nx,ni,duplicate),"capacity import duplicate");
        need(directory(other,other_meta,resized,stride)==1,"capacity import directory");
        rt::OperationMemoView view{other.device,other.bytes,resized,other_meta.as<std::uint32_t>(),1,
            other_meta.as<std::uint32_t>()+resized};
        ck(rt::submit_routed_indirect_memo(p,table.as<rt::ExpertRegion>(),table.bytes,x.as<float>(),x.bytes,
            route.as<std::int32_t>(),route.bytes,y.as<float>(),y.bytes,status.as<std::uint32_t>(),status.bytes,
            scratch.ptr,scratch.bytes,view,state.as<std::uint32_t>(),nullptr,0,nullptr,0,error.as<std::uint32_t>(),nullptr));
        ck(cudaDeviceSynchronize());check();
        std::uint32_t flags[2];state.get(flags);
        need(flags[0]&&flags[1]==at&&std::equal(output.begin(),output.end(),expected),"actual capacity import replay");
    }
    ++totals.rehash_checks;stage("capacity_rehash");
    // Standalone prepared activation reuse, independent of exact memo.
    rt::RoutedPreparation prep;
    auto prepared=[&]{
        ck(rt::submit_routed_indirect(p,table.as<rt::ExpertRegion>(),table.bytes,x.as<float>(),x.bytes,
            route.as<std::int32_t>(),route.bytes,y.as<float>(),y.bytes,status.as<std::uint32_t>(),status.bytes,
            scratch.ptr,scratch.bytes,nullptr,&prep));
        ck(cudaDeviceSynchronize());check();
        need(std::equal(output.begin(),output.end(),expected),"prepared activation parity");
    };
    prepared();need(prep.materialized&&!prep.reused,"first preparation materialization");
    std::vector<std::uint8_t> prepared_bytes(scratch.bytes);scratch.get(prepared_bytes.data());
    prep.reuse=true;prepared();scratch.get(scratch_after.data());
    need(prep.materialized&&prep.reused&&prepared_bytes==scratch_after,"prepared scratch reuse");
    ++totals.prepared_checks;stage("prepared_activation_reuse");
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
        // First verify the lower tier itself, not merely that the
        // top tier suppresses its counters.
        auto lower=[&](const std::uint32_t* reference){
            ck(rt::submit_routed_indirect_partial(p,table.as<rt::ExpertRegion>(),table.bytes,
                x.as<float>(),x.bytes,route.as<std::int32_t>(),route.bytes,y.as<float>(),y.bytes,
                status.as<std::uint32_t>(),status.bytes,scratch.ptr,scratch.bytes,{partial.ptr,partial.bytes},nullptr));
            ck(cudaDeviceSynchronize());check();
            need(std::equal(output.begin(),output.end(),reference),"standalone partial memo parity");
            roots::rax2::hierarchical::Counters counts{};
            ck(cudaMemcpy(&counts,partial.ptr,sizeof(counts),cudaMemcpyDeviceToHost));return counts;
        };
        const auto initial=lower(expected);
        need(initial.selected_experts==ni&&!initial.reused_experts,"partial cold bank population");
        const auto repeated=lower(expected);
        need(repeated.reused_experts-initial.reused_experts==ni&&repeated.unchanged_pairs>initial.unchanged_pairs&&
            repeated.eligible_pairs>initial.eligible_pairs&&repeated.delta_pairs==initial.delta_pairs,"partial identical activation reuse");
        stage("partial_integer_dot_reuse");
        std::vector<std::uint32_t> reordered(ids,ids+ni);
        std::reverse(reordered.begin(),reordered.end());route.put(reordered.data());
        ordinary();const auto reversed_output=output;
        const auto reversed=lower(reversed_output.data());
        need(reversed.reused_experts-repeated.reused_experts==ni,"partial route reorder lost expert identity");
        stage("partial_route_reorder");
        route.put(ids);
        // Change a real activation by one signed quantization step in
        // a non-maximum lane, keeping the group's scale unchanged.
        std::vector<float> changed(nx);std::memcpy(changed.data(),input,p.input_bytes);
        bool changed_lane=false;
        for(unsigned group=0;group+32<=nx&&!changed_lane;group+=32){
            float max_abs=0;
            for(unsigned j=0;j<32;++j)max_abs=std::max(max_abs,std::abs(changed[group+j]));
            if(!(max_abs>0&&std::isfinite(max_abs)))continue;
            for(unsigned j=0;j<32;++j)if(std::abs(changed[group+j])<max_abs*0.5f){
                changed[group+j]+=max_abs/127.0f;changed_lane=true;break;
            }
        }
        need(changed_lane,"no real activation lane suitable for partial delta");
        x.put(changed.data());ordinary();const auto changed_output=output;
        const auto delta=lower(changed_output.data());
        need(delta.delta_pairs>reversed.delta_pairs&&delta.unchanged_pairs>reversed.unchanged_pairs,
            "partial signed-code delta did not activate");
        std::cout<<"rax_cache_delta tensor="<<spec.name<<" slot="<<archive_slot
            <<" delta_pairs="<<delta.delta_pairs-reversed.delta_pairs
            <<" unchanged_pairs="<<delta.unchanged_pairs-reversed.unchanged_pairs<<std::endl;
        stage("partial_signed_code_delta");
        x.put(input);
        execute(false,{partial.ptr,partial.bytes});
        std::vector<std::uint8_t> before(partial.bytes),after(partial.bytes);partial.get(before.data());
        execute(true,{partial.ptr,partial.bytes});partial.get(after.data());
        need(before==after,"exact hit changed partial memo bank bytes");
        ++totals.partial_checks;stage("exact_hit_bypasses_entire_partial_bank");
    }
    // Pressure test at the real slot capacity, using one genuine key
    // and minimally changed real activations that collide in its bucket.
    // All variants use the same immutable actual expert bytes.
    {
        auto hash=[&](const std::uint32_t* v){
            std::uint32_t h=0;for(unsigned j=0;j<nx+ni;++j)h^=om::mix(om::key_word(v,nx,ids,j),j);
            return h;
        };
        const auto bucket=om::bucket(hash(input),slots);
        std::vector<std::vector<std::uint32_t>> keys,results;
        keys.emplace_back(input,input+nx);results.emplace_back(expected,expected+ny);
        need(nx>=16,"pressure fixture needs an unsampled activation word");
        for(unsigned salt=1;salt<65536&&keys.size()<=bucket.width;++salt){
            auto variant=keys.front();variant[1]^=salt;
            if(om::bucket(hash(variant.data()),slots).first!=bucket.first)continue;
            need(om::fingerprint(variant.data(),nx,ids,ni)==original[0],"collision fixture fingerprint");
            x.put(variant.data());ordinary();keys.push_back(std::move(variant));results.push_back(output);
        }
        need(keys.size()==std::size_t(bucket.width)+1,"insufficient real-key collision variants");
        std::memset(memo.host,0,memo.bytes);bind();
        for(unsigned j=0;j<bucket.width;++j){
            x.put(keys[j].data());execute(false,{},results[j].data());
        }
        for(unsigned j=0;j<bucket.width;++j){
            x.put(keys[j].data());execute(true,{},results[j].data());
        }
        std::vector<std::uint32_t> snapshot(memo.host,memo.host+memo.bytes/4);
        x.put(keys.back().data());execute(false,{},results.back().data(),true);
        need(std::equal(snapshot.begin(),snapshot.end(),memo.host),"rejected key evicted protected actual record");
        for(unsigned j=0;j<bucket.width;++j){
            x.put(keys[j].data());execute(true,{},results[j].data());
        }
        // A stale fingerprint must not authorize an invalidated record.
        x.put(input);const auto at=execute(true);
        memo.host[std::size_t(at)*words]=0;
        execute(false,{},expected,true); // protected full bucket rejects this miss
        ++totals.pressure_checks;
        std::cout<<"rax_cache_pressure tensor="<<spec.name<<" slot="<<archive_slot
            <<" bucket_width="<<bucket.width<<" collision_misses="<<bucket.width-1
            <<" retained_hits="<<2*bucket.width<<" rejected=1 stale_header_rejected=yes"<<std::endl;
        stage("exact_collision_admission_retention");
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
    need(!catalog.heterogeneous,"legacy archive diagnostic requires uniform geometry");
    const auto& p=catalog.specs.front().ready_plan;
    const auto stride=om::record_words(p.input_bytes/4,p.id_bytes/4,p.output_bytes/4)*4;
    need(stride!=0,"diagnostic operation record geometry");
    Source source(path,catalog.file_bytes);
    const auto archive=choose(catalog,stride,explicit_archive);
    need(archive.slots!=0,"no compatible populated operation archive; specify the actual model.rax path or match the live GPU layer count");
    std::cout<<"rax_actual_cache_begin=yes model="<<path<<" archive="<<archive.path
        <<" projections="<<catalog.specs.size()<<" slots_per_tensor="<<archive.slots
        <<" record_bytes="<<stride<<" max_samples=6 full_model_loaded=no"<<std::endl;
    ps::LegacyOperations reader(archive.path,catalog.file_bytes,std::uint64_t(archive.slots)*catalog.specs.size(),stride);
    const auto temp=fs::temp_directory_path()/("rax-real-data-"+std::to_string(Clock::now().time_since_epoch().count()));
    struct Cleanup{fs::path path;~Cleanup(){std::error_code ec;fs::remove_all(path,ec);}} cleanup{temp};
    Counts totals;
    bool routing=false,kv_prefix=false;
    try{routing=route_profile(catalog,source,archive,temp/"routing");}
    catch(const std::exception& e){++totals.errors;std::cerr<<"rax_cache_stage mechanism=routing_profile status=fail reason="<<e.what()<<std::endl;}
    try{kv_prefix=verify_kv_prefix(reader,temp/"kv");}
    catch(const std::exception& e){++totals.errors;std::cerr<<"rax_cache_stage mechanism=kv_prefix_archive status=fail reason="<<e.what()<<std::endl;}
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
        <<" bypass_checks="<<totals.bypass_checks<<" prepared_checks="<<totals.prepared_checks
        <<" pressure_checks="<<totals.pressure_checks<<" rehash_checks="<<totals.rehash_checks
        <<" routing_restored="<<(routing?"yes":"no")<<" kv_prefix_tested="<<(kv_prefix?"yes":"no")
        <<" gguf_weight_bytes_read="<<totals.gguf_bytes
        <<" errors="<<totals.errors<<" elapsed_ms="<<elapsed(start)
        <<" model_context_created=no kv_graph_tested=no native_executable_dispatch_tested=no"<<std::endl;
    return !totals.errors&&samples&&totals.restart_hits==samples&&totals.bypass_checks==samples&&
        totals.prepared_checks==samples&&totals.pressure_checks==samples&&totals.rehash_checks==samples?0:2;
}
} // namespace rax_page::diagnostic
