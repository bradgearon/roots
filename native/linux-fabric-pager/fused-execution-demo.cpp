// Focused new execution features only: fused dispatch, reduction, sparse handoff.
#include "runtime-cuda-provider.h"
int main(int argc,char** argv){try{
    size_t mib=256;unsigned rounds=32,batches=4;
    for(int i=1;i<argc;++i){
        std::string s=argv[i];
        if((s=="--mib"||s=="--rounds"||s=="--batches")&&i+1<argc){
            auto x=std::stoull(argv[++i]);
            if(s=="--mib"){if(!x||x>1024)throw std::invalid_argument("MiB range 1..1024");mib=static_cast<size_t>(x);}
            else if(s=="--rounds"){if(!x||x>1000)throw std::invalid_argument("rounds range 1..1000");rounds=static_cast<unsigned>(x);}
            else {if(x<2||x>20)throw std::invalid_argument("batches range 2..20");batches=static_cast<unsigned>(x);}
        }else throw std::invalid_argument("unknown argument "+s);
    }
    using router_t=linux_execution_router;
    using clock=std::chrono::steady_clock;
    const size_t n=mib*1024*1024;
    auto word=[](const unsigned char* p){uint32_t v;std::memcpy(&v,p,4);return v;};
    auto require=[](bool ok,const char* why){if(!ok)throw std::runtime_error(why);};
    fabric f;f.add_device("cuda0",std::make_shared<cuda_provider>(),n);
    linux_fabric_heap::options opt;opt.preferred_device="cuda0";
    opt.pager.prepare=linux_fabric_pager::preparation::populate;
    opt.pager.lookahead=true;opt.pager.tracked_writes=true;
    linux_fabric_heap heap(f,opt);linux_execution_router router(heap,{});
    for(auto op:{router_t::operation::affine_u32,router_t::operation::sum_u32})
        router.register_backend("cuda0",op,[](allocation& a,bytes o,bytes count,const router_t::request& req){
            return dynamic_cast<cuda_allocation&>(a).fused(o,count,req);
        });
    auto* p=heap.allocate(n);
    require(heap.is_paged(p)&&heap.tracked(p),"tracked GPU allocation required");
    router_t::request transform;transform.op=router_t::operation::affine_u32;
    transform.rounds=rounds;transform.multiplier=3;transform.addend=7;
    router_t::request sum;sum.op=router_t::operation::sum_u32;
    auto advance=[&](uint32_t v){for(unsigned i=0;i<rounds;++i)v=v*3u+7u;return v;};
    uint32_t expected=0;
    for(unsigned i=0;i<batches;++i){
        expected=advance(expected);
        auto x=router.execute(p,transform);
        const auto cached=heap.describe(p).cached_host;
        require(x.selected==router_t::route::native&&x.writeback==0&&x.native.launches==1&&cached==0&&
                x.native.cache_hit==(i!=0),"fused routing/cache mismatch");
        auto y=router.execute(p,sum);
        require(y.selected==router_t::route::native&&y.writeback==0&&y.native.launches==1&&y.native.cache_hit&&
                y.result_bytes==8&&y.scalar==uint64_t(expected)*(n/4)&&heap.describe(p).cached_host==0,
                "scalar reduction mismatch");
        std::cout<<"batch="<<i+1<<" object_bytes="<<n<<" fused_rounds="<<rounds
                 <<" algorithm_passes=1 kernel_launches="<<x.native.launches
                 <<" setup_ms="<<x.native.setup_ms<<" kernel_ms="<<x.native.execution_ms
                 <<" total_ms="<<x.total_ms<<" module_cache_hit="<<(x.native.cache_hit?"yes":"no")
                 <<" sum_ms="<<y.total_ms<<" scalar="<<y.scalar<<" result_bytes="<<y.result_bytes
                 <<" host_after_gpu="<<heap.describe(p).cached_host<<" writeback_bytes="<<x.writeback+y.writeback
                 <<" validated=yes"<<std::endl;
    }
    // Full verification intentionally materializes the object only here.
    auto begin=clock::now();
    for(size_t i=0;i<n;i+=4)require(word(p+i)==expected,"full fused payload mismatch");
    auto verify_ms=std::chrono::duration<double,std::milli>(clock::now()-begin).count();
    auto host_before=heap.describe(p).cached_host;
    uint32_t first=100,last=200;
    heap.write_bytes(p,0,&first,sizeof(first));heap.write_bytes(p,n-4,&last,sizeof(last));
    auto y=router.execute(p,sum);
    uint64_t expected_sum=uint64_t(expected)*(n/4-2)+first+last;
    require(y.selected==router_t::route::native&&y.scalar==expected_sum&&y.result_bytes==8&&
            y.writeback==2*heap.page_size()&&heap.describe(p).cached_host==0,"dirty-only handoff mismatch");
    std::cout<<"verify_ms="<<verify_ms<<" host_before_handoff="<<host_before
             <<" cpu_modified_bytes=8 dirty_writeback_bytes="<<y.writeback
             <<" avoided_writeback_bytes="<<n-y.writeback<<" handoff_ms="<<y.total_ms
             <<" result_bytes="<<y.result_bytes<<" scalar="<<y.scalar
             <<" host_after_handoff="<<heap.describe(p).cached_host<<" validated=yes"<<std::endl;
    // Confirm GPU write after sparse handoff and CPU refault correctness.
    auto x=router.execute(p,transform);
    require(x.writeback==0&&word(p)==advance(first)&&word(p+n-4)==advance(last)&&word(p+4)==advance(expected),
            "post-handoff update mismatch");
    heap.free_quiescent(p);
    // New tracked CPU fallback contract, small and not a speed comparison.
    auto* small=heap.allocate(1024*1024);
    require(heap.tracked(small),"tracked CPU fallback test allocation");
    auto cpu_req=transform;cpu_req.preference=router_t::route::cpu;
    auto cpu=router.execute(small,cpu_req);
    auto forced=sum;forced.preference=router_t::route::native;
    auto reduced=router.execute(small,forced);
    require(cpu.selected==router_t::route::cpu&&reduced.scalar==uint64_t(advance(0))*(1024*1024/4)&&
            reduced.writeback==1024*1024,"tracked CPU fallback mismatch");
    heap.free_quiescent(small);
    auto* direct=heap.allocate(4096,linux_fabric_heap::placement::cpu);
    auto t=router.execute(direct,transform);auto s=router.execute(direct,sum);
    require(t.selected==router_t::route::cpu&&s.selected==router_t::route::cpu&&s.scalar==uint64_t(advance(0))*1024,
            "ordinary CPU fallback mismatch");
    bool rejected=false;try{router.execute(direct,forced);}catch(const std::logic_error&){rejected=true;}
    require(rejected,"forced unsupported route accepted");
    heap.free_quiescent(direct);
    require(f.stats("cuda0").allocated==0&&heap.stats().allocations==0,"leaked allocation");
    std::cout<<"tracked_cpu_fallback=yes ordinary_cpu_fallback=yes unavailable_native_rejected=yes released_fabric_bytes=0 validated=yes\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
