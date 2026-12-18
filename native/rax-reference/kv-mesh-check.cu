#include "kv-mesh.cuh"
#include "kv-mesh-tma.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

namespace mesh=roots::rax2::kv_mesh;
static void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
template<class T> struct Device {
    T* p=nullptr;
    explicit Device(std::size_t n){if(n)check(cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(T)));}
    ~Device(){if(p)cudaFree(p);}
    void upload(const std::vector<T>& v){if(!v.empty())check(cudaMemcpy(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));}
    Device(const Device&)=delete;
    Device& operator=(const Device&)=delete;
};
struct Q8 { __half d;std::int8_t qs[32]; };
static_assert(sizeof(Q8)==mesh::q8_block_bytes,"quant ABI");

static void run(int dk,int dv,int n,int segments,bool quant,bool all_mask,bool with_sink,float softcap,
                bool padded=false,bool projected=false,bool memo_value=false,bool timing=false,bool contiguous=false,bool interleaved=false,
                bool residency=false){
    constexpr int heads=6,kv_heads=2;
    std::mt19937 rng(412u+unsigned(dk+dv+n));
    std::uniform_real_distribution<float> rnd(-2.f,2.f);
    std::vector<float> q(heads*dk),k(kv_heads*n*dk),v(kv_heads*n*dv),sinks(heads);
    for(auto& x:q)x=rnd(rng)*3.f;
    for(auto& x:k)x=rnd(rng);
    for(auto& x:v)x=rnd(rng);
    for(auto& x:sinks)x=rnd(rng);
    std::vector<__half> kh(k.size()),vh(v.size()),mask(n);
    std::vector<Q8> kq(quant?k.size()/32:0),vq(quant?v.size()/32:0);
    auto encode=[&](std::vector<float>& raw,std::vector<__half>& h,std::vector<Q8>& q8){
        if(quant){
            for(std::size_t i=0;i<q8.size();++i){
                q8[i].d=__float2half_rn(0.03125f);
                for(int j=0;j<32;++j){
                    auto& x=raw[i*32+j];
                    q8[i].qs[j]=std::int8_t(std::nearbyint(x*32.f));
                    x=0.03125f*q8[i].qs[j];
                }
            }
        }else{
            for(std::size_t i=0;i<raw.size();++i){h[i]=__float2half_rn(raw[i]);raw[i]=__half2float(h[i]);}
        }
    };
    // Masked but physically backed F16 rows may contain arbitrary data.
    // In the residency test, poison them to detect accidental NaN leakage
    // through the MMA score or weighted value accumulation.
    if(residency&&!quant&&!contiguous&&!padded&&!all_mask){
        for(int h=0;h<kv_heads;++h)for(int t=0;t<n;t+=7){
            for(int d=0;d<dk;++d)k[(std::size_t(h)*n+t)*dk+d]=NAN;
            for(int d=0;d<dv;++d)v[(std::size_t(h)*n+t)*dv+d]=NAN;
        }
    }
    encode(k,kh,kq);encode(v,vh,vq);
    // Actual GGML KV views may interleave heads within each token row.
    // Keep the independent oracle head-major; reorder only device storage.
    auto interleave=[&](auto& data,int row){
        if(!interleaved)return;
        auto src=data;
        for(int h=0;h<kv_heads;++h)for(int t=0;t<n;++t)
            std::copy_n(src.data()+(std::size_t(h)*n+t)*row,row,
                data.data()+(std::size_t(t)*kv_heads+h)*row);
    };
    if(quant){interleave(kq,dk/32);interleave(vq,dv/32);}
    else {interleave(kh,dk);interleave(vh,dv);}
    for(int i=0;i<n;++i)mask[i]=__float2half_rn(all_mask||(padded&&(i<n/3||i>=n/2))||(!contiguous&&n>1&&i%7==0)?
        -INFINITY:float(i%5)*-0.125f);
    Device<float> dq(q.size()),ds(with_sink?sinks.size():0),out(heads*dv);
    Device<__half> dkh(quant?0:kh.size()),dvh(quant?0:vh.size()),dm(mask.size());
    Device<Q8> dkq(kq.size()),dvq(vq.size());
    dq.upload(q);dm.upload(mask);if(with_sink)ds.upload(sinks);
    if(quant){dkq.upload(kq);dvq.upload(vq);}else{dkh.upload(kh);dvh.upload(vh);}
    mesh::Params p{};
    p.query=reinterpret_cast<const char*>(dq.p);
    p.mask=reinterpret_cast<const char*>(dm.p);p.sinks=ds.p;p.output=out.p;
    auto make_view=[&](const void* ptr,int d){
        const std::size_t row=quant?std::size_t(d/32)*sizeof(Q8):std::size_t(d)*sizeof(__half);
        return mesh::View{static_cast<const char*>(ptr),interleaved?row*kv_heads:row,
            interleaved?row:row*n,quant?mesh::Format::q8_0:mesh::Format::f16};
    };
    p.k=make_view(quant?static_cast<const void*>(dkq.p):dkh.p,dk);
    p.v=make_view(quant?static_cast<const void*>(dvq.p):dvh.p,dv);
    p.query_head_stride=dk*sizeof(float);p.output_head_stride=dv*sizeof(float);
    p.dk=dk;p.dv=dv;p.tokens=n;p.heads=heads;p.key_heads=kv_heads;p.value_heads=kv_heads;p.mask_heads=1;
    p.segments=segments;p.scale=1.0f/std::sqrt(float(dk));p.softcap=softcap;
    // Old device KV tail deliberately differs from the expected producer
    // result. A kernel reading the old tail cannot pass this oracle.
    constexpr int cols=32;
    std::vector<float> activation(cols),memo_v(kv_heads*dv);
    std::vector<Q8> kw(kv_heads*dk),vw(kv_heads*dv);
    Device<float> activation_device(projected?cols:0),memo_device(projected&&memo_value?memo_v.size():0);
    Device<Q8> kw_device(projected?kw.size():0),vw_device(projected?vw.size():0);
    mesh::ProjectedTail tail{};
    if(projected){
        if(quant||padded||all_mask||interleaved||n<3)throw std::runtime_error("projected test geometry");
        for(int i=0;i<cols;++i)activation[i]=float((i%11)-5)/16.f;
        auto weights=[&](std::vector<Q8>& w,std::vector<float>& cache,int dims,float* memo){
            for(int h=0;h<kv_heads;++h)for(int d=0;d<dims;++d){
                auto& row=w[h*dims+d];row.d=__float2half_rn(1.f/32.f);
                float value=0;
                for(int i=0;i<cols;++i){
                    row.qs[i]=std::int8_t((h*17+d*5+i*7)%29-14);
                    value=std::fma(activation[i],float(row.qs[i])/32.f,value);
                }
                if(memo)memo[h*dims+d]=value;
                cache[(h*n+n-1)*dims+d]=__half2float(__float2half_rn(value));
            }
        };
        weights(kw,k,dk,nullptr);weights(vw,v,dv,memo_v.data());
        activation_device.upload(activation);kw_device.upload(kw);vw_device.upload(vw);
        if(memo_value)memo_device.upload(memo_v);
        tail.activation=activation_device.p;tail.cols=cols;tail.token=n-1;
        tail.key_weights={reinterpret_cast<const char*>(kw_device.p),sizeof(Q8),std::size_t(dk)*sizeof(Q8),mesh::Format::q8_0};
        tail.value_weights={reinterpret_cast<const char*>(vw_device.p),sizeof(Q8),std::size_t(dv)*sizeof(Q8),mesh::Format::q8_0};
        tail.value_memo=memo_device.p;
    }
    Device<float> scratch(mesh::scratch_floats(p));
    // Read the output of the caller's launch only. Relaunching here would
    // overwrite the projected-tail, legacy or graph-replay result before
    // the oracle can validate it.
    auto compare=[&](const char* evaluator){
    std::vector<float> result(heads*dv);
    check(cudaMemcpy(result.data(),out.p,result.size()*sizeof(float),cudaMemcpyDeviceToHost));
    double worst=0;
    for(int h=0;h<heads;++h){
        const int kvh=h/(heads/kv_heads);
        std::vector<double> scores(n,-INFINITY);
        double m=with_sink?sinks[h]:-INFINITY;
        for(int t=0;t<n;++t){
            float bias=__half2float(mask[t]);if(bias==-INFINITY)continue;
            double dot=0;for(int j=0;j<dk;++j)
                dot+=double(q[h*dk+j])*k[(kvh*n+t)*dk+j];
            double s=dot*p.scale;if(softcap>0)s=softcap*std::tanh(s/softcap);
            scores[t]=s+bias;m=std::max(m,scores[t]);
        }
        double mass=with_sink?std::exp(sinks[h]-m):0;
        std::vector<double> acc(dv,0);
        for(int t=0;t<n;++t){
            if(scores[t]==-INFINITY)continue;
            double w=std::exp(scores[t]-m);mass+=w;
            for(int j=0;j<dv;++j)acc[j]+=w*v[(kvh*n+t)*dv+j];
        }
        for(int j=0;j<dv;++j){
            if(mass==0){if(!std::isnan(result[h*dv+j]))throw std::runtime_error("empty attention must be NaN");continue;}
            const double expected=acc[j]/mass;
            const double diff=std::abs(result[h*dv+j]-expected);
            if(!std::isfinite(result[h*dv+j])||diff>2e-4)
                throw std::runtime_error("streaming attention parity");
            worst=std::max(worst,diff);
        }
    }
    std::printf("kv_mesh_check evaluator=%s dk=%d dv=%d tokens=%d segments=%d quant=%d all_mask=%d sink=%d max_error=%.8g\n",
        evaluator,dk,dv,n,segments,int(quant),int(all_mask),int(with_sink),worst);
    };
    if(!projected){
        check(mesh::launch_legacy(p,scratch.p,nullptr));
        check(cudaDeviceSynchronize());compare("legacy");
    }
    check(projected?mesh::launch_projected(p,tail,scratch.p,nullptr):mesh::launch(p,scratch.p,nullptr));
    check(cudaDeviceSynchronize());compare(projected?"projected":"tile");
    if(projected)std::printf("rax_kv_mesh_live_projection_tile=validated memo_value=%d\n",int(memo_value));
    namespace tma=mesh::tma;
    tma::Plan tma_plan{},mma_plan{};
    const auto map_before=tma::map_stats();
    const bool tma_ready=!projected&&tma::prepare(p,tma_plan);
    const bool mma_ready=tma_ready&&tma::prepare(p,mma_plan,true)&&mma_plan.mma;
    if(residency){
        const auto kbytes=quant?kq.size()*sizeof(Q8):kh.size()*sizeof(__half);
        const auto vbytes=quant?vq.size()*sizeof(Q8):vh.size()*sizeof(__half);
        tma_plan.key_residency=mma_plan.key_residency={nullptr,reinterpret_cast<std::uintptr_t>(p.k.data),kbytes,0};
        tma_plan.value_residency=mma_plan.value_residency={nullptr,reinterpret_cast<std::uintptr_t>(p.v.data),vbytes,0};
    }
    int device=0,major=0;check(cudaGetDevice(&device));
    check(cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,device));
    if(major>=9&&contiguous&&!tma_ready)throw std::runtime_error("eligible TMA descriptor rejected");
    if(tma_ready){
        tma::Plan again{};
        if(!tma::prepare(p,again)||tma::map_stats().hits<map_before.hits+2)
            throw std::runtime_error("prepared tensor map cache not reused");
        Device<tma::Counters> stats(1);
        check(cudaMemset(stats.p,0,sizeof(tma::Counters)));
        check(tma::launch(p,tma_plan,scratch.p,nullptr,stats.p));
        check(cudaDeviceSynchronize());compare("tma");
        tma::Counters actual{};
        check(cudaMemcpy(&actual,stats.p,sizeof(actual),cudaMemcpyDeviceToHost));
        if((contiguous||residency)&&n/segments>=tma_plan.tile&&!actual.bulk)
            throw std::runtime_error("TMA kernel did not execute bulk transfers");
        if(residency&&!contiguous&&!actual.masked_bulk)
            throw std::runtime_error("physically resident masked tiles did not use TMA");
        if(!actual.bulk&&!actual.guarded&&!actual.masked_rows)throw std::runtime_error("TMA tile execution not observed");
        std::printf("rax_kv_tma_validation dk=%d tokens=%d tile=%d gqa=%d bulk_tiles=%llu guarded_tiles=%llu masked_rows=%llu map_hits=%llu residency=%d masked_bulk_tiles=%llu\n",
            dk,n,tma_plan.tile,tma_plan.group,actual.bulk,actual.guarded,actual.masked_rows,
            static_cast<unsigned long long>(tma::map_stats().hits-map_before.hits),int(residency),actual.masked_bulk);
        if(mma_ready){
            check(cudaMemset(stats.p,0,sizeof(tma::Counters)));
            check(tma::launch(p,mma_plan,scratch.p,nullptr,stats.p));
            check(cudaDeviceSynchronize());compare("tma-mma");
            check(cudaMemcpy(&actual,stats.p,sizeof(actual),cudaMemcpyDeviceToHost));
            if((contiguous||residency)&&n/segments>=mma_plan.tile&&!actual.mma)
                throw std::runtime_error("eligible MMA path did not execute");
            std::printf("rax_kv_tma_mma_validation dk=%d tokens=%d mma_tiles=%llu\n",dk,n,actual.mma);
        }
    }
    // Emulate a changing device residency proof on a fully allocated
    // test payload. Only invisible rows are marked unavailable, so a
    // correct guarded path can still consume every visible row. This
    // specifically tests live bitmap replay, not physical CUDA VMM.
    if(tma_ready&&residency&&dk==dv&&!quant&&!padded&&!contiguous&&segments==1){
        const std::size_t row=std::size_t(dk)*sizeof(__half);
        std::vector<unsigned char> bitmap(std::size_t(kv_heads)*n,1);
        for(int h=0;h<kv_heads;++h)for(int t=0;t<n;t+=7)
            bitmap[interleaved?std::size_t(t)*kv_heads+h:std::size_t(h)*n+t]=0;
        Device<unsigned char> flags(bitmap.size());flags.upload(bitmap);
        auto dynamic=tma_plan;
        dynamic.key_residency.mapped=dynamic.value_residency.mapped=flags.p;
        dynamic.key_residency.granularity=dynamic.value_residency.granularity=row;
        Device<tma::Counters> stats(1);check(cudaMemset(stats.p,0,sizeof(tma::Counters)));
        cudaStream_t stream=nullptr;cudaGraph_t graph=nullptr;cudaGraphExec_t exec=nullptr;
        check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        check(tma::launch(p,dynamic,scratch.p,stream,stats.p));
        check(cudaStreamEndCapture(stream,&graph));
        check(cudaGraphInstantiateWithFlags(&exec,graph,0));
        auto replay=[&](){
            check(cudaGraphLaunch(exec,stream));check(cudaStreamSynchronize(stream));compare("residency-replay");
            tma::Counters counters{};
            check(cudaMemcpy(&counters,stats.p,sizeof(counters),cudaMemcpyDeviceToHost));return counters;
        };
        const auto before=replay();
        if(before.masked_bulk||!before.guarded)throw std::runtime_error("unavailable masked rows admitted to DMA");
        std::fill(bitmap.begin(),bitmap.end(),1);flags.upload(bitmap);
        const auto after=replay();
        if(after.masked_bulk<=before.masked_bulk||after.bulk<=before.bulk)
            throw std::runtime_error("captured graph did not observe new residency");
        check(cudaGraphExecDestroy(exec));check(cudaGraphDestroy(graph));check(cudaStreamDestroy(stream));
        std::puts("rax_kv_residency_replay=passed");
    }
    if(timing){
        // A/B on identical device operands and launch geometry. The timing
        // includes split-state reduction, but excludes oracle/copy/creation.
        // This is kernel-level timing, not end-to-end model throughput.
        auto measure=[&](int route){
            auto launch=[&](){check(route==0?mesh::launch_legacy(p,scratch.p,nullptr):
                route==1?mesh::launch(p,scratch.p,nullptr):tma::launch(p,route==2?tma_plan:mma_plan,scratch.p,nullptr));};
            launch();check(cudaDeviceSynchronize());compare(route==0?"legacy":route==1?"tile":route==2?"tma":"tma-mma");
            for(int i=0;i<5;++i)launch();
            check(cudaDeviceSynchronize());
            cudaEvent_t start=nullptr,stop=nullptr;
            check(cudaEventCreate(&start));check(cudaEventCreate(&stop));
            check(cudaEventRecord(start));
            constexpr int repetitions=40;
            for(int i=0;i<repetitions;++i)launch();
            check(cudaEventRecord(stop));check(cudaEventSynchronize(stop));
            float elapsed=0;check(cudaEventElapsedTime(&elapsed,start,stop));
            check(cudaEventDestroy(start));check(cudaEventDestroy(stop));
            return elapsed*1000.0f/repetitions;
        };
        // Alternate ordering to reduce systematic warm-clock bias.
        const float old1=measure(0),new1=measure(1);
        const float new2=measure(1),old2=measure(0);
        const float old_us=(old1+old2)*0.5f,new_us=(new1+new2)*0.5f;
        std::printf("rax_kv_tile_ab dk=%d dv=%d tokens=%d segments=%d quant=%d legacy_us=%.3f tile_us=%.3f speedup=%.4f\n",
            dk,dv,n,segments,int(quant),old_us,new_us,old_us/new_us);
        if(tma_ready){
            const float t1=measure(2),b1=measure(1);
            const float b2=measure(1),t2=measure(2);
            const float tma_us=(t1+t2)*0.5f,base_us=(b1+b2)*0.5f;
            std::printf("rax_kv_tma_ab dk=%d tokens=%d quant=%d contiguous=%d tile_us=%.3f tma_us=%.3f speedup=%.4f residency=%d\n",
                dk,n,int(quant),int(contiguous),base_us,tma_us,base_us/tma_us,int(residency));
            if(mma_ready){
                const float m1=measure(3),s1=measure(2);
                const float s2=measure(2),m2=measure(3);
                const float m_us=(m1+m2)*0.5f,s_us=(s1+s2)*0.5f;
                std::printf("rax_kv_mma_ab dk=%d tokens=%d contiguous=%d tma_us=%.3f mma_us=%.3f speedup=%.4f\n",
                    dk,n,int(contiguous),s_us,m_us,s_us/m_us);
            }
            if(contiguous||residency){
                auto graph_measure=[&](int route){
                    cudaStream_t stream=nullptr;cudaGraph_t graph=nullptr;cudaGraphExec_t exec=nullptr;
                    check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
                    check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
                    check(route==1?mesh::launch(p,scratch.p,stream):
                        tma::launch(p,route==2?tma_plan:mma_plan,scratch.p,stream));
                    check(cudaStreamEndCapture(stream,&graph));
                    check(cudaGraphInstantiateWithFlags(&exec,graph,0));
                    check(cudaGraphLaunch(exec,stream));check(cudaStreamSynchronize(stream));compare("graph-timing");
                    for(int i=0;i<5;++i)check(cudaGraphLaunch(exec,stream));
                    check(cudaStreamSynchronize(stream));
                    cudaEvent_t start=nullptr,stop=nullptr;
                    check(cudaEventCreate(&start));check(cudaEventCreate(&stop));check(cudaEventRecord(start,stream));
                    constexpr int repetitions=40;
                    for(int i=0;i<repetitions;++i)check(cudaGraphLaunch(exec,stream));
                    check(cudaEventRecord(stop,stream));check(cudaEventSynchronize(stop));
                    float elapsed=0;check(cudaEventElapsedTime(&elapsed,start,stop));
                    check(cudaEventDestroy(start));check(cudaEventDestroy(stop));
                    check(cudaGraphExecDestroy(exec));check(cudaGraphDestroy(graph));check(cudaStreamDestroy(stream));
                    return elapsed*1000.f/repetitions;
                };
                const float tile_graph=graph_measure(1),tma_graph=graph_measure(2);
                std::printf("rax_kv_tma_graph_ab dk=%d tokens=%d quant=%d interleaved=%d tile_us=%.3f tma_us=%.3f speedup=%.4f residency=%d contiguous=%d\n",
                    dk,n,int(quant),int(interleaved),tile_graph,tma_graph,tile_graph/tma_graph,int(residency),int(contiguous));
                if(mma_ready){
                    const float mma_graph=graph_measure(3);
                    std::printf("rax_kv_mma_graph_ab dk=%d tokens=%d interleaved=%d tma_us=%.3f mma_us=%.3f speedup=%.4f\n",
                        dk,n,int(interleaved),tma_graph,mma_graph,tma_graph/mma_graph);
                }
            }
        }
    }
    if(padded){
        // Capture addresses and launch geometry once. Change which cells are
        // visible without recapturing; both newly visible and retired cells
        // must affect the output on replay.
        cudaStream_t stream=nullptr;cudaGraph_t graph=nullptr;cudaGraphExec_t exec=nullptr;
        check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        check(tma_ready?tma::launch(p,tma_plan,scratch.p,stream):mesh::launch(p,scratch.p,stream));
        check(cudaStreamEndCapture(stream,&graph));
        check(cudaGraphInstantiateWithFlags(&exec,graph,0));
        check(cudaGraphLaunch(exec,stream));check(cudaStreamSynchronize(stream));compare("graph-replay");
        for(int i=0;i<n;++i)mask[i]=__float2half_rn(i<n/2?
            -INFINITY:float(i%3)*-0.25f);
        dm.upload(mask);
        check(cudaGraphLaunch(exec,stream));check(cudaStreamSynchronize(stream));compare("graph-replay");
        for(auto& value:mask)value=__float2half_rn(-INFINITY);
        dm.upload(mask);
        check(cudaGraphLaunch(exec,stream));check(cudaStreamSynchronize(stream));compare("graph-replay");
        check(cudaGraphExecDestroy(exec));check(cudaGraphDestroy(graph));check(cudaStreamDestroy(stream));
        std::puts(tma_ready?"rax_kv_tma_graph_replay=mask_changed_exact_span":"rax_kv_mesh_graph_replay=mask_changed_exact_span");
    }
}
// Same graph, different backing data and generations: a cached row
// digest is valid only until its owner publishes another generation.
static void check_recursive_generation(){
    namespace memo=mesh::memo;
    constexpr int d=128,n=128,heads=4,segments=2;
    constexpr unsigned slots=256;
    std::vector<float> q(heads*d);
    std::vector<__half> k(n*d),v(n*d),mask(n,__float2half_rn(0.0f));
    std::vector<std::uint64_t> generations(n,1);
    for(std::size_t i=0;i<q.size();++i)q[i]=float(int(i%17)-8)*0.125f;
    for(std::size_t i=0;i<k.size();++i){
        k[i]=__float2half_rn(float(int(i%19)-9)*0.125f);
        v[i]=__float2half_rn(float(int(i%13)-6)*0.25f);
    }
    Device<float> dq(q.size()),out(heads*d);
    Device<__half> dk(k.size()),dv(v.size()),dm(mask.size());
    Device<std::uint64_t> gen(n);
    Device<memo::CachedRow> row_cache(n);
    Device<memo::Record> records(slots);
    Device<memo::Stats> stats(1);
    dq.upload(q);dk.upload(k);dv.upload(v);dm.upload(mask);gen.upload(generations);
    check(cudaMemset(row_cache.p,0,n*sizeof(memo::CachedRow)));
    check(cudaMemset(records.p,0,slots*sizeof(memo::Record)));
    check(cudaMemset(stats.p,0,sizeof(memo::Stats)));
    mesh::Params p{};
    p.query=reinterpret_cast<const char*>(dq.p);p.mask=reinterpret_cast<const char*>(dm.p);
    p.k={reinterpret_cast<const char*>(dk.p),d*sizeof(__half),n*d*sizeof(__half),mesh::Format::f16};
    p.v={reinterpret_cast<const char*>(dv.p),d*sizeof(__half),n*d*sizeof(__half),mesh::Format::f16};
    p.output=out.p;p.query_head_stride=d*sizeof(float);p.output_head_stride=d*sizeof(float);
    p.dk=d;p.dv=d;p.tokens=n;p.heads=heads;p.key_heads=1;p.value_heads=1;p.mask_heads=1;
    p.segments=segments;p.scale=1.0f/std::sqrt(float(d));
    mesh::tma::Plan plan{};
    if(!mesh::tma::prepare(p,plan,true)){std::puts("rax_kv_recursive_generation=unsupported");return;}
    if(plan.group!=heads)throw std::runtime_error("recursive generation test group");
    Device<float> scratch(mesh::scratch_floats(p));
    memo::Table table{records.p,slots,stats.p};
    memo::RowCache cache{gen.p,row_cache.p,n,1};
    cudaStream_t stream=nullptr;cudaGraph_t graph=nullptr;cudaGraphExec_t exec=nullptr;
    check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
    check(mesh::tma::launch(p,plan,scratch.p,stream,nullptr,table,nullptr,cache));
    check(cudaStreamEndCapture(stream,&graph));
    check(cudaGraphInstantiateWithFlags(&exec,graph,0));
    const auto read=[&](){
        std::vector<float> result(heads*d);
        check(cudaMemcpy(result.data(),out.p,result.size()*sizeof(float),cudaMemcpyDeviceToHost));
        return result;
    };
    const auto counters=[&](){
        memo::Stats s{};check(cudaMemcpy(&s,stats.p,sizeof(s),cudaMemcpyDeviceToHost));return s;
    };
    const auto replay=[&](){
        check(cudaGraphLaunch(exec,stream));check(cudaStreamSynchronize(stream));
        const auto actual=read();
        check(mesh::tma::launch(p,plan,scratch.p,stream));check(cudaStreamSynchronize(stream));
        const auto expected=read();
        if(std::memcmp(actual.data(),expected.data(),actual.size()*sizeof(float)))
            throw std::runtime_error("recursive memo changed native attention");
        return actual;
    };
    auto first=replay();const auto cold=counters();
    auto repeat=replay();const auto warm=counters();
    if(first!=repeat||warm.hits-cold.hits!=segments||
       warm.hashed_rows!=cold.hashed_rows||warm.row_digest_hits-cold.row_digest_hits!=n)
        throw std::runtime_error("recursive generation failed to reuse unchanged rows");
    // Change a visible value row and publish its new generation.
    for(int i=0;i<d;++i)v[17*d+i]=__float2half_rn(7.0f);
    dv.upload(v);generations[17]=2;gen.upload(generations);
    auto changed=replay();const auto updated=counters();
    if(changed==first||updated.hashed_rows-warm.hashed_rows!=1||
       updated.row_digest_hits-warm.row_digest_hits!=n-1||
       updated.hits-warm.hits!=segments-1)
        throw std::runtime_error("recursive generation failed to reject stale row");
    // An unknown generation must be hashed directly, never treated as
    // an immutable old row, even if the physical address is unchanged.
    for(int i=0;i<d;++i)v[17*d+i]=__float2half_rn(-9.0f);
    dv.upload(v);generations[17]=0;gen.upload(generations);
    if(replay()==changed||counters().hashed_rows-updated.hashed_rows!=1)
        throw std::runtime_error("unknown generation was reused");
    check(cudaGraphExecDestroy(exec));check(cudaGraphDestroy(graph));check(cudaStreamDestroy(stream));
    std::puts("rax_kv_recursive_generation=passed exact_graph_replay=yes changed_row_rejected=yes unknown_generation_rejected=yes");
}
int main(){
    int devices=0;auto status=cudaGetDeviceCount(&devices);
    if(status!=cudaSuccess||!devices){std::puts("CUDA device unavailable");return 77;}
    try{
        // Qualify the actual hardware path before irregular mask tests.
        // A contiguous short case must report bulk and MMA tiles > 0.
        std::puts("rax_kv_tma_smoke_begin");std::fflush(stdout);
        run(128,128,128,1,false,false,false,0,false,false,false,false,true);
        std::puts("rax_kv_tma_smoke_pass");
        check_recursive_generation();
        // Fully backed rows with irregular logical masks, including
        // NaNs in masked K/V and graph replay after bitmap growth.
        run(128,128,128,1,false,false,false,0,false,false,false,false,false,false,true);
        run(128,128,8192,16,false,false,false,0,false,false,false,true,false,true,true);
        run(256,256,8192,16,true,false,true,12,false,false,false,true,false,true,true);
        run(512,512,8192,16,false,false,false,0,false,false,false,true,false,false,true);
        run(64,96,1,1,false,false,true,0);
        run(64,96,1,1,false,false,false,0);
        run(64,96,257,1,false,false,false,0);
        run(128,128,257,5,true,false,false,0);
        run(256,256,1025,8,false,false,true,12);
        run(512,512,259,4,true,false,true,8);
        run(128,64,257,5,false,true,false,0);
        run(128,64,257,5,false,true,true,0);
        // Long padded/sliding extents with internal holes and empty segments.
        run(128,128,2049,7,false,false,false,0,true);
        run(256,256,2049,9,true,false,true,12,true);
        run(512,512,513,4,true,false,false,0,true);
        run(64,96,257,1,false,false,false,0,false,true,false);
        run(128,128,257,5,false,false,true,8,false,true,true);
        run(128,128,128,1,false,false,false,0,false,false,false,true);
        run(128,128,8192,16,false,false,false,0,false,false,false,true);
        run(256,256,8192,16,true,false,true,12,false,false,false,true);
        run(512,512,8192,16,false,false,false,0,false,false,false,true);
        // Dense masks prove actual TMA transfers rather than only guarded fallback.
        run(128,128,8192,16,false,false,false,0,false,false,false,true,true);
        run(256,256,8192,16,true,false,true,12,false,false,false,true,true);
        run(512,512,8192,16,false,false,false,0,false,false,false,true,true);
        run(256,256,8192,16,false,false,false,0,false,false,false,true,true,true);
        run(256,256,8192,16,true,false,true,12,false,false,false,true,true,true);
        std::puts("rax_kv_mesh_qualification=passed");return 0;
    }catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}
}
