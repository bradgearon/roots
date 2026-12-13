#pragma once
#ifdef ROOTS_LLAMA_LIVE_GRAPH
#include "../memory-fabric/tensor-ggml-bridge.h"
#include "../memory-fabric/tensor-transformer-ptx.h"
#include "../memory-fabric/tensor-aot-loader.h"
#include "../memory-fabric/quantized-cuda-gemv.h"
#include <cuda.h>
#include <array>
#include <map>
#include <string>
#include <cstdlib>
#include <vector>
#include <memory>

extern "C" CUstream roots_cuda_backend_compute_stream(ggml_backend_t);
namespace roots::llama_adapter {
namespace nt=roots::memory::compute::tensor;
// The graph scheduler has retired earlier work, and the paging owner
// has published all required weight pages before invoking this adapter.
// GGML continues to own all tensor storage; no native address is retained
// in a module or graph cache. The module is independent of tensor pointers.
class live_native_pair {
    struct kernel {CUmodule module=nullptr;CUfunction fn=nullptr;};
    roots::memory::compute::tensor::tensor_module_loader loader_;
    std::map<std::pair<nt::dtype,nt::dtype>,kernel> modules_;
    std::map<std::pair<nt::dtype,nt::dtype>,kernel> gated_modules_;
    std::map<std::pair<nt::dtype,int>,kernel> down_modules_;
    std::string down_route_="generic";
    uint64_t down_generic_=0,down_warp_=0,down_vector_=0,down_stock_=0;
    bool profile_=false;
    struct event_sample {
        CUevent start=nullptr,gate=nullptr,down=nullptr;
        ~event_sample(){if(start)(void)cuEventDestroy(start);if(gate)(void)cuEventDestroy(gate);if(down)(void)cuEventDestroy(down);}
    };
    std::vector<std::unique_ptr<event_sample>> samples_;
    uint64_t ffn_count_=0,ffn_launches_=0;
    CUcontext context_=nullptr;
    CUdevice device_{};
    CUstream stream_=nullptr;
    uint64_t pairs_=0,launches_=0,macs_=0,ordered_launches_=0;
    double kernel_wall_ms_=0;
    using roots_check_tag=int;
    static void check(CUresult status,const char* action){roots::memory::native_cuda_check(status,action);}
    static bool gpu_tensor(const ggml_tensor* t,ggml_backend_buffer_type_t type){
        if(!t||!t->buffer||!t->data||!ggml_is_contiguous(t)||
           ggml_backend_buffer_get_type(t->buffer)!=type||
           ggml_backend_buffer_is_host(t->buffer)||t->ne[0]<=0||t->ne[1]<=0||
           t->ne[2]!=1||t->ne[3]!=1)return false;
        const auto base=reinterpret_cast<uintptr_t>(ggml_backend_buffer_get_base(t->buffer));
        const auto addr=reinterpret_cast<uintptr_t>(t->data);
        const auto extent=ggml_backend_buffer_get_size(t->buffer),n=ggml_nbytes(t);
        return base&&addr>=base&&addr-base<=extent&&n&&n<=extent-(addr-base)&&
            n<=UINTPTR_MAX-addr&&addr%(t->type==GGML_TYPE_F32?4:2)==0;
    }
    static bool overlaps(const ggml_tensor* a,const ggml_tensor* b){
        const auto x=reinterpret_cast<uintptr_t>(a->data),y=reinterpret_cast<uintptr_t>(b->data);
        return x<y+ggml_nbytes(b)&&y<x+ggml_nbytes(a);
    }
    static bool ffn_pair(const ggml_tensor* a,const ggml_tensor* b){
        std::string x=ggml_get_name(a),y=ggml_get_name(b);
        const std::string up=".ffn_up.weight",gate=".ffn_gate.weight";
        auto prefix=[](const std::string& s,const std::string& suffix){
            if(s.size()<=suffix.size()||s.compare(s.size()-suffix.size(),suffix.size(),suffix))return std::string{};
            return s.substr(0,s.size()-suffix.size());
        };
        auto u=prefix(x,up),g=prefix(y,gate);
        if(!u.empty()&&u==g)return true;
        u=prefix(y,up);g=prefix(x,gate);
        return !u.empty()&&u==g;
    }
    void init(){
        CUcontext current=nullptr;
        check(cuCtxGetCurrent(&current),"native pair current context");
        if(context_){
            if(current!=context_)throw std::runtime_error("native pair CUDA context changed");
            return;
        }
        if(!current)throw std::runtime_error("native pair CUDA context missing");
        check(cuCtxGetDevice(&device_),"native pair device");
        check(cuDevicePrimaryCtxRetain(&context_,device_),"retain native pair context");
        if(context_!=current){
            check(cuDevicePrimaryCtxRelease(device_),"release incompatible pair context");context_=nullptr;
            throw std::runtime_error("native pair requires GGML primary context");
        }
        check(cuStreamCreate(&stream_,CU_STREAM_NON_BLOCKING),"native pair stream");
    }
    CUfunction function(nt::dtype a,nt::dtype b){
        auto key=std::make_pair(a,b);
        auto it=modules_.find(key);if(it!=modules_.end())return it->second.fn;
        kernel k;
        const bool packed_pair=a==nt::dtype::q6_k&&b==nt::dtype::q6_k;
        const auto ptx=nt::cuda_detail::grouped_projection_ptx(a,b,false,true,false,packed_pair);
        loader_.load(&k.module,ptx);
        try{
            check(cuModuleGetFunction(&k.fn,k.module,"grouped_project"),"native grouped projection");
            modules_.emplace(key,k);
        }catch(...){(void)cuModuleUnload(k.module);throw;}
        return k.fn;
    }
public:
    live_native_pair()=default;
    int ffn_nodes()const noexcept{return down_route_=="stock"?3:4;}
    void set_profile(bool enabled){profile_=enabled;}
    void set_down_route(std::string route){if(ffn_count_||!down_modules_.empty())throw std::logic_error("FFN route already active");down_route_=std::move(route);}
    live_native_pair(const live_native_pair&)=delete;
    live_native_pair& operator=(const live_native_pair&)=delete;
    ~live_native_pair(){
        if(!context_)return;
        if(cuCtxPushCurrent(context_)!=CUDA_SUCCESS)std::abort();
        if(stream_&&cuStreamSynchronize(stream_)!=CUDA_SUCCESS)std::abort();
        samples_.clear();
        for(auto& m:modules_)if(m.second.module)(void)cuModuleUnload(m.second.module);
        for(auto& m:gated_modules_)if(m.second.module)(void)cuModuleUnload(m.second.module);
        for(auto& m:down_modules_)if(m.second.module)(void)cuModuleUnload(m.second.module);
        if(stream_)(void)cuStreamDestroy(stream_);
        CUcontext popped=nullptr;
        if(cuCtxPopCurrent(&popped)!=CUDA_SUCCESS)std::abort();
        (void)cuDevicePrimaryCtxRelease(device_);
    }
    void retire_context()noexcept{
        if(!context_)return;
        if(cuCtxPushCurrent(context_)!=CUDA_SUCCESS)std::abort();
        if(cuCtxSynchronize()!=CUDA_SUCCESS)std::abort();
        CUcontext popped=nullptr;
        if(cuCtxPopCurrent(&popped)!=CUDA_SUCCESS)std::abort();
    }
    bool eligible(ggml_backend_t backend,ggml_backend_dev_t dev,
                  ggml_backend_buffer_type_t type,ggml_tensor* const* nodes,int count)const{
        if(count<2||ggml_backend_get_device(backend)!=dev)return false;
        auto* a=nodes[0];auto* b=nodes[1];
        if(!a||!b||a->op!=GGML_OP_MUL_MAT||b->op!=GGML_OP_MUL_MAT||
           !a->src[0]||!b->src[0]||!a->src[1]||a->src[1]!=b->src[1])return false;
        auto* w=a->src[0];auto* v=b->src[0];auto* x=a->src[1];
        auto supported=[](ggml_type t){return t==GGML_TYPE_Q4_K||t==GGML_TYPE_Q6_K;};
        if(!supported(w->type)||!supported(v->type)||!ffn_pair(w,v)||
           a->type!=GGML_TYPE_F32||b->type!=GGML_TYPE_F32||x->type!=GGML_TYPE_F32||
           a->view_src||b->view_src||w->view_src||v->view_src||
           w->ne[0]!=v->ne[0]||w->ne[1]!=v->ne[1]||
           x->ne[0]!=w->ne[0]||x->ne[1]!=1||
           a->ne[0]!=w->ne[1]||b->ne[0]!=w->ne[1]||a->ne[1]!=1||b->ne[1]!=1||
           w->ne[0]<=0||w->ne[0]%256||w->ne[0]>UINT32_MAX||
           w->ne[1]<=0||w->ne[1]>(1<<20)||
           uint64_t(w->ne[0])*uint64_t(w->ne[1])>nt::max_work/2)return false;
        for(int j=2;j<GGML_MAX_SRC;++j)if(a->src[j]||b->src[j])return false;
        for(auto* t:{a,b,w,v,x})if(!gpu_tensor(t,type))return false;
        if(overlaps(a,b))return false;
        for(auto* t:{w,v,x})if(overlaps(a,t)||overlaps(b,t))return false;
        // Use the existing checked GGML -> native ISA lowering as an
        // independent geometry/format/precision validation. Addresses
        // are only logical IDs here; actual buffers were checked above.
        try{
            std::map<const ggml_tensor*,uint64_t> ids;
            auto p=nt::lower_native_ggml_nodes(std::vector<const ggml_tensor*>{a,b},
                [&](const ggml_tensor& t){
                    auto it=ids.emplace(&t,ids.size()+1).first;
                    return roots::memory::compute::range{it->second,0,ggml_nbytes(&t)};
                });
            return p.code.size()==2&&p.code[0].code==nt::op::matmul_quantized&&
                p.code[1].code==nt::op::matmul_quantized;
        }catch(const std::invalid_argument&){return false;}
         catch(const std::length_error&){return false;}
    }
    // Four-node dense FFN: gate and up projections, split GEGLU,
    // down projection. Preflight must prove the first two outputs dead
    // outside the GLU. The two kernels write GLU and down outputs only.
    bool eligible_ffn(ggml_backend_t backend,ggml_backend_dev_t dev,
                      ggml_backend_buffer_type_t type,ggml_tensor* const* nodes,int count)const{
        if(count<ffn_nodes()||!eligible(backend,dev,type,nodes,count))return false;
        auto* a=nodes[0];auto* b=nodes[1];auto* g=nodes[2];
        if(!g||g->op!=GGML_OP_GLU||ggml_get_glu_op(g)!=GGML_GLU_OP_GEGLU)return false;
        auto* gate=g->src[0];auto* up=g->src[1];
        if(!((gate==a&&up==b)||(gate==b&&up==a)))return false;
        const std::string gn=ggml_get_name(gate->src[0]),un=ggml_get_name(up->src[0]);
        const std::string gs=".ffn_gate.weight",us=".ffn_up.weight",ds=".ffn_down.weight";
        if(gn.size()<=gs.size()||gn.compare(gn.size()-gs.size(),gs.size(),gs))return false;
        const auto prefix=gn.substr(0,gn.size()-gs.size());
        if(un!=prefix+us)return false;
        auto* x=gate->src[1];
        if(g->type!=GGML_TYPE_F32||g->ne[0]!=gate->ne[0]||g->ne[1]!=1||g->view_src||!gpu_tensor(g,type))return false;
        for(int j=2;j<GGML_MAX_SRC;++j)if(g->src[j])return false;
        for(auto* t:{gate->src[0],up->src[0],x})if(overlaps(g,t))return false;
        if(down_route_=="stock")return true;
        auto* d=nodes[3];
        if(!d||d->op!=GGML_OP_MUL_MAT||d->src[1]!=g||!d->src[0]||std::string(ggml_get_name(d->src[0]))!=prefix+ds)return false;
        auto* w=d->src[0];
        if(g->type!=GGML_TYPE_F32||d->type!=GGML_TYPE_F32||
           (w->type!=GGML_TYPE_Q4_K&&w->type!=GGML_TYPE_Q6_K)||
           g->ne[0]!=gate->ne[0]||g->ne[1]!=1||w->ne[0]!=g->ne[0]||
           w->ne[0]%256||w->ne[0]>UINT32_MAX||w->ne[1]!=x->ne[0]||
           w->ne[1]<=0||w->ne[1]>(1<<20)||d->ne[0]!=w->ne[1]||d->ne[1]!=1||
           uint64_t(w->ne[0])*uint64_t(w->ne[1])>nt::max_work||
           g->view_src||d->view_src||w->view_src)return false;
        for(int j=2;j<GGML_MAX_SRC;++j)if(g->src[j]||d->src[j])return false;
        for(auto* t:{g,d,w})if(!gpu_tensor(t,type))return false;
        // Actual output allocations must not alias any live input of the
        // kernel that writes them. Dead gate/up allocations may be reused.
        for(auto* t:{gate->src[0],up->src[0],x,w})if(overlaps(g,t))return false;
        if(overlaps(d,g)||overlaps(d,w))return false;
        return true;
    }
    void run_ffn(ggml_backend_t backend,ggml_tensor* const* nodes){
        const auto start=std::chrono::steady_clock::now();
        auto* g=nodes[2];auto* d=down_route_=="stock"?nullptr:nodes[3];
        auto* gate=g->src[0];auto* up=g->src[1];
        auto* w=gate->src[0];auto* v=up->src[0];auto* x=gate->src[1];auto* dw=d?d->src[0]:nullptr;
        auto target=roots_cuda_backend_compute_stream(backend);
        if(!target)throw std::runtime_error("FFN compute stream unavailable");
        init();
        CUstreamCaptureStatus capture=CU_STREAM_CAPTURE_STATUS_NONE;
        check(cuStreamIsCapturing(target,&capture),"FFN capture state");
        if(capture!=CU_STREAM_CAPTURE_STATUS_NONE)throw std::runtime_error("FFN launch during CUDA capture");
        const auto a=nt::ggml_dtype(w->type),b=nt::ggml_dtype(v->type),dt=dw?nt::ggml_dtype(dw->type):a;
        auto key=std::make_pair(a,b);
        auto it=gated_modules_.find(key);
        if(it==gated_modules_.end()){
            kernel q;
            auto ptx=nt::cuda_detail::grouped_gelu_ptx(a,b,true,false,a==nt::dtype::q6_k&&b==nt::dtype::q6_k);
            // Raw projections are proven dead. Do not overwrite an
            // allocator-reused GLU output with the raw up projection.
            const std::string store="    st.global.f32 [%rd15],%f7;";
            auto at=ptx.find(store);
            if(at==std::string::npos||ptx.find(store,at+store.size())!=std::string::npos)
                throw std::runtime_error("FFN epilogue template mismatch");
            ptx.erase(at,store.size());
            loader_.load(&q.module,ptx);
            try{check(cuModuleGetFunction(&q.fn,q.module,"grouped_project"),"FFN gate kernel");
                it=gated_modules_.emplace(key,q).first;}
            catch(...){(void)cuModuleUnload(q.module);throw;}
        }
        // Event timing is diagnostic and deliberately opt-in. The
        // caller retires the session before reading elapsed GPU times.
        event_sample* sample=nullptr;
        auto start_sample=[&](){
            if(!profile_)return;
            auto p=std::make_unique<event_sample>();
            check(cuEventCreate(&p->start,CU_EVENT_DEFAULT),"FFN start event");
            check(cuEventCreate(&p->gate,CU_EVENT_DEFAULT),"FFN gate event");
            if(d)check(cuEventCreate(&p->down,CU_EVENT_DEFAULT),"FFN down event");
            sample=p.get();samples_.push_back(std::move(p));
            check(cuEventRecord(sample->start,target),"FFN start record");
        };
        CUdeviceptr out=reinterpret_cast<CUdeviceptr>(g->data),input=reinterpret_cast<CUdeviceptr>(x->data),
            wa=reinterpret_cast<CUdeviceptr>(w->data),wb=reinterpret_cast<CUdeviceptr>(v->data);
        uint32_t n=uint32_t(w->ne[1]),k=uint32_t(w->ne[0]);
        void* ga[]={&out,&input,&wa,&out,&wb,&n,&k};
        if(!d){
            start_sample();
            auto status=cuLaunchKernel(it->second.fn,n,1,1,128,1,1,0,target,ga,nullptr);
            if(status!=CUDA_SUCCESS){if(cuStreamSynchronize(target)!=CUDA_SUCCESS)std::abort();check(status,"native GLU launch");}
            if(sample)check(cuEventRecord(sample->gate,target),"FFN gate record");
            ++ffn_count_;++ffn_launches_;++down_stock_;
            kernel_wall_ms_+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
            return;
        }
        // Route 2 uses the already-qualified vector/multi-row Q6 GEMV.
        // Fall back to the warp GEMV if the input lacks v2.f32 alignment.
        int route=down_route_=="generic"?0:1;
        if(down_route_=="vector"&&dt==nt::dtype::q6_k&&
           reinterpret_cast<uintptr_t>(g->data)%8==0&&reinterpret_cast<uintptr_t>(dw->data)%2==0)route=2;
        auto down_key=std::make_pair(dt,route);
        auto di=down_modules_.find(down_key);
        if(di==down_modules_.end()){
            kernel q;
            const auto format=dt==nt::dtype::q4_k?roots::memory::quantized::format::q4_k:roots::memory::quantized::format::q6_k;
            const std::string ptx=route==2?std::string(roots::memory::quantized::q6_vector_rows_ptx):
                route==1?roots::memory::quantized::warp_gemv_ptx(format):nt::cuda_detail::transformer_ptx(dt);
            const char* entry=route==2?"q6_vector_rows":route==1?(dt==nt::dtype::q4_k?"q4_gemv":"q6_gemv"):"project_q4";
            loader_.load(&q.module,ptx);
            try{check(cuModuleGetFunction(&q.fn,q.module,entry),"FFN down kernel");
                di=down_modules_.emplace(down_key,q).first;}
            catch(...){(void)cuModuleUnload(q.module);throw;}
        }
        CUdeviceptr final=reinterpret_cast<CUdeviceptr>(d->data),wd=reinterpret_cast<CUdeviceptr>(dw->data);
        uint32_t m=1,dn=uint32_t(dw->ne[1]),dk=n;
        void* da[]={&final,&out,&wd,&m,&dn,&dk};
        start_sample();
        auto status=cuLaunchKernel(it->second.fn,n,1,1,128,1,1,0,target,ga,nullptr);
        if(status==CUDA_SUCCESS){
            if(sample)check(cuEventRecord(sample->gate,target),"FFN gate record");
            if(route==2){
                void* args[]={&wd,&out,&final,&dk,&dn};
                status=cuLaunchKernel(di->second.fn,(dn+3)/4,1,1,128,1,1,0,target,args,nullptr);
            }else if(route==1){
                void* args[]={&wd,&out,&final,&dk};
                status=cuLaunchKernel(di->second.fn,dn,1,1,256,1,1,0,target,args,nullptr);
            }else status=cuLaunchKernel(di->second.fn,dn,1,1,128,1,1,0,target,da,nullptr);
        }
        if(status!=CUDA_SUCCESS){if(cuStreamSynchronize(target)!=CUDA_SUCCESS)std::abort();check(status,"native FFN launch");}
        if(sample)check(cuEventRecord(sample->down,target),"FFN down record");
        ++ffn_count_;ffn_launches_+=2;
        if(route==2)++down_vector_;else if(route==1)++down_warp_;else ++down_generic_;
        kernel_wall_ms_+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    }
    void run(ggml_backend_t backend,ggml_tensor* const* nodes,bool ordered){
        using clock=std::chrono::steady_clock;
        const auto start=clock::now();
        auto* a=nodes[0];auto* b=nodes[1];
        auto* w=a->src[0];auto* v=b->src[0];auto* x=a->src[1];
        CUstream borrowed=ordered?roots_cuda_backend_compute_stream(backend):nullptr;
        if(ordered&&!borrowed)throw std::runtime_error("GGML compute stream unavailable");
        init();
        auto fn=function(nt::ggml_dtype(w->type),nt::ggml_dtype(v->type));
        CUdeviceptr da=reinterpret_cast<CUdeviceptr>(a->data),db=reinterpret_cast<CUdeviceptr>(b->data),
            wx=reinterpret_cast<CUdeviceptr>(w->data),wy=reinterpret_cast<CUdeviceptr>(v->data),
            input=reinterpret_cast<CUdeviceptr>(x->data);
        uint32_t n=uint32_t(w->ne[1]),k=uint32_t(w->ne[0]);
        void* args[]={&da,&input,&wx,&db,&wy,&n,&k};
        auto target=ordered?borrowed:stream_;
        CUstreamCaptureStatus capture=CU_STREAM_CAPTURE_STATUS_NONE;
        check(cuStreamIsCapturing(target,&capture),"native stream capture state");
        if(capture!=CU_STREAM_CAPTURE_STATUS_NONE)throw std::runtime_error("native launch during CUDA capture");
        const auto launch=cuLaunchKernel(fn,n,1,1,128,1,1,0,target,args,nullptr);
        // No fallback after a possible output write. Establish retirement
        // even on an error; otherwise abort instead of releasing live pages.
        if((!ordered||launch!=CUDA_SUCCESS)&&cuStreamSynchronize(target)!=CUDA_SUCCESS)std::abort();
        check(launch,"native grouped projection launch");
        if(ordered)++ordered_launches_;
        ++pairs_;++launches_;macs_+=2ull*n*k;
        kernel_wall_ms_+=std::chrono::duration<double,std::milli>(clock::now()-start).count();
    }
    void reset()noexcept{pairs_=launches_=macs_=ordered_launches_=ffn_count_=ffn_launches_=down_generic_=down_warp_=down_vector_=down_stock_=0;samples_.clear();kernel_wall_ms_=0;}
    void report(const std::string& label,int round,bool require_ffn=false)const{
        if(require_ffn&&(!ffn_count_||ffn_launches_!=2*ffn_count_-down_stock_||down_generic_+down_warp_+down_vector_+down_stock_!=ffn_count_||(down_route_!="generic"&&down_route_!="stock"&&!down_warp_&&!down_vector_)))throw std::runtime_error("native FFN coverage missing");
        if(require_ffn)std::cout<<"live_native_ffn validated=yes model="<<label<<" round="<<round<<" fused_ffns="<<ffn_count_<<" replaced_nodes="<<4*ffn_count_-down_stock_<<" launches="<<ffn_launches_<<" down_route="<<down_route_<<" down_generic="<<down_generic_<<" down_warp="<<down_warp_<<" down_vector="<<down_vector_<<" down_stock="<<down_stock_<<" payload_transfers=0"<<std::endl;
        if(require_ffn&&profile_){
            if(samples_.size()!=ffn_count_)throw std::runtime_error("FFN event coverage mismatch");
            double gate_ms=0,down_ms=0;
            for(const auto& p:samples_){float t=0;check(cuEventElapsedTime(&t,p->start,p->gate),"FFN gate elapsed");gate_ms+=t;
                if(p->down){check(cuEventElapsedTime(&t,p->gate,p->down),"FFN down elapsed");down_ms+=t;}}
            std::cout<<"live_native_ffn_profile validated=yes model="<<label<<" round="<<round<<" samples="<<samples_.size()<<" gate_gpu_ms="<<gate_ms<<" native_down_gpu_ms="<<down_ms<<" stock_down_excluded=yes"<<std::endl;
        }
        if((!pairs_&&!ffn_count_)||pairs_!=launches_)throw std::runtime_error("native FFN pair dispatch coverage missing");
        std::cout<<"live_native_pair validated=yes model="<<label<<" round="<<round
            <<" fused_pairs="<<pairs_<<" replaced_nodes="<<pairs_*2
            <<" launches="<<launches_<<" macs="<<macs_
            <<" ordered_launches="<<ordered_launches_<<" native_wall_ms="<<kernel_wall_ms_
            <<" timing="<<((ordered_launches_||ffn_count_)?"submission":"dispatch_and_retire")<<" aot_loads="<<loader_.aot_loads
            <<" ptx_loads="<<loader_.ptx_loads<<" payload_transfers=0"<<std::endl;
    }
};
}
#endif
