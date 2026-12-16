#pragma once
#include "native-cuda-provider.h"
#include "tensor-cuda-ptx.h"
#include "tensor-transformer-ptx.h"
#include "tensor-matrix-plan.h"
#include "tensor-projection-group.h"
#include "tensor-predictor-sample-ptx.h"
#include "tensor-optimized-ptx.h"
#include "tensor-subgraph.h"
#include "quantized-cuda-gemv.h"
#include "tensor-cuda-graph.h"
#include "tensor-aot-loader.h"
#include "tensor-attention-ptx.h"
#include "tensor-token-ptx.h"
#include "tensor-audio-matrix-ptx.h"
#include "tensor-epilogue-ptx.h"
#include "tensor-kv-ptx.h"
#include <map>
#include <tuple>
#ifdef ROOTS_TENSOR_RAX_RUNTIME
#include "../rax-reference/cuda-projection-adapter.h"
#include "../rax-reference/resident-projection-memo.h"
#endif
#include "../linux-fabric-pager/runtime-matrix-ptx.h"
namespace roots::memory::compute::tensor {
// Only a trusted owner can bind symbolic IDs to Fabric allocations.
struct cuda_binding {uint64_t object;address base;bytes extent;bool writable=true;};
enum class cuda_route { interpreter, compiled, automatic };
struct cuda_stats {
    size_t instructions=0,passes=0,launches=0,interpreted=0,compiled=0,jit_misses=0,jit_hits=0;
    size_t matrix_tensor=0,matrix_scalar=0,parallel_reductions=0,quantized_projections=0,transformer_passes=0;
    size_t fused_geglu=0,grouped_projections=0,fused_swiglu=0,fused_residual=0,fused_projection_activation=0,grouped_warp_reductions=0,grouped_compact_decodes=0,grouped_paired_decodes=0,grouped_projection_chunks=0;
    size_t tune_hits=0,tune_misses=0;
    double tune_ms=0;
    size_t specialized_gemv=0,tiled_gemm=0,packed_tensor=0,projection_chunks=0,parallel_row_ops=0;
    size_t prepared_hits=0,graph_hits=0,graph_misses=0,graph_launches=0,graph_waves=0,graph_max_width=0,graph_fused_groups=0;
    size_t tile4=0,tile8=0,tile16=0,fused_attention_heads=0,multi_attention_groups=0,fused_norm_residual=0,fused_norm_rope=0,fast_gemv_launches=0,vector_gemv_launches=0,multi_row_gemv_launches=0,dynamic_attention_heads=0,dynamic_attention_groups=0;
    size_t audio_f32_tile_launches=0;
    size_t rax_projections=0,rax_preparations=0,rax_prepared_reuses=0,rax_fallbacks=0;
    size_t rax_groups=0,rax_max_group=0,rax_memo_projections=0;
    size_t aot_loads=0,ptx_loads=0,aot_misses=0;
    uint64_t work=0,metadata_bytes=0,payload_h2d=0,payload_d2h=0,logical_bytes=0;
    double wall_ms=0,kernel_ms=0,jit_ms=0,timeline_start_ms=0,timeline_end_ms=0;
};
class cuda_executor {
    using clock=std::chrono::steady_clock;
    static double ms(clock::time_point t){return std::chrono::duration<double,std::milli>(clock::now()-t).count();}
    struct kernel {CUmodule module=nullptr;CUfunction function=nullptr;};
    std::shared_ptr<native_cuda_context> ctx_;
    tensor_module_loader module_loader_;
    CUstream stream_=nullptr;CUevent start_=nullptr,stop_=nullptr;
    CUmodule interpreter_=nullptr;CUfunction pointwise_=nullptr,sum_=nullptr,tree_=nullptr;
    kernel matrix_tensor_,matrix_scalar_,gemv_q4_,gemv_q6_,gemv_q4_warp_,gemv_q6_warp_,gemv_q6_vector_,rms_parallel_,soft_parallel_,attention_,multi_attention_,masked_attention_,norm_residual_,norm_rope_,kv_store_,window_attention_,argmax_token_,predictor_sample_,token_gather_,window_pack_,f16_weight_,transpose_f32_,channel_store_,audio_f32_tile_;
    std::map<std::tuple<dtype,projection_route,uint32_t>,kernel> projection_kernels_;
    std::map<std::tuple<dtype,uint32_t,uint32_t,uint64_t>,projection_policy> gemv_tuning_;
    std::map<std::string,CUgraphExec> graph_cache_;
    struct transformer_module {CUmodule module=nullptr;std::map<op,CUfunction> functions;};
    std::map<dtype,transformer_module> transformer_modules_;
    std::map<std::pair<dtype,dtype>,kernel> grouped_modules_,gated_modules_,grouped_warp_modules_,gated_warp_modules_;
    std::map<std::pair<dtype,dtype>,kernel> grouped_pair_modules_,gated_pair_modules_,grouped_pair_warp_modules_,gated_pair_warp_modules_;
    std::map<std::pair<dtype,dtype>,kernel> grouped_compact_modules_,gated_compact_modules_,grouped_compact_warp_modules_,gated_compact_warp_modules_;
    std::map<std::tuple<dtype,dtype,bool,bool,bool>,kernel> gelu_modules_;
    std::map<dtype,kernel> residual_modules_;
    CUdeviceptr code_=0,scratch_=0;
#ifdef ROOTS_TENSOR_RAX_RUNTIME
    CUdeviceptr rax_scratch_=0;
    std::unique_ptr<roots::rax2::projection::ResidentMemo> rax_memo_;
    static constexpr size_t rax_scratch_bytes_=256*1024;
#endif
    std::map<std::string,kernel> cache_;
    std::map<std::string,unsigned> seen_;
    std::mutex mutex_;bool failed_=false;
    static constexpr size_t max_cache=256,max_jit_ops=64,max_seen=256;
    static constexpr uint64_t max_ordered_sum=65536;
    void cleanup() noexcept {
        if(stream_&&cuStreamSynchronize(stream_)!=CUDA_SUCCESS)std::abort();
        for(auto& e:graph_cache_)(void)cuGraphExecDestroy(e.second);
        for(auto& e:projection_kernels_)if(e.second.module)(void)cuModuleUnload(e.second.module);
        for(auto* k:{&gemv_q4_,&gemv_q6_,&gemv_q4_warp_,&gemv_q6_warp_,&gemv_q6_vector_,&rms_parallel_,&soft_parallel_,&attention_,&multi_attention_,&masked_attention_,&norm_residual_,&norm_rope_,&kv_store_,&window_attention_,&argmax_token_,&predictor_sample_,&token_gather_,&window_pack_,&f16_weight_,&transpose_f32_,&channel_store_,&audio_f32_tile_})if(k->module)(void)cuModuleUnload(k->module);
        for(auto& e:cache_)if(e.second.module)(void)cuModuleUnload(e.second.module);
        if(matrix_tensor_.module)(void)cuModuleUnload(matrix_tensor_.module);
        if(matrix_scalar_.module)(void)cuModuleUnload(matrix_scalar_.module);
        if(scratch_)(void)cuMemFree(scratch_);
#ifdef ROOTS_TENSOR_RAX_RUNTIME
        rax_memo_.reset(); // graphs and stream retired above
        if(rax_scratch_)(void)cuMemFree(rax_scratch_);
#endif
        for(auto& item:gelu_modules_)if(item.second.module)(void)cuModuleUnload(item.second.module);
        for(auto& item:residual_modules_)if(item.second.module)(void)cuModuleUnload(item.second.module);
        for(auto& item:gated_modules_)if(item.second.module)(void)cuModuleUnload(item.second.module);
        for(auto& item:grouped_warp_modules_)if(item.second.module)(void)cuModuleUnload(item.second.module);
        for(auto& item:grouped_pair_modules_)if(item.second.module)(void)cuModuleUnload(item.second.module);
        for(auto& item:gated_pair_modules_)if(item.second.module)(void)cuModuleUnload(item.second.module);
        for(auto& item:grouped_pair_warp_modules_)if(item.second.module)(void)cuModuleUnload(item.second.module);
        for(auto& item:gated_pair_warp_modules_)if(item.second.module)(void)cuModuleUnload(item.second.module);
        for(auto& item:grouped_compact_modules_)if(item.second.module)(void)cuModuleUnload(item.second.module);
        for(auto& item:gated_compact_modules_)if(item.second.module)(void)cuModuleUnload(item.second.module);
        for(auto& item:grouped_compact_warp_modules_)if(item.second.module)(void)cuModuleUnload(item.second.module);
        for(auto& item:gated_compact_warp_modules_)if(item.second.module)(void)cuModuleUnload(item.second.module);
        for(auto& item:gated_warp_modules_)if(item.second.module)(void)cuModuleUnload(item.second.module);
        for(auto& item:grouped_modules_)if(item.second.module)(void)cuModuleUnload(item.second.module);
        for(auto& item:transformer_modules_)if(item.second.module)(void)cuModuleUnload(item.second.module);
        if(interpreter_)(void)cuModuleUnload(interpreter_);
        if(code_)(void)cuMemFree(code_);
        if(start_)(void)cuEventDestroy(start_);
        if(stop_)(void)cuEventDestroy(stop_);
        if(stream_)(void)cuStreamDestroy(stream_);
    }
    void init(){
        if(interpreter_)return;
        CUmodule m=nullptr;CUfunction point=nullptr,sum=nullptr,tree=nullptr;
        auto ptx=cuda_detail::interpreter_ptx();
        module_loader_.load(&m,ptx);
        try{
            native_cuda_check(cuModuleGetFunction(&point,m,"pointwise"),"resolve tensor interpreter");
            native_cuda_check(cuModuleGetFunction(&sum,m,"sum_ordered"),"resolve ordered sum");
            native_cuda_check(cuModuleGetFunction(&tree,m,"sum_tree"),"resolve parallel sum");
        }catch(...){(void)cuModuleUnload(m);throw;}
        interpreter_=m;pointwise_=point;sum_=sum;tree_=tree;
    }
    CUfunction transformer_kernel(op code,dtype type=dtype::q4_k){
        auto found=transformer_modules_.find(type);
        if(found==transformer_modules_.end()){
            transformer_module next;
            auto source=cuda_detail::transformer_ptx(type);
            module_loader_.load(&next.module,source);
            try{
                for(auto item:{std::pair<op,const char*>{op::dequant_q4_k,"dequant_q4"},
                    {op::dequant_quantized,"dequant_q4"},{op::matmul_q4_k,"project_q4"},
                    {op::matmul_quantized,"project_q4"},
                    {op::matmul_f32,"project_f32"},{op::matmul_f32_t,"project_f32"},
                    {op::rope,"rope_pairs"},{op::rope_split,"rope_split_pairs"},{op::rmsnorm,"rmsnorm_rows"},{op::softmax,"softmax_rows"}}){
                    CUfunction fn=nullptr;native_cuda_check(cuModuleGetFunction(&fn,next.module,item.second),"resolve transformer kernel");
                    next.functions.emplace(item.first,fn);
                }
                found=transformer_modules_.emplace(type,std::move(next)).first;
            }catch(...){(void)cuModuleUnload(next.module);throw;}
        }
        return found->second.functions.at(code);
    }
    CUfunction grouped_kernel(dtype a,dtype b,bool gated=false,bool warp=false,bool compact=false,bool pair=false){
        auto& modules=pair?(warp?(gated?gated_pair_warp_modules_:grouped_pair_warp_modules_):(gated?gated_pair_modules_:grouped_pair_modules_)):compact?(warp?(gated?gated_compact_warp_modules_:grouped_compact_warp_modules_):(gated?gated_compact_modules_:grouped_compact_modules_)):(warp?(gated?gated_warp_modules_:grouped_warp_modules_):(gated?gated_modules_:grouped_modules_));
        auto key=std::make_pair(a,b);
        auto found=modules.find(key);
        if(found!=modules.end())return found->second.function;
        kernel next;
        auto source=cuda_detail::grouped_projection_ptx(a,b,gated,warp,compact,pair);
        module_loader_.load(&next.module,source);
        try{
            native_cuda_check(cuModuleGetFunction(&next.function,next.module,"grouped_project"),"resolve grouped projection");
            modules.emplace(key,next);
        }catch(...){(void)cuModuleUnload(next.module);throw;}
        return next.function;
    }
    CUfunction gelu_kernel(dtype a,dtype b,bool warp,bool compact,bool pair){
        auto key=std::make_tuple(a,b,warp,compact,pair);
        auto& k=gelu_modules_[key];
        if(k.function)return k.function;
        auto source=cuda_detail::grouped_gelu_ptx(a,b,warp,compact,pair);
        return load_matrix(k,source.c_str(),"grouped_project");
    }
    CUfunction residual_kernel(dtype type){
        auto found=residual_modules_.find(type);
        if(found!=residual_modules_.end())return found->second.function;
        kernel next;
        auto source=cuda_detail::projection_residual_ptx(type);
        module_loader_.load(&next.module,source);
        try{
            native_cuda_check(cuModuleGetFunction(&next.function,next.module,"project_residual"),"resolve projection residual");
            residual_modules_.emplace(type,next);
        }catch(...){(void)cuModuleUnload(next.module);throw;}
        return next.function;
    }
    static bool residual_pair(const program& p,const instruction& a,const instruction& b){
        if(!quantized_matmul(a.code)||b.code!=op::add||!same_view(reg(p,a.dst),reg(p,b.b)))return false;
        const auto& residual=reg(p,b.a);
        const auto& output=reg(p,b.dst);
        if(overlaps(residual.address,reg(p,a.dst).address)||overlaps(output.address,residual.address))return false;
        for(auto operand:accesses(p,a))if(overlaps(output.address,operand.address))return false;
        return true;
    }
    static bool groupable(const program& p,const instruction& a,const instruction& b){
        if(!quantized_matmul(a.code)||!quantized_matmul(b.code)||
           !same_view(reg(p,a.a),reg(p,b.a)))return false;
        auto x=quant_geometry(p,a),y=quant_geometry(p,b);
        if(x.m!=y.m||x.n!=y.n||x.k!=y.k)return false;
        // A pair must commute: no read/write or write/write byte-range hazards.
        for(auto u:accesses(p,a))for(auto v:accesses(p,b))
            if((u.mode!=access::read||v.mode!=access::read)&&overlaps(u.address,v.address))return false;
        return true;
    }
    static bool norm_residual_pair(const program& p,const instruction& norm,const instruction& add){
        if(norm.code!=op::rmsnorm||add.code!=op::add)return false;
        auto other=add.a==norm.dst?add.b:add.b==norm.dst?add.a:none;
        if(other==none)return false;
        const auto& d=reg(p,add.dst).address;const auto& a=reg(p,other).address;
        if(overlaps(d,a)||overlaps(a,reg(p,norm.dst).address))return false;
        for(auto operand:accesses(p,norm))if(overlaps(d,operand.address))return false;
        return true;
    }
    static bool norm_rope_pair(const program& p,const instruction& norm,const instruction& rope){
        if(norm.code!=op::rmsnorm||rope.code!=op::rope_split||rope.a!=norm.dst||rope.dst!=norm.dst)return false;
        for(auto operand:accesses(p,norm))if(overlaps(reg(p,rope.b).address,operand.address)&&operand.mode!=access::read)return false;
        return true;
    }
    static bool short_attention(const program& p,const instruction& x,const instruction& y,const instruction& z){
        if(x.code!=op::matmul_f32_t||y.code!=op::softmax||z.code!=op::matmul_f32||
           x.dst!=y.a||y.dst!=z.a)return false;
        auto q=f32_geometry(p,x),v=f32_geometry(p,z);
        if(q.m!=1||v.m!=1||q.n>32||q.k>2048||q.n!=v.k||q.k!=v.n)return false;
        // Preserve all three distinct output views. No fusion across alias
        // hazards even when the individual instructions allow in-place use.
        const std::vector<uint16_t> reads{x.a,x.b,z.b},writes{x.dst,y.dst,z.dst};
        for(size_t j=0;j<writes.size();++j){
            for(auto a:reads)if(overlaps(reg(p,writes[j]).address,reg(p,a).address))return false;
            for(size_t k=0;k<j;++k)if(overlaps(reg(p,writes[j]).address,reg(p,writes[k]).address))return false;
        }
        return true;
    }
    static bool masked_attention(const program& p,const instruction& x,const instruction& m,const instruction& y,const instruction& z){
        if(x.code!=op::matmul_f32_t||m.code!=op::add||m.a!=x.dst||m.dst!=x.dst||
           y.code!=op::softmax||y.a!=x.dst||z.code!=op::matmul_f32||z.a!=y.dst)return false;
        auto q=f32_geometry(p,x),v=f32_geometry(p,z);
        if(q.m!=1||v.m!=1||q.n>64||q.k>2048||q.n!=v.k||q.k!=v.n)return false;
        const std::vector<uint16_t> reads{x.a,x.b,z.b,m.b},writes{x.dst,y.dst,z.dst};
        for(size_t j=0;j<writes.size();++j){
            for(auto a:reads)if(overlaps(reg(p,writes[j]).address,reg(p,a).address))return false;
            for(size_t k=0;k<j;++k)if(overlaps(reg(p,writes[j]).address,reg(p,writes[k]).address))return false;
        }
        return true;
    }
    static bool swiglu_pair(const program& p,const instruction& a,const instruction& b){
        return (a.code==op::silu||a.code==op::gelu)&&b.code==op::mul&&a.dst==b.dst&&b.a==a.dst&&
            !overlaps(reg(p,b.b).address,reg(p,a.dst).address)&&
            !overlaps(reg(p,b.b).address,reg(p,a.a).address);
    }
    static bool gated_group(const program& p,const instruction& gate,const instruction& up,
                            const instruction& activation,const instruction& product){
        // Require the exact in-place pattern and disjoint projection ranges.
        return groupable(p,gate,up)&&swiglu_pair(p,activation,product)&&
            activation.dst==gate.dst&&activation.a==gate.dst&&product.b==up.dst;
    }
    CUfunction load_matrix(kernel& k,const char* source,const char* name){
        if(k.function)return k.function;
        kernel next;
        module_loader_.load(&next.module,source);
        try{native_cuda_check(cuModuleGetFunction(&next.function,next.module,name),"resolve matrix kernel");}
        catch(...){(void)cuModuleUnload(next.module);throw;}
        k=next;return k.function;
    }
    CUfunction projection_kernel(dtype type,projection_route route,uint32_t tile,bool warp=false){
        if(route==projection_route::specialized_gemv&&warp){
            auto& k=type==dtype::q4_k?gemv_q4_warp_:gemv_q6_warp_;
            auto source=quantized::warp_gemv_ptx(type==dtype::q4_k?quantized::format::q4_k:quantized::format::q6_k);
            return load_matrix(k,source.c_str(),type==dtype::q4_k?"q4_gemv":"q6_gemv");
        }
        if(route==projection_route::specialized_gemv){
            if(type==dtype::q4_k)return load_matrix(gemv_q4_,quantized::q4_ptx,"q4_gemv");
            if(type==dtype::q6_k)return load_matrix(gemv_q6_,quantized::q6_ptx,"q6_gemv");
            throw std::invalid_argument("specialized GEMV format");
        }
        auto& k=projection_kernels_[{type,route,tile}];
        if(k.function)return k.function;
        auto source=route==projection_route::tensor_fp16?(tile==32?cuda_detail::shared_wmma_ptx(type):cuda_detail::packed_wmma_ptx(type)):
            cuda_detail::tiled_projection_ptx(type,tile);
        return load_matrix(k,source.c_str(),route==projection_route::tensor_fp16?(tile==32?"project_wmma_shared":"project_wmma"):"project_tiled");
    }
    // Tune only standalone GEMV with ready inputs, using private device
    // output. No mutation of caller destinations or host payload transfers.
    projection_policy tune_gemv(q4_geometry s,dtype type,CUdeviceptr a,CUdeviceptr b,
                                execution_options opts,cuda_stats& out){
        auto key=std::make_tuple(type,s.n,s.k,opts.launch_mac_budget);
        auto hit=gemv_tuning_.find(key);
        if(hit!=gemv_tuning_.end()){++out.tune_hits;return hit->second;}
        if(uint64_t(s.n)*s.k>max_work||s.n>65536)return projection_policy::automatic;
        auto begin=clock::now();++out.tune_misses;
        CUdeviceptr scratch=0;
        native_cuda_check(cuMemAlloc(&scratch,uint64_t(s.n)*4),"GEMV tuning scratch");
        auto best=projection_policy::generic;float best_ms=std::numeric_limits<float>::infinity();
        try{
            for(auto policy:{projection_policy::generic,projection_policy::specialized_gemv}){
                opts.projection=policy;auto plan=plan_projection(s,type,opts);
                auto fn=projection_kernel(type,plan.route,plan.token_tile);
                std::vector<float> times;
                for(unsigned trial=0;trial<4;++trial){
                    native_cuda_check(cuEventRecord(start_,stream_),"GEMV tune start");
                    for(auto chunk:plan.chunks){
                        if(plan.route==projection_route::specialized_gemv){
                            auto w=b+uint64_t(chunk.first)*storage_bytes(type,s.k),d=scratch+uint64_t(chunk.first)*4;
                            void* args[]={&w,&a,&d,&s.k};
                            native_cuda_check(cuLaunchKernel(fn,chunk.blocks,1,1,plan.threads,1,1,0,stream_,args,nullptr),"tune specialized GEMV");
                        }else{
                            void* args[]={&scratch,&a,&b,&s.m,&s.n,&s.k,&chunk.first};
                            native_cuda_check(cuLaunchKernel(fn,chunk.blocks,1,1,plan.threads,1,1,0,stream_,args,nullptr),"tune generic GEMV");
                        }
                    }
                    native_cuda_check(cuEventRecord(stop_,stream_),"GEMV tune stop");
                    native_cuda_check(cuEventSynchronize(stop_),"GEMV tune retire");
                    float elapsed=0;native_cuda_check(cuEventElapsedTime(&elapsed,start_,stop_),"GEMV tune time");
                    if(trial)times.push_back(elapsed);
                }
                std::sort(times.begin(),times.end());
                if(times[1]<best_ms){best_ms=times[1];best=policy;}
            }
        }catch(...){if(cuStreamSynchronize(stream_)!=CUDA_SUCCESS)std::abort();(void)cuMemFree(scratch);throw;}
        native_cuda_check(cuMemFree(scratch),"free GEMV tuning scratch");
        if(gemv_tuning_.size()>=128)gemv_tuning_.clear();
        gemv_tuning_.emplace(key,best);out.tune_ms+=ms(begin);return best;
    }
    CUfunction parallel_row_kernel(op code){
        auto& k=code==op::rmsnorm?rms_parallel_:soft_parallel_;
        if(k.function)return k.function;
        auto src=cuda_detail::parallel_rows_ptx();
        return load_matrix(k,src.c_str(),code==op::rmsnorm?"rmsnorm_parallel":"softmax_parallel");
    }
    CUfunction matrix_kernel(const program& p,const instruction& i,const std::vector<CUdeviceptr>& ptr,bool& tensor){
        auto s=matrix_geometry(p,i);
        CUdevice device;int major=0;
        native_cuda_check(cuCtxGetDevice(&device),"matrix device");
        native_cuda_check(cuDeviceGetAttribute(&major,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,device),"matrix capability");
        const bool eligible=s.tensor_aligned()&&major>=7&&ptr[i.a]%32==0&&ptr[i.b]%32==0&&ptr[i.dst]%32==0;
        if(i.matrix==assembly::matrix_route::tensor&&!eligible)throw std::invalid_argument("tensor route not eligible");
        if(eligible&&i.matrix!=assembly::matrix_route::scalar){
            try{auto fn=load_matrix(matrix_tensor_,assembly::matrix_tensor_ptx,"matrix_tensor");tensor=true;return fn;}
            catch(...){if(i.matrix==assembly::matrix_route::tensor)throw;}
        }
        tensor=false;return load_matrix(matrix_scalar_,assembly::matrix_scalar_ptx,"matrix_scalar");
    }
    CUfunction compiled_kernel(const std::string& ptx,cuda_stats& stats){
        auto found=cache_.find(ptx);
        if(found!=cache_.end()){++stats.jit_hits;return found->second.function;}
        if(cache_.size()>=max_cache)return nullptr;
        auto begin=clock::now();kernel k;
        module_loader_.load(&k.module,ptx);
        try{
            native_cuda_check(cuModuleGetFunction(&k.function,k.module,"pointwise"),"resolve specialized tensor kernel");
            cache_.emplace(ptx,k);
        }catch(...){(void)cuModuleUnload(k.module);throw;}
        ++stats.jit_misses;stats.jit_ms+=ms(begin);return k.function;
    }
public:
    // Opaque, owner-local ticket. Only metadata-free graphs qualify:
    // the interpreter shares mutable instruction storage across plans.
    class prepared_graph {
        friend class cuda_executor;
        const cuda_executor* owner_=nullptr;
        const fabric* fabric_=nullptr;
        std::string key_;
        std::vector<fabric::native_binding> ranges_;
        std::vector<CUdeviceptr> pointers_;
        cuda_stats stats_{};
    public:
        bool ready()const noexcept{return owner_!=nullptr;}
    };
    bool replay(fabric& f,const prepared_graph& ticket,cuda_stats& out){
        if(ticket.owner_!=this||ticket.fabric_!=&f)return false;
        const auto begin=clock::now();bool hit=false;
        f.with_allocations(ticket.ranges_,[&](const std::vector<fabric::native_span>& spans){
            for(size_t i=0;i<spans.size();++i){
                auto* b=dynamic_cast<native_cuda_buffer*>(spans[i].data);
                if(!b||b->context()!=ctx_.get()||b->native_range(spans[i].offset,spans[i].length)!=ticket.pointers_[i])
                    throw std::invalid_argument("prepared graph binding changed");
            }
            std::lock_guard<std::mutex> lock(mutex_);
            if(failed_)throw std::runtime_error("CUDA tensor executor failed");
            auto cached=graph_cache_.find(ticket.key_);
            if(cached==graph_cache_.end())return;
            native_cuda_context::scope scope(*ctx_);
            try{
                native_cuda_check(cuEventRecord(start_,stream_),"prepared start");
                native_cuda_check(cuGraphLaunch(cached->second,stream_),"prepared graph launch");
                native_cuda_check(cuEventRecord(stop_,stream_),"prepared stop");
                native_cuda_check(cuEventSynchronize(stop_),"prepared completion");
                float elapsed=0;native_cuda_check(cuEventElapsedTime(&elapsed,start_,stop_),"prepared elapsed");
                out=ticket.stats_;out.kernel_ms=elapsed;out.graph_hits=1;out.prepared_hits=1;out.graph_misses=0;out.graph_launches=1;
                out.aot_loads=out.ptx_loads=out.aot_misses=out.jit_hits=out.jit_misses=out.tune_hits=out.tune_misses=0;
                out.jit_ms=out.tune_ms=out.timeline_start_ms=out.timeline_end_ms=0;
                hit=true;
            }catch(...){failed_=true;if(cuStreamSynchronize(stream_)!=CUDA_SUCCESS)std::abort();throw;}
        });
        if(hit)out.wall_ms=ms(begin);
        return hit;
    }
    explicit cuda_executor(std::shared_ptr<native_cuda_context> ctx,
            module_load_policy policy=module_load_policy::hybrid):ctx_(std::move(ctx)),module_loader_(policy){
        if(!ctx_)throw std::invalid_argument("tensor CUDA context");
        native_cuda_context::scope scope(*ctx_);
        try{
            native_cuda_check(cuStreamCreate(&stream_,CU_STREAM_NON_BLOCKING),"tensor stream");
            native_cuda_check(cuEventCreate(&start_,0),"tensor start event");
            native_cuda_check(cuEventCreate(&stop_,0),"tensor stop event");
            native_cuda_check(cuMemAlloc(&code_,max_instructions*sizeof(cuda_detail::encoded)),"tensor instruction storage");
            native_cuda_check(cuMemAlloc(&scratch_,1024*sizeof(float)),"tensor reduction scratch");
        }catch(...){cleanup();throw;}
    }
    ~cuda_executor(){try{native_cuda_context::scope scope(*ctx_);cleanup();}catch(...){std::abort();}}
    module_load_policy module_policy()const noexcept{return module_loader_.policy();}
#ifdef ROOTS_TENSOR_RAX_RUNTIME
    // One immutable model per memo-enabled executor. Call before first graph;
    // keep the same read-only weight bindings until executor retirement.
    void configure_rax_operation_memo(std::size_t budget,const std::filesystem::path& directory,const std::string& identity,unsigned slots=16){
        std::lock_guard<std::mutex> lock(mutex_);
        if(rax_memo_||!graph_cache_.empty())throw std::logic_error("configure RAX memo before graph creation");
        native_cuda_context::scope scope(*ctx_);
        if(budget)rax_memo_=std::make_unique<roots::rax2::projection::ResidentMemo>(budget,slots,directory,identity);
    }
    void enable_rax_operation_memo(bool on){
        std::lock_guard<std::mutex> lock(mutex_);
        native_cuda_context::scope scope(*ctx_);
        if(rax_memo_)rax_memo_->enable(on);
    }
    void checkpoint_rax_operation_memo(){
        std::lock_guard<std::mutex> lock(mutex_);
        native_cuda_context::scope scope(*ctx_);
        if(!rax_memo_)return;
        native_cuda_check(cuStreamSynchronize(stream_),"RAX memo request boundary");
        if(rax_memo_->checkpoint()){
            for(auto& g:graph_cache_)(void)cuGraphExecDestroy(g.second);
            graph_cache_.clear();
            rax_memo_->grow();
        }
    }
    roots::rax2::projection::ResidentMemo::Stats rax_operation_memo_stats(){
        std::lock_guard<std::mutex> lock(mutex_);
        native_cuda_context::scope scope(*ctx_);
        return rax_memo_?rax_memo_->stats():roots::rax2::projection::ResidentMemo::Stats{};
    }
#endif
    cuda_executor(const cuda_executor&)=delete;cuda_executor& operator=(const cuda_executor&)=delete;
    // Retain compiled modules and executor scratch, but retire graph
    // instances before their external bound allocations are released.
    void clear_graphs(){
        std::lock_guard<std::mutex> lock(mutex_);
        native_cuda_context::scope scope(*ctx_);
        native_cuda_check(cuStreamSynchronize(stream_),"retire tensor graphs");
        for(auto& g:graph_cache_)(void)cuGraphExecDestroy(g.second);
        graph_cache_.clear();
    }
    cuda_stats execute(fabric& f,const program& p,const std::vector<cuda_binding>& bindings,
                       cuda_route route=cuda_route::automatic,bool fuse=true,execution_options options={},CUevent timeline_origin=nullptr,prepared_graph* prepared=nullptr){
#ifndef ROOTS_TENSOR_RAX_RUNTIME
        if(options.rax_projection!=rax_projection_policy::off||!options.rax_shape_rules.empty())throw std::invalid_argument("RAX runtime not linked into tensor executor");
#endif
        if(!options.rax_group_limit||options.rax_group_limit>16)throw std::invalid_argument("RAX group limit 1..16");
        if(options.group_contiguous_q8){
            auto lowered=lower_contiguous_q8_groups(p,options.fuse_projection_activation&&(!options.graph||options.fuse_graph));
            options.group_contiguous_q8=false;
            if(lowered.groups)return execute(f,lowered.graph,bindings,route,fuse,options,timeline_origin,prepared);
        }
        if(prepared)*prepared=prepared_graph{};
        const auto begin=clock::now();
        const auto plan=compile(p,fuse);
        if(!options.graph_cache_limit||options.graph_cache_limit>128)throw std::invalid_argument("graph cache limit");
        if(!options.launch_mac_budget||options.launch_mac_budget>max_work)throw std::invalid_argument("launch MAC budget");
        subgraph dependencies;if(options.graph)dependencies=plan_subgraph(p,fuse);
        if(route!=cuda_route::interpreter&&route!=cuda_route::compiled&&route!=cuda_route::automatic)
            throw std::invalid_argument("tensor CUDA route");
        if(bindings.empty()||bindings.size()>p.register_budget)throw std::invalid_argument("tensor CUDA binding count");
        std::vector<bool> writes(p.registers.size(),false);
        std::vector<cuda_detail::encoded> encoded;encoded.reserve(p.code.size());
        for(const auto& i:p.code){
            writes[i.dst]=true;encoded.push_back(cuda_detail::encode(i));
            if(i.code==op::sum&&reg(p,i.a).elements()>max_ordered_sum)
                throw std::invalid_argument("ordered CUDA sum limit; parallel reduction not yet supported");
        }
        for(auto pass:plan.passes)for(size_t j=1;j<pass.count;++j){
            const auto& i=p.code[pass.first+j];
            if(binary(i.code)&&same_view(reg(p,i.b),reg(p,i.dst)))encoded[pass.first+j].code+=12;
        }
        std::map<uint64_t,const cuda_binding*> by_id;std::map<uint64_t,bool> registrations;
        for(size_t i=0;i<bindings.size();++i){
            const auto& b=bindings[i];
            if(!b.object||!b.extent||b.base.offset%2||b.extent%2||b.base.space!=address_space::device_memory||
               b.extent>UINT64_MAX-b.base.offset)throw std::invalid_argument("invalid CUDA binding");
            if(!by_id.emplace(b.object,&b).second)throw std::invalid_argument("duplicate CUDA object ID");
            auto existing=registrations.emplace(b.base.registration_id,b.writable);
            // Immutable read-only aliases cannot introduce write hazards.
            if(!existing.second&&(!options.shared_readonly||existing.first->second||b.writable))
                throw std::invalid_argument("duplicate CUDA object registration");
        }
        std::vector<fabric::native_binding> native;native.reserve(p.registers.size());
        for(size_t i=0;i<p.registers.size();++i){
            const auto& v=p.registers[i];const cuda_binding* b=nullptr;
            auto found=by_id.find(v.address.object);if(found!=by_id.end())b=found->second;
            if(!b||v.address.offset>b->extent||v.address.bytes>b->extent-v.address.offset||(writes[i]&&!b->writable))
                throw std::invalid_argument("CUDA tensor outside authorized binding");
            auto location=fabric::offset(b->base,v.address.offset);
            if(location.offset%element_bytes(v.type))throw std::invalid_argument("unaligned CUDA tensor binding");
            native.push_back({location,v.address.bytes,writes[i]});
        }
        cuda_stats out;out.instructions=p.code.size();out.passes=plan.passes.size();out.work=plan.work;
        f.with_allocations(native,[&](const std::vector<fabric::native_span>& spans){
            std::vector<CUdeviceptr> ptr;ptr.reserve(spans.size());
            for(const auto& s:spans){
                auto* b=dynamic_cast<native_cuda_buffer*>(s.data);
                if(!b||b->context()!=ctx_.get())throw std::invalid_argument("CUDA tensor provider/context");
                ptr.push_back(b->native_range(s.offset,s.length));
            }
            // Lock order matches the existing fabric native engine (fabric then engine).
            std::lock_guard<std::mutex> lock(mutex_);
            if(failed_)throw std::runtime_error("CUDA tensor executor failed");
            native_cuda_context::scope scope(*ctx_);
            auto aot_before=module_loader_.aot_loads,ptx_before=module_loader_.ptx_loads,miss_before=module_loader_.aot_misses;
            init();
            std::vector<CUfunction> kernels; kernels.reserve(plan.passes.size());
            std::vector<bool> tensor_paths; tensor_paths.reserve(plan.passes.size());
            std::vector<projection_plan> projections(plan.passes.size());
            std::vector<unsigned char> paired(plan.passes.size(),0),head_counts(plan.passes.size(),0),vector_rows(plan.passes.size(),0);
            size_t pass_index=0;
            uint64_t total_projection_chunks=0;
            int major=0;CUdevice dev;
            native_cuda_check(cuCtxGetDevice(&dev),"projection device");
            native_cuda_check(cuDeviceGetAttribute(&major,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,dev),"projection capability");
            bool need_metadata=false;
#ifdef ROOTS_TENSOR_RAX_RUNTIME
            namespace rt=roots::rax2::runtime;
            namespace pa=roots::rax2::projection;
            std::vector<rt::Plan> rax_plans(plan.passes.size());
            std::vector<pa::ResidentMemo::Bound> rax_memos(plan.passes.size());
            std::vector<unsigned char> rax_members(plan.passes.size(),0);
            const bool use_rax=options.rax_projection!=rax_projection_policy::off||!options.rax_shape_rules.empty();
            auto rax_plan=[&](size_t index,rt::Plan& result){
                const auto pass=plan.passes[index];const auto& i=p.code[pass.first];
                if(pass.count!=1||!quantized_matmul(i.code)||major<7||options.projection!=projection_policy::automatic)return false;
                const auto shape=quant_geometry(p,i);
                const auto policy=select_rax_projection(shape,reg(p,i.b).type,options.rax_projection,options.rax_shape_rules);
                if(!rax_q8_eligible(shape,reg(p,i.b).type,policy,options.launch_mac_budget))return false;
                // Enum is not a serialized ABI: map the explicit policy.
                rt::Route r=rt::Route::fp32;
                switch(policy){
                    case rax_projection_policy::fp32:break;
                    case rax_projection_policy::digit8:r=rt::Route::digit8;break;
                    case rax_projection_policy::digit8_residual:r=rt::Route::digit8_residual;break;
                    case rax_projection_policy::q8_1_compat:r=rt::Route::q8_1_compat;break;
                    case rax_projection_policy::q8_1_ordered:r=rt::Route::q8_1_ordered;break;
                    default:return false;
                }
                if(!rt::prepare(result,8,shape.n,shape.k,1,r))return false;
                const auto& w=reg(p,i.b);const auto& x=reg(p,i.a);const auto& y=reg(p,i.dst);
                return result.weight_bytes==w.address.bytes&&x.address.bytes==size_t(shape.k)*4&&
                       y.address.bytes==size_t(shape.n)*4&&result.workspace_bytes<=rax_scratch_bytes_&&
                       ptr[i.a]%4==0&&ptr[i.dst]%4==0;
            };
            auto bind_rax_memo=[&](size_t index,const rt::Plan& rp){
                if(!rax_memo_)return pa::ResidentMemo::Bound{};
                const auto& op=p.code[plan.passes[index].first];
                const auto& w=reg(p,op.b);
                const auto* owner=by_id.at(w.address.object);
                if(owner->writable)return pa::ResidentMemo::Bound{};
                const pa::Binding binding{rp,0,reinterpret_cast<const void*>(ptr[op.b]),w.address.bytes,true};
                return rax_memo_->bind(&f,owner->base.registration_id,owner->base.offset+w.address.offset,binding,w.address.object,w.address.offset);
            };
            auto rax_check=[](cudaError_t status){if(status!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(status));};
            if(use_rax&&!rax_scratch_){
                // Initialize the CUDA runtime in this retained primary
                // context before entering stream capture.
                rax_check(cudaFree(nullptr));
                native_cuda_check(cuMemAlloc(&rax_scratch_,rax_scratch_bytes_),"resident RAX workspace");
            }
#endif
            // All JIT and selection completes before any destination write.
            for(auto pass:plan.passes){
                const auto& i=p.code[pass.first];CUfunction fn=nullptr;
                tensor_paths.push_back(false);
                auto index=pass_index++;
                if(paired[index]==3){kernels.push_back(nullptr);continue;}
#ifdef ROOTS_TENSOR_RAX_RUNTIME
                if(rax_plan(index,rax_plans[index])){
                    rax_members[index]=1;
                    rax_memos[index]=bind_rax_memo(index,rax_plans[index]);
                    // Grow a bounded contiguous group of commuting Q8
                    // projections. The same activation representation can
                    // serve different output widths and weights. Never
                    // cross an intervening pass or mix numerical policies.
                    const auto& first=rax_plans[index];
                    if(fuse&&first.workspace_bytes&&!rax_memos[index].id){
                        uint64_t work=uint64_t(first.rows)*first.cols;
                        for(size_t next=index+1;next<plan.passes.size()&&next-index<options.rax_group_limit;++next){
                            if(paired[next]||!rax_plan(next,rax_plans[next]))break;
                            const auto& candidate=rax_plans[next];
                            if(candidate.route!=first.route||candidate.cols!=first.cols||
                               candidate.workspace_bytes!=first.workspace_bytes||
                               uint64_t(candidate.rows)*candidate.cols>options.launch_mac_budget-work)break;
                            const auto& op=p.code[plan.passes[next].first];
                            bool safe=true;
                            for(size_t prev=index;prev<next;++prev)
                                if(!rax_group_compatible(p,p.code[plan.passes[prev].first],op)){safe=false;break;}
                            if(!safe)break;
                            // A memo hit may skip activation preparation, so it cannot
                            // serve as producer or consumer in a prepared-scratch group.
                            if(bind_rax_memo(next,candidate).id)break;
                            ++rax_members[index];paired[next]=3;
                            work+=uint64_t(candidate.rows)*candidate.cols;
                        }
                    }
                    kernels.push_back(nullptr);continue;
                }
                if(use_rax&&quantized_matmul(i.code)&&
                   reg(p,i.b).type==dtype::q8_0)++out.rax_fallbacks;
#endif
                if(fuse&&(!options.graph||options.fuse_graph)&&options.projection==projection_policy::automatic&&pass.count==1&&index+1<plan.passes.size()&&plan.passes[index+1].count==1){
                    const auto& next=p.code[plan.passes[index+1].first];
                    const bool can_group=groupable(p,i,next);
                    // For one token, a contiguous output-row slice needs
                    // only adjusted destination and packed-weight bases.
                    // Keep the same per-launch MAC limit as ordinary GEMV.
                    if(can_group&&(!options.wide_auto||major<7||quant_geometry(p,i).m<8)&&
                       (transformer_work(p,i)+transformer_work(p,next)<=options.launch_mac_budget&&uint64_t(quant_geometry(p,i).m)*quant_geometry(p,i).n<=1u<<20||
                        (options.grouped_pair_values&&quant_geometry(p,i).m==1&&
                         reg(p,i.b).type==dtype::q6_k&&reg(p,next.b).type==dtype::q6_k&&
                         !options.grouped_compact_decode&&2ull*quant_geometry(p,i).k<=options.launch_mac_budget))){
                        auto shape=quant_geometry(p,i);
                        const auto per=shape.m==1?std::min<uint64_t>(options.launch_mac_budget/(2ull*shape.k),1u<<20):uint64_t(shape.n);
                        total_projection_chunks+=(shape.n+per-1)/per;
                        if(total_projection_chunks>65536)throw std::length_error("grouped projection submission chunk limit");
                        bool gated=false,gelu=false;
                        if(options.fuse_projection_activation&&index+3<plan.passes.size()&&
                           plan.passes[index+2].count==1&&plan.passes[index+3].count==1){
                            gated=gated_group(p,i,next,p.code[plan.passes[index+2].first],p.code[plan.passes[index+3].first]);
                            gelu=gated&&p.code[plan.passes[index+2].first].code==op::gelu;
                        }
                        const bool warp=options.grouped_warp_reduction||(options.fast_gemv&&major>=7);
                        const bool pair=options.grouped_pair_values||(options.fast_gemv&&reg(p,i.b).type==dtype::q6_k&&reg(p,next.b).type==dtype::q6_k&&!options.grouped_compact_decode);
                        fn=gelu?gelu_kernel(reg(p,i.b).type,reg(p,next.b).type,warp,options.grouped_compact_decode,pair):
                            grouped_kernel(reg(p,i.b).type,reg(p,next.b).type,gated,warp,options.grouped_compact_decode,pair);
                        paired[index]=gelu?7:gated?5:1;paired[index+1]=3;
                        if(gated){paired[index+2]=3;paired[index+3]=3;}
                        kernels.push_back(fn);continue;
                    }
                    if(residual_pair(p,i,next)&&(!options.wide_auto||major<7||quant_geometry(p,i).m<8)&&transformer_work(p,i)<=options.launch_mac_budget&&uint64_t(quant_geometry(p,i).m)*quant_geometry(p,i).n<=1u<<20){
                        fn=residual_kernel(reg(p,i.b).type);
                        paired[index]=4;paired[index+1]=3;kernels.push_back(fn);continue;
                    }
                    if(swiglu_pair(p,i,next)){
                        if(route!=cuda_route::interpreter){
                            auto source=cuda_detail::compiled_ptx(encoded,pass.first,2);
                            fn=compiled_kernel(source,out);
                        }
                        if(!fn){fn=pointwise_;need_metadata=true;++out.interpreted;}
                        else ++out.compiled;
                        paired[index]=2;paired[index+1]=3;kernels.push_back(fn);continue;
                    }
                }
                if(fuse&&options.fuse_epilogues&&options.parallel_rows&&(!options.graph||options.fuse_graph)&&pass.count==1&&index+1<plan.passes.size()){
                    const auto next_pass=plan.passes[index+1];const auto& next=p.code[next_pass.first];
                    bool residual=norm_residual_pair(p,i,next),rope=norm_rope_pair(p,i,next)&&next_pass.count==1;
                    if(residual&&next_pass.count>1){
                        auto scale=p.code[next_pass.first+1];
                        residual=next_pass.count==2&&scale.code==op::scale&&scale.dst==next.dst&&scale.a==next.dst;
                    }
                    if(residual||rope){
                        paired[index]=residual?8:9;paired[index+1]=3;
                        auto source=cuda_detail::rms_epilogue_ptx(rope);
                        kernels.push_back(load_matrix(rope?norm_rope_:norm_residual_,source.c_str(),rope?"rms_rope":"rms_residual"));continue;
                    }
                }
                if(fuse&&options.fuse_attention&&options.dynamic_attention&&major>=7&&(!options.graph||options.fuse_graph)&&pass.count==1){
                    std::vector<operand> prior;uint64_t work=0;unsigned heads=0;
                    for(;heads<(options.multi_attention?8u:1u)&&index+4*heads+3<plan.passes.size();++heads){
                        size_t at=index+4*heads;
                        if(plan.passes[at].count!=1||plan.passes[at+1].count!=1||plan.passes[at+2].count!=1||plan.passes[at+3].count!=1)break;
                        auto x=p.code[plan.passes[at].first],m=p.code[plan.passes[at+1].first],y=p.code[plan.passes[at+2].first],z=p.code[plan.passes[at+3].first];
                        if(!masked_attention(p,x,m,y,z))break;
                        auto shape=f32_geometry(p,i),g=f32_geometry(p,x);if(g.n!=shape.n||g.k!=shape.k)break;
                        auto extra=transformer_work(p,x)+reg(p,m.dst).elements()+transformer_work(p,y)+transformer_work(p,z);
                        if(extra>options.launch_mac_budget-work)break;
                        std::vector<operand> next;
                        for(auto ins:{x,m,y,z}){auto a=accesses(p,ins);next.insert(next.end(),a.begin(),a.end());}
                        bool hazard=false;for(auto a:prior)for(auto b:next)if(conflict(a,b))hazard=true;
                        if(hazard)break;
                        work+=extra;prior.insert(prior.end(),next.begin(),next.end());
                    }
                    if(heads){
                        paired[index]=10;head_counts[index]=uint8_t(heads);
                        for(unsigned k=1;k<4*heads;++k)paired[index+k]=3;
                        auto source=cuda_detail::masked_attention_ptx();kernels.push_back(load_matrix(masked_attention_,source.c_str(),"masked_attention"));continue;
                    }
                }
                if(fuse&&options.fuse_attention&&major>=7&&(!options.graph||options.fuse_graph)&&pass.count==1&&index+2<plan.passes.size()&&
                   plan.passes[index+1].count==1&&plan.passes[index+2].count==1){
                    const auto& y=p.code[plan.passes[index+1].first];const auto& z=p.code[plan.passes[index+2].first];
                    if(short_attention(p,i,y,z)&&transformer_work(p,i)+transformer_work(p,y)+transformer_work(p,z)<=options.launch_mac_budget){
                        unsigned heads=1;
                        if(options.multi_attention){
                            auto shape=f32_geometry(p,i);uint64_t work=transformer_work(p,i)+transformer_work(p,y)+transformer_work(p,z);
                            std::vector<operand> prior;
                            for(auto ins:{i,y,z}){auto a=accesses(p,ins);prior.insert(prior.end(),a.begin(),a.end());}
                            for(;heads<8&&index+3*heads+2<plan.passes.size();++heads){
                                size_t at=index+3*heads;
                                if(plan.passes[at].count!=1||plan.passes[at+1].count!=1||plan.passes[at+2].count!=1)break;
                                auto x1=p.code[plan.passes[at].first],y1=p.code[plan.passes[at+1].first],z1=p.code[plan.passes[at+2].first];
                                if(!short_attention(p,x1,y1,z1))break;
                                auto g=f32_geometry(p,x1);if(g.n!=shape.n||g.k!=shape.k)break;
                                auto extra=transformer_work(p,x1)+transformer_work(p,y1)+transformer_work(p,z1);
                                if(extra>options.launch_mac_budget-work)break;
                                std::vector<operand> next;
                                for(auto ins:{x1,y1,z1}){auto a=accesses(p,ins);next.insert(next.end(),a.begin(),a.end());}
                                bool hazard=false;for(auto a:prior)for(auto b:next)if(conflict(a,b))hazard=true;
                                if(hazard)break;
                                work+=extra;prior.insert(prior.end(),next.begin(),next.end());
                            }
                        }
                        paired[index]=6;head_counts[index]=uint8_t(heads);
                        for(unsigned k=1;k<3*heads;++k)paired[index+k]=3;
                        if(heads>1){auto source=cuda_detail::multi_attention_ptx();kernels.push_back(load_matrix(multi_attention_,source.c_str(),"multi_attention"));}
                        else kernels.push_back(load_matrix(attention_,cuda_detail::short_attention_ptx,"short_attention"));
                        continue;
                    }
                }
                if(i.code==op::matmul_f32||i.code==op::matmul_f32_t||i.code==op::matmul_f16_weight){
                    auto s=f32_geometry(p,i);
                    if(s.k>options.launch_mac_budget)throw std::length_error("F32 dot exceeds launch budget");
                    const bool tiled=options.audio_f32_tiles&&i.code!=op::matmul_f16_weight&&s.m>=8&&s.n>=16&&uint64_t(s.k)*256<=options.launch_mac_budget;
                    auto per=std::min<uint64_t>(options.launch_mac_budget/(uint64_t(s.k)*(tiled?256:1)),1u<<20);
                    auto blocks=tiled?((uint64_t(s.m)+15)/16)*((uint64_t(s.n)+15)/16):uint64_t(s.m)*s.n;
                    total_projection_chunks+=(blocks+per-1)/per;
                    if(total_projection_chunks>65536)throw std::length_error("projection submission chunk limit");
                    if(tiled){kernels.push_back(load_matrix(audio_f32_tile_,cuda_detail::audio_f32_tile_ptx,"audio_f32_tile"));continue;}
                }
                if(quantized_matmul(i.code)){
                    auto type=reg(p,i.b).type;
                    auto geometry=quant_geometry(p,i);
                    auto selected=options;
                    if(options.projection==projection_policy::automatic&&geometry.m==1&&(type==dtype::q4_k||type==dtype::q6_k)){
                        auto key=std::make_tuple(type,geometry.n,geometry.k,options.launch_mac_budget);
                        auto hit=gemv_tuning_.find(key);
                        if(hit!=gemv_tuning_.end()){selected.projection=hit->second;++out.tune_hits;}
                        else if(options.tune_gemv&&p.code.size()==1)
                            selected.projection=tune_gemv(geometry,type,ptr[i.a],ptr[i.b],options,out);
                    }
                    if(major<7&&(selected.projection==projection_policy::tiled8||selected.projection==projection_policy::tiled16))
                        throw std::invalid_argument("wide tiled projection requires SM70");
                    auto q=plan_projection(geometry,type,selected,major>=7&&ptr[i.dst]%32==0,major>=7);
                    total_projection_chunks+=q.chunks.size();
                    if(total_projection_chunks>65536)throw std::length_error("projection submission chunk limit");
                    bool vector=options.vector_gemv&&!options.tune_gemv&&major>=7&&type==dtype::q6_k&&q.route==projection_route::specialized_gemv&&ptr[i.a]%8==0&&ptr[i.b]%2==0;
                    if(vector)vector_rows[index]=options.multi_row_gemv?4:1;
                    auto fn=vector?load_matrix(gemv_q6_vector_,quantized::q6_vector_rows_ptx,"q6_vector_rows"):projection_kernel(type,q.route,q.token_tile,options.fast_gemv&&major>=7);
                    projections[index]=std::move(q);kernels.push_back(fn);continue;
                }
                if(options.parallel_rows&&(i.code==op::rmsnorm||i.code==op::softmax)){
                    kernels.push_back(parallel_row_kernel(i.code));continue;
                }
                if(i.code==op::matmul_f16_weight){kernels.push_back(load_matrix(f16_weight_,cuda_detail::f16_weight_ptx,"f16_weight"));continue;}
                if(i.code==op::transpose_f32){kernels.push_back(load_matrix(transpose_f32_,cuda_detail::audio_layout_ptx,"transpose_f32"));continue;}
                if(i.code==op::channel_store){kernels.push_back(load_matrix(channel_store_,cuda_detail::audio_layout_ptx,"channel_store"));continue;}
                if(i.code==op::window_pack){kernels.push_back(load_matrix(window_pack_,cuda_detail::window_pack_ptx,"window_pack"));continue;}
                if(i.code==op::token_gather){kernels.push_back(load_matrix(token_gather_,cuda_detail::token_gather_ptx,"token_gather"));continue;}
                if(i.code==op::predictor_sample){if(ptr[i.b]%8)throw std::invalid_argument("unaligned predictor sampling parameters");kernels.push_back(load_matrix(predictor_sample_,cuda_detail::predictor_sample_ptx,"predictor_sample"));continue;}
                if(i.code==op::argmax_token){auto source=cuda_detail::argmax_token_ptx();kernels.push_back(load_matrix(argmax_token_,source.c_str(),"argmax_token"));continue;}
                if(i.code==op::attention_window){kernels.push_back(load_matrix(window_attention_,cuda_detail::window_attention_ptx,"window_attention"));continue;}
                if(i.code==op::kv_store){kernels.push_back(load_matrix(kv_store_,cuda_detail::kv_store_ptx,"kv_store"));continue;}
                if(transformer(i.code)){
                    auto type=quantized_matmul(i.code)?reg(p,i.b).type:quantized_dequant(i.code)?reg(p,i.a).type:dtype::q4_k;
                    kernels.push_back(transformer_kernel(i.code,type));continue;
                }
                if(i.code==op::matmul){bool use_tensor=false;auto fn=matrix_kernel(p,i,ptr,use_tensor);tensor_paths.back()=use_tensor;kernels.push_back(fn);continue;}
                if(i.code==op::sum_parallel){kernels.push_back(tree_);continue;}
                if(i.code==op::sum){kernels.push_back(sum_);continue;}
                if(i.code==op::copy&&pass.count==1){kernels.push_back(nullptr);continue;}
                if(route!=cuda_route::interpreter&&pass.count<=max_jit_ops){
                    auto source=cuda_detail::compiled_ptx(encoded,pass.first,pass.count);
                    bool hot=route==cuda_route::compiled||cache_.count(source)>0||module_loader_.available(source);
                    if(!hot){
                        auto seen=seen_.find(source);
                        if(seen!=seen_.end()){hot=true;}
                        else if(seen_.size()<max_seen)seen_.emplace(source,1);
                    }
                    if(hot)fn=compiled_kernel(source,out);
                }
                if(!fn&&route==cuda_route::compiled)
                    throw std::invalid_argument("compiled CUDA pass exceeds JIT/cache limit");
                if(fn)++out.compiled;else{fn=pointwise_;++out.interpreted;need_metadata=true;}
                kernels.push_back(fn);
            }
            if(need_metadata){
                out.metadata_bytes=encoded.size()*sizeof(encoded[0]);
                native_cuda_upload_retired(code_,encoded.data(),host_size(out.metadata_bytes));
            }
            // Exact program, actual bindings, selected kernels, and options
            // identify cached graph parameters. Allocation ownership is
            // revalidated above on EVERY launch, including cache hits.
            std::string graph_key;
            CUgraphExec cached=nullptr;
            std::unique_ptr<cuda_graph_builder> builder;
            if(options.graph){
                auto key=[&](const auto& value){graph_key.append(reinterpret_cast<const char*>(&value),sizeof(value));};
                key(fuse);key(options.projection);key(options.launch_mac_budget);key(options.parallel_rows);key(options.fuse_graph);key(options.fuse_attention);key(options.fast_gemv);key(options.vector_gemv);key(options.multi_row_gemv);key(options.fuse_epilogues);key(options.shared_readonly);key(options.multi_attention);key(options.dynamic_attention);key(options.wide_auto);key(options.fuse_projection_activation);key(options.grouped_warp_reduction);key(options.grouped_compact_decode);key(options.grouped_pair_values);key(options.audio_f32_tiles);key(options.rax_projection);key(options.rax_group_limit);key(options.rax_shape_rules.size());
                for(auto r:options.rax_shape_rules){key(r.n);key(r.k);key(r.policy);}
                key(p.work_budget);key(p.register_budget);key(p.code.size());key(p.registers.size());
                for(size_t r=0;r<ptr.size();++r){
                    const auto& v=p.registers[r];key(ptr[r]);key(v.address.object);key(v.address.offset);key(v.address.bytes);
                    key(v.type);key(v.rank);for(auto n:v.shape)key(n);
                }
                for(auto& i:p.code){key(i.code);key(i.dst);key(i.a);key(i.b);key(i.imm);key(i.matrix);}
                for(auto fn:kernels)key(fn);
                for(auto pair:paired)key(pair);
#ifdef ROOTS_TENSOR_RAX_RUNTIME
                for(auto count:rax_members)key(count);
                for(const auto& memo:rax_memos)key(memo.id);
                if(use_rax)key(rax_scratch_);
#endif
                for(auto count:head_counts)key(count);
                for(auto rows:vector_rows)key(rows);
                for(auto pass:plan.passes){key(pass.first);key(pass.count);}
                out.graph_waves=dependencies.waves.size();
                for(auto& wave:dependencies.waves)out.graph_max_width=std::max(out.graph_max_width,wave.size());
                auto hit=graph_cache_.find(graph_key);
                if(hit!=graph_cache_.end()){cached=hit->second;++out.graph_hits;}
                else{builder=std::make_unique<cuda_graph_builder>(dependencies);++out.graph_misses;}
            }
            auto enqueue=[&](CUfunction fn,unsigned blocks,unsigned threads,void** args){
                if(cached)return;
                if(builder)builder->kernel(fn,blocks,threads,args);
                else native_cuda_check(cuLaunchKernel(fn,blocks,1,1,threads,1,1,0,stream_,args,nullptr),"tensor kernel");
            };
            auto copy=[&](CUdeviceptr dst,CUdeviceptr src,size_t size){
                if(cached)return;
                if(builder)builder->copy(dst,src,size);
                else native_cuda_check(cuMemcpyDtoDAsync(dst,src,size,stream_),"resident tensor copy");
            };
            try{
                if(!options.graph)native_cuda_check(cuEventRecord(start_,stream_),"tensor start");
                for(size_t j=0;j<plan.passes.size();++j){
                    if(paired[j]==3)continue;
                    auto pass=plan.passes[j];const auto& i=p.code[pass.first];
                    size_t members=(paired[j]==5||paired[j]==7)?4:paired[j]==6?3*head_counts[j]:paired[j]==10?4*head_counts[j]:paired[j]?2:1;
                    bool shared_scratch=i.code==op::sum_parallel;
#ifdef ROOTS_TENSOR_RAX_RUNTIME
                    if(rax_members[j]){members=rax_members[j];shared_scratch=true;}
#endif
                    if(options.graph&&members>1)++out.graph_fused_groups;
                    if(builder)builder->begin(j,shared_scratch,members);
#ifdef ROOTS_TENSOR_RAX_RUNTIME
                    if(rax_members[j]){
                        auto submit=[&]{
                            for(size_t h=0;h<rax_members[j];++h){
                                const auto& op=p.code[plan.passes[j+h].first];const auto& rp=rax_plans[j+h];
                                const auto& memo=rax_memos[j+h];
                                if(memo.id){
                                    const pa::Binding binding{rp,1,reinterpret_cast<const void*>(ptr[op.b]),
                                        reg(p,op.b).address.bytes,true};
                                    const pa::Call call{reinterpret_cast<const float*>(ptr[op.a]),reg(p,op.a).address.bytes,
                                        reinterpret_cast<float*>(ptr[op.dst]),reg(p,op.dst).address.bytes,
                                        reinterpret_cast<void*>(rax_scratch_),rax_scratch_bytes_,1};
                                    rax_check(pa::submit_cuda(binding,call,reinterpret_cast<cudaStream_t>(stream_),
                                        memo.view,true,[]{return cudaErrorInvalidValue;}));
                                }else{
                                    auto fn=h?rt::submit_prepared:rt::submit;
                                    rax_check(fn(rp,0,reinterpret_cast<const void*>(ptr[op.b]),reg(p,op.b).address.bytes,
                                        reinterpret_cast<const float*>(ptr[op.a]),reg(p,op.a).address.bytes,
                                        reinterpret_cast<float*>(ptr[op.dst]),reg(p,op.dst).address.bytes,
                                        reinterpret_cast<void*>(rax_scratch_),rax_scratch_bytes_,reinterpret_cast<cudaStream_t>(stream_)));
                                }
                            }
                        };
                        if(!cached){
                            if(builder){
                                CUgraph child=nullptr;
                                native_cuda_check(cuStreamBeginCapture(stream_,CU_STREAM_CAPTURE_MODE_THREAD_LOCAL),"capture RAX projection");
                                try{submit();}
                                catch(...){(void)cuStreamEndCapture(stream_,&child);if(child)(void)cuGraphDestroy(child);throw;}
                                native_cuda_check(cuStreamEndCapture(stream_,&child),"finish RAX projection capture");
                                try{builder->child(child);}catch(...){(void)cuGraphDestroy(child);throw;}
                                native_cuda_check(cuGraphDestroy(child),"retire captured RAX child");
                            }else submit();
                        }
                        const size_t count=rax_members[j];const bool packed=rax_plans[j].workspace_bytes!=0;
                        out.rax_projections+=count;out.rax_preparations+=packed?1:0;
                        if(rax_memos[j].id)++out.rax_memo_projections;
                        out.rax_prepared_reuses+=count-1;out.quantized_projections+=count;
                        if(count>1)++out.rax_groups;
                        out.rax_max_group=std::max(out.rax_max_group,count);
                        out.launches+=count+(packed?1:0);out.transformer_passes+=count;
                        for(size_t h=0;h<count;++h){
                            const auto& op=p.code[plan.passes[j+h].first];
                            out.logical_bytes+=reg(p,op.dst).address.bytes+reg(p,op.a).address.bytes+reg(p,op.b).address.bytes;
                        }
                        continue;
                    }
#endif
                    auto d=ptr[i.dst];CUdeviceptr a=i.a==none?0:ptr[i.a],b=i.b==none?0:ptr[i.b];
                    auto n=static_cast<uint32_t>(reg(p,i.dst).elements());
                    if(paired[j]==8||paired[j]==9){
                        auto next_pass=plan.passes[j+1];auto next=p.code[next_pass.first];
                        auto v=reg(p,i.dst);uint32_t rows=uint32_t(v.shape[0]),width=uint32_t(v.shape[1]);float eps=i.imm;
                        if(paired[j]==8){
                            auto residual=ptr[next.a==i.dst?next.b:next.a],output=ptr[next.dst];
                            float scale=next_pass.count==2?p.code[next_pass.first+1].imm:1.f;
                            void* args[]={&d,&a,&b,&rows,&width,&eps,&residual,&output,&scale};
                            enqueue(kernels[j],rows,256,args);++out.fused_norm_residual;
                        }else{
                            auto table=ptr[next.b];void* args[]={&d,&a,&b,&rows,&width,&eps,&table};
                            enqueue(kernels[j],rows,256,args);++out.fused_norm_rope;
                        }
                        ++out.launches;out.transformer_passes+=paired[j]==9?2:1;
                        for(auto ins:{i,next})for(auto operand:accesses(p,ins))out.logical_bytes+=operand.address.bytes;
                        continue;
                    }
                    if(paired[j]==10){
                        auto shape=f32_geometry(p,i);auto heads=head_counts[j];
                        std::array<CUdeviceptr,56> addresses{};std::array<void*,58> args{};
                        for(unsigned h=0;h<heads;++h){
                            auto x=p.code[plan.passes[j+4*h].first],m=p.code[plan.passes[j+4*h+1].first],y=p.code[plan.passes[j+4*h+2].first],z=p.code[plan.passes[j+4*h+3].first];
                            unsigned k=7*h;addresses[k]=ptr[x.a];addresses[k+1]=ptr[x.b];addresses[k+2]=ptr[z.b];
                            addresses[k+3]=ptr[x.dst];addresses[k+4]=ptr[y.dst];addresses[k+5]=ptr[z.dst];addresses[k+6]=ptr[m.b];
                            for(auto ins:{x,m,y,z})for(auto operand:accesses(p,ins))out.logical_bytes+=operand.address.bytes;
                        }
                        for(unsigned k=0;k<56;++k)args[k]=&addresses[k];args[56]=&shape.n;args[57]=&shape.k;
                        enqueue(kernels[j],heads,128,args.data());++out.launches;++out.dynamic_attention_groups;
                        out.dynamic_attention_heads+=heads;out.fused_attention_heads+=heads;out.transformer_passes+=3*heads;
                        if(heads>1)++out.multi_attention_groups;
                        continue;
                    }
                    if(paired[j]==6){
                        const auto& y=p.code[plan.passes[j+1].first];const auto& z=p.code[plan.passes[j+2].first];
                        auto value=ptr[z.b],prob=ptr[y.dst],output=ptr[z.dst];
                        auto shape=f32_geometry(p,i);
                        auto heads=head_counts[j];
                        if(heads==1){void* args[]={&a,&b,&value,&d,&prob,&output,&shape.n,&shape.k};enqueue(kernels[j],1,128,args);}
                        else{
                            std::array<CUdeviceptr,48> addresses{};std::array<void*,50> args{};
                            for(unsigned h=0;h<heads;++h){
                                auto xh=p.code[plan.passes[j+3*h].first],yh=p.code[plan.passes[j+3*h+1].first],zh=p.code[plan.passes[j+3*h+2].first];
                                unsigned k=6*h;addresses[k]=ptr[xh.a];addresses[k+1]=ptr[xh.b];addresses[k+2]=ptr[zh.b];
                                addresses[k+3]=ptr[xh.dst];addresses[k+4]=ptr[yh.dst];addresses[k+5]=ptr[zh.dst];
                            }
                            for(unsigned k=0;k<48;++k)args[k]=&addresses[k];args[48]=&shape.n;args[49]=&shape.k;
                            enqueue(kernels[j],heads,128,args.data());++out.multi_attention_groups;
                        }
                        ++out.launches;out.fused_attention_heads+=heads;out.transformer_passes+=3*heads;
                        for(unsigned h=0;h<heads;++h){
                            auto xh=p.code[plan.passes[j+3*h].first],yh=p.code[plan.passes[j+3*h+1].first],zh=p.code[plan.passes[j+3*h+2].first];
                            for(auto id:{xh.a,xh.b,xh.dst,yh.dst,zh.b,zh.dst})out.logical_bytes+=reg(p,id).address.bytes;
                        }
                        continue;
                    }
                    if(paired[j]==1||paired[j]==5||paired[j]==7){
                        const auto& next=p.code[plan.passes[j+1].first];
                        auto d2=ptr[next.dst],b2=ptr[next.b];
                        auto shape=quant_geometry(p,i);
                        if(shape.m==1){
                            const auto per=std::min<uint64_t>(options.launch_mac_budget/(2ull*shape.k),1u<<20);
                            const auto stride1=storage_bytes(reg(p,i.b).type,shape.k);
                            const auto stride2=storage_bytes(reg(p,next.b).type,shape.k);
                            for(uint64_t first=0;first<shape.n;first+=per){
                                uint32_t rows=uint32_t(std::min<uint64_t>(per,shape.n-first));
                                auto dst1=d+first*4,dst2=d2+first*4;
                                auto w1=b+first*stride1,w2=b2+first*stride2;
                                void* args[]={&dst1,&a,&w1,&dst2,&w2,&rows,&shape.k};
                                enqueue(kernels[j],rows,128,args);
                                ++out.launches;++out.grouped_projection_chunks;
                            }
                        }else{
                            void* args[]={&d,&a,&b,&d2,&b2,&shape.n,&shape.k};
                            enqueue(kernels[j],shape.m*shape.n,128,args);
                            ++out.launches;++out.grouped_projection_chunks;
                        }
                        out.quantized_projections+=2;++out.grouped_projections;out.transformer_passes+=2;
                        if(paired[j]==5){++out.fused_swiglu;++out.fused_projection_activation;}
                        if(paired[j]==7){++out.fused_geglu;++out.fused_projection_activation;}
                        if(options.grouped_warp_reduction||(options.fast_gemv&&major>=7))++out.grouped_warp_reductions;
                        if(options.grouped_compact_decode)++out.grouped_compact_decodes;
                        if(options.grouped_pair_values||(options.fast_gemv&&reg(p,i.b).type==dtype::q6_k&&reg(p,next.b).type==dtype::q6_k&&!options.grouped_compact_decode))++out.grouped_paired_decodes;
                        out.logical_bytes+=reg(p,i.dst).address.bytes+reg(p,next.dst).address.bytes+
                            reg(p,i.a).address.bytes+reg(p,i.b).address.bytes+reg(p,next.b).address.bytes;
                        continue;
                    }
                    if(paired[j]==4){
                        const auto& next=p.code[plan.passes[j+1].first];
                        auto residual=ptr[next.a],output=ptr[next.dst];
                        auto shape=quant_geometry(p,i);
                        void* args[]={&d,&a,&b,&shape.m,&shape.n,&shape.k,&residual,&output};
                        enqueue(kernels[j],shape.m*shape.n,128,args);
                        ++out.launches;++out.quantized_projections;++out.transformer_passes;++out.fused_residual;
                        out.logical_bytes+=reg(p,i.dst).address.bytes+reg(p,i.a).address.bytes+reg(p,i.b).address.bytes+
                            reg(p,next.a).address.bytes+reg(p,next.dst).address.bytes;
                        continue;
                    }
                    if(paired[j]==2){
                        b=ptr[p.code[plan.passes[j+1].first].b];
                        pass.count=2;if(i.code==op::gelu)++out.fused_geglu;else ++out.fused_swiglu;
                    }
                    if(transformer(i.code)){
                        auto fn=kernels[j];auto& v=reg(p,i.dst);
                        if(i.code==op::transpose_f32){
                            auto src=reg(p,i.a);
                            uint32_t rows=uint32_t(src.shape[0]),cols=uint32_t(src.shape[1]);
                            void* args[]={&d,&a,&rows,&cols};enqueue(fn,(rows*cols+255)/256,256,args);
                        }else if(i.code==op::channel_store){
                            auto src=reg(p,i.a);
                            uint32_t count=uint32_t(src.elements()),cols=uint32_t(src.shape[1]),stride=uint32_t(v.shape[1]),offset=uint32_t(i.imm);
                            void* args[]={&d,&a,&count,&cols,&stride,&offset};enqueue(fn,(count+255)/256,256,args);
                        }else if(i.code==op::window_pack){
                            uint32_t count=uint32_t(v.elements()),width=uint32_t(v.shape[1]),stride=uint32_t(i.imm);
                            void* args[]={&d,&a,&count,&width,&stride};enqueue(fn,(count+255)/256,256,args);
                        }else if(i.code==op::token_gather){
                            uint32_t rows=uint32_t(reg(p,i.a).shape[0]),width=uint32_t(v.shape[1]);
                            void* args[]={&d,&a,&b,&rows,&width};enqueue(fn,(width+255)/256,256,args);
                        }else if(i.code==op::predictor_sample){
                            void* args[]={&d,&a,&b};enqueue(fn,1,256,args);
                        }else if(i.code==op::argmax_token){
                            uint32_t count=uint32_t(reg(p,i.a).elements());
                            void* args[]={&d,&a,&count};enqueue(fn,1,256,args);
                        }else if(i.code==op::attention_window){
                            uint32_t rows=uint32_t(v.shape[0]),width=uint32_t(v.shape[1]),heads=uint32_t(i.imm);
                            uint32_t kvrows=uint32_t((reg(p,i.a).shape[0]-v.shape[0])/2);
                            void* args[]={&d,&a,&rows,&width,&heads,&kvrows,&b};
                            enqueue(fn,rows*heads,128,args);
                        }else if(i.code==op::kv_store){
                            uint32_t rows=uint32_t(v.shape[0]),width=uint32_t(v.shape[1]);void* args[]={&d,&a,&b,&rows,&width};
                            enqueue(fn,(width+255)/256,256,args);
                        }else if(quantized_matmul(i.code)){
                            auto shape=quant_geometry(p,i);
                            const auto& q=projections[j];
                            if(q.route==projection_route::specialized_gemv){++out.specialized_gemv;if(options.fast_gemv&&major>=7&&!vector_rows[j])out.fast_gemv_launches+=q.chunks.size();}
                            else if(q.route==projection_route::tiled){++out.tiled_gemm;
                                if(q.token_tile==4)++out.tile4;else if(q.token_tile==8)++out.tile8;else if(q.token_tile==16)++out.tile16;
                            }
                            else if(q.route==projection_route::tensor_fp16)++out.packed_tensor;
                            for(auto chunk:q.chunks){
                                if(q.route==projection_route::specialized_gemv){
                                    auto w=b+uint64_t(chunk.first)*storage_bytes(reg(p,i.b).type,shape.k);
                                    auto dest=d+uint64_t(chunk.first)*4;
                                    if(vector_rows[j]){
                                        uint32_t rows=chunk.blocks,warps=vector_rows[j];
                                        void* args[]={&w,&a,&dest,&shape.k,&rows};enqueue(fn,(rows+warps-1)/warps,32*warps,args);
                                        ++out.vector_gemv_launches;if(warps>1)++out.multi_row_gemv_launches;
                                    }else{void* args[]={&w,&a,&dest,&shape.k};enqueue(fn,chunk.blocks,q.threads,args);}
                                }else{
                                    void* args[]={&d,&a,&b,&shape.m,&shape.n,&shape.k,&chunk.first};
                                    enqueue(fn,chunk.blocks,q.threads,args);
                                }
                            }
                            out.launches+=q.chunks.size()-1;out.projection_chunks+=q.chunks.size();
                            ++out.quantized_projections;
                        }else if(i.code==op::matmul_f32||i.code==op::matmul_f32_t||i.code==op::matmul_f16_weight){
                            auto shape=f32_geometry(p,i);uint32_t transposed=i.code==op::matmul_f32_t;
                            const bool tiled=options.audio_f32_tiles&&i.code!=op::matmul_f16_weight&&shape.m>=8&&shape.n>=16&&uint64_t(shape.k)*256<=options.launch_mac_budget;
                            uint64_t count=tiled?((uint64_t(shape.m)+15)/16)*((uint64_t(shape.n)+15)/16):uint64_t(shape.m)*shape.n;
                            if(shape.k>options.launch_mac_budget)throw std::length_error("F32 dot exceeds launch budget");
                            uint64_t chunk_size=std::min<uint64_t>(options.launch_mac_budget/(uint64_t(shape.k)*(tiled?256:1)),1u<<20);
                            for(uint64_t at=0;at<count;at+=chunk_size){
                                uint32_t first=uint32_t(at),blocks=uint32_t(std::min(chunk_size,count-at));
                                void* args[]={&d,&a,&b,&shape.m,&shape.n,&shape.k,&transposed,&first};
                                enqueue(fn,blocks,tiled?256:128,args);++out.projection_chunks;++out.launches;
                                if(tiled)++out.audio_f32_tile_launches;
                            }
                            --out.launches;
                        }else if(quantized_dequant(i.code)){
                            void* args[]={&d,&a,&n};
                            enqueue(fn,(n+255)/256,256,args);
                        }else if(i.code==op::rope||i.code==op::rope_split){
                            auto pairs=n/2,width=uint32_t(v.shape[1]);void* args[]={&d,&a,&b,&pairs,&width};
                            enqueue(fn,(pairs+255)/256,256,args);
                        }else{
                            auto rows=uint32_t(v.shape[0]),width=uint32_t(v.shape[1]);auto epsilon=i.imm;
                            void* args[]={&d,&a,&b,&rows,&width,&epsilon};
                            if(options.parallel_rows){enqueue(fn,rows,256,args);++out.parallel_row_ops;}
                            else enqueue(fn,(rows+127)/128,128,args);
                        }
                        ++out.launches;++out.transformer_passes;
                        out.logical_bytes+=v.address.bytes+reg(p,i.a).address.bytes+(i.b==none?0:reg(p,i.b).address.bytes);
                        continue;
                    }
                    if(i.code==op::matmul){
                        auto shape=matrix_geometry(p,i);
                        void* args[]={&a,&b,&d,&shape.m,&shape.n,&shape.k};
                        bool use_tensor=tensor_paths[j];
                        uint64_t items=use_tensor?uint64_t(shape.m/16)*(shape.n/16):uint64_t(shape.m)*shape.n;
                        unsigned units=use_tensor?4:128;
                        auto blocks=static_cast<unsigned>((items+units-1)/units);
                        enqueue(kernels[j],blocks,128,args);
                        ++out.launches;if(use_tensor)++out.matrix_tensor;else ++out.matrix_scalar;
                        out.logical_bytes+=shape.a_bytes()+shape.b_bytes()+shape.c_bytes();continue;
                    }
                    if(i.code==op::sum_parallel){
                        n=static_cast<uint32_t>(reg(p,i.a).elements());auto blocks=reduction_blocks(n);
                        auto scratch=scratch_;
                        void* first[]={&scratch,&a,&n};
                        enqueue(tree_,blocks,256,first);
                        void* second[]={&d,&scratch,&blocks};
                        enqueue(tree_,1,256,second);
                        out.launches+=2;++out.parallel_reductions;out.logical_bytes+=uint64_t(n)*4+uint64_t(blocks)*8+4;continue;
                    }
                    if(i.code==op::sum){
                        n=static_cast<uint32_t>(reg(p,i.a).elements());
                        void* args[]={&d,&a,&n};
                        enqueue(sum_,1,1,args);
                        ++out.launches;out.logical_bytes+=uint64_t(n)*4+4;continue;
                    }
                    if(i.code==op::copy&&pass.count==1){
                        if(d!=a){
                            copy(d,a,host_size(reg(p,i.dst).address.bytes));
                            out.logical_bytes+=reg(p,i.dst).address.bytes*2;
                        }
                        continue;
                    }
                    auto code=code_+pass.first*sizeof(encoded[0]);
                    auto count=static_cast<uint32_t>(pass.count);
                    void* args[]={&d,&a,&b,&n,&code,&count};
                    unsigned blocks=static_cast<unsigned>((uint64_t(n)+255)/256);
                    if(blocks>4096)blocks=4096;
                    enqueue(kernels[j],blocks,256,args);
                    ++out.launches;out.logical_bytes+=uint64_t(n)*4*(1+(a!=0)+(b!=0));
                }
                if(options.graph){
                    if(builder){
                        cached=builder->instantiate();
                        try{
                            if(graph_cache_.size()>=options.graph_cache_limit){
                                for(auto& e:graph_cache_)(void)cuGraphExecDestroy(e.second);
                                graph_cache_.clear();
                            }
                            graph_cache_.emplace(graph_key,cached);
                        }catch(...){(void)cuGraphExecDestroy(cached);throw;}
                    }
                    native_cuda_check(cuEventRecord(start_,stream_),"tensor graph start");
                    native_cuda_check(cuGraphLaunch(cached,stream_),"tensor graph launch");
                    ++out.graph_launches;
                }
                native_cuda_check(cuEventRecord(stop_,stream_),"tensor stop");
                native_cuda_check(cuEventSynchronize(stop_),"tensor completion");
                float elapsed=0;native_cuda_check(cuEventElapsedTime(&elapsed,start_,stop_),"tensor elapsed");
                out.kernel_ms=elapsed;
                // Optional external timed event from the same CUDA context.
                // Caller owns it and records/retires it before this call.
                if(timeline_origin){
                    float first=0,last=0;
                    native_cuda_check(cuEventElapsedTime(&first,timeline_origin,start_),"tensor timeline start");
                    native_cuda_check(cuEventElapsedTime(&last,timeline_origin,stop_),"tensor timeline stop");
                    out.timeline_start_ms=first;out.timeline_end_ms=last;
                }
                out.aot_loads=module_loader_.aot_loads-aot_before;
                out.ptx_loads=module_loader_.ptx_loads-ptx_before;
                out.aot_misses=module_loader_.aot_misses-miss_before;
                if(prepared&&options.graph&&!need_metadata&&!options.tune_gemv){
                    prepared->ranges_=native;prepared->pointers_=ptr;prepared->key_=graph_key;prepared->stats_=out;
                    prepared->fabric_=&f;prepared->owner_=this;
                }
            }catch(...){
                failed_=true;
                if(cuStreamSynchronize(stream_)!=CUDA_SUCCESS)std::abort();
                throw;
            }
        });
        out.wall_ms=ms(begin);return out;
    }
    cuda_stats execute(fabric& f,const program& p,const std::vector<cuda_binding>& bindings,
                       cuda_route route,bool fuse,bool fuse_projection_activation){
        execution_options options;options.fuse_projection_activation=fuse_projection_activation;
        return execute(f,p,bindings,route,fuse,options);
    }
};
}
