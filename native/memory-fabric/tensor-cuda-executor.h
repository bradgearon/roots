#pragma once
#include "native-cuda-provider.h"
#include "tensor-cuda-ptx.h"
#include "tensor-transformer-ptx.h"
#include <map>
#include "../linux-fabric-pager/runtime-matrix-ptx.h"
namespace roots::memory::compute::tensor {
// Only a trusted owner can bind symbolic IDs to Fabric allocations.
struct cuda_binding {uint64_t object;address base;bytes extent;bool writable=true;};
enum class cuda_route { interpreter, compiled, automatic };
struct cuda_stats {
    size_t instructions=0,passes=0,launches=0,interpreted=0,compiled=0,jit_misses=0,jit_hits=0;
    size_t matrix_tensor=0,matrix_scalar=0,parallel_reductions=0,quantized_projections=0,transformer_passes=0;
    size_t grouped_projections=0,fused_swiglu=0,fused_residual=0,fused_projection_activation=0;
    uint64_t work=0,metadata_bytes=0,payload_h2d=0,payload_d2h=0,logical_bytes=0;
    double wall_ms=0,kernel_ms=0,jit_ms=0;
};
class cuda_executor {
    using clock=std::chrono::steady_clock;
    static double ms(clock::time_point t){return std::chrono::duration<double,std::milli>(clock::now()-t).count();}
    struct kernel {CUmodule module=nullptr;CUfunction function=nullptr;};
    std::shared_ptr<native_cuda_context> ctx_;
    CUstream stream_=nullptr;CUevent start_=nullptr,stop_=nullptr;
    CUmodule interpreter_=nullptr;CUfunction pointwise_=nullptr,sum_=nullptr,tree_=nullptr;
    kernel matrix_tensor_,matrix_scalar_;
    struct transformer_module {CUmodule module=nullptr;std::map<op,CUfunction> functions;};
    std::map<dtype,transformer_module> transformer_modules_;
    std::map<std::pair<dtype,dtype>,kernel> grouped_modules_,gated_modules_;
    std::map<dtype,kernel> residual_modules_;
    CUdeviceptr code_=0,scratch_=0;
    std::map<std::string,kernel> cache_;
    std::map<std::string,unsigned> seen_;
    std::mutex mutex_;bool failed_=false;
    static constexpr size_t max_cache=32,max_jit_ops=64,max_seen=64;
    static constexpr uint64_t max_ordered_sum=65536;
    void cleanup() noexcept {
        if(stream_&&cuStreamSynchronize(stream_)!=CUDA_SUCCESS)std::abort();
        for(auto& e:cache_)if(e.second.module)(void)cuModuleUnload(e.second.module);
        if(matrix_tensor_.module)(void)cuModuleUnload(matrix_tensor_.module);
        if(matrix_scalar_.module)(void)cuModuleUnload(matrix_scalar_.module);
        if(scratch_)(void)cuMemFree(scratch_);
        for(auto& item:residual_modules_)if(item.second.module)(void)cuModuleUnload(item.second.module);
        for(auto& item:gated_modules_)if(item.second.module)(void)cuModuleUnload(item.second.module);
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
        native_cuda_check(cuModuleLoadData(&m,ptx.c_str()),"load tensor interpreter PTX");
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
            native_cuda_check(cuModuleLoadData(&next.module,source.c_str()),"load transformer PTX");
            try{
                for(auto item:{std::pair<op,const char*>{op::dequant_q4_k,"dequant_q4"},
                    {op::dequant_quantized,"dequant_q4"},{op::matmul_q4_k,"project_q4"},
                    {op::matmul_quantized,"project_q4"},
                    {op::matmul_f32,"project_f32"},{op::matmul_f32_t,"project_f32"},
                    {op::rope,"rope_pairs"},{op::rmsnorm,"rmsnorm_rows"},{op::softmax,"softmax_rows"}}){
                    CUfunction fn=nullptr;native_cuda_check(cuModuleGetFunction(&fn,next.module,item.second),"resolve transformer kernel");
                    next.functions.emplace(item.first,fn);
                }
                found=transformer_modules_.emplace(type,std::move(next)).first;
            }catch(...){(void)cuModuleUnload(next.module);throw;}
        }
        return found->second.functions.at(code);
    }
    CUfunction grouped_kernel(dtype a,dtype b,bool gated=false){
        auto& modules=gated?gated_modules_:grouped_modules_;
        auto key=std::make_pair(a,b);
        auto found=modules.find(key);
        if(found!=modules.end())return found->second.function;
        kernel next;
        auto source=cuda_detail::grouped_projection_ptx(a,b,gated);
        native_cuda_check(cuModuleLoadData(&next.module,source.c_str()),"load grouped projection PTX");
        try{
            native_cuda_check(cuModuleGetFunction(&next.function,next.module,"grouped_project"),"resolve grouped projection");
            modules.emplace(key,next);
        }catch(...){(void)cuModuleUnload(next.module);throw;}
        return next.function;
    }
    CUfunction residual_kernel(dtype type){
        auto found=residual_modules_.find(type);
        if(found!=residual_modules_.end())return found->second.function;
        kernel next;
        auto source=cuda_detail::projection_residual_ptx(type);
        native_cuda_check(cuModuleLoadData(&next.module,source.c_str()),"load projection residual PTX");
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
    static bool swiglu_pair(const program& p,const instruction& a,const instruction& b){
        return a.code==op::silu&&b.code==op::mul&&a.dst==b.dst&&b.a==a.dst&&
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
        native_cuda_check(cuModuleLoadData(&next.module,source),"load matrix PTX");
        try{native_cuda_check(cuModuleGetFunction(&next.function,next.module,name),"resolve matrix kernel");}
        catch(...){(void)cuModuleUnload(next.module);throw;}
        k=next;return k.function;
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
        native_cuda_check(cuModuleLoadData(&k.module,ptx.c_str()),"load specialized tensor PTX");
        try{
            native_cuda_check(cuModuleGetFunction(&k.function,k.module,"pointwise"),"resolve specialized tensor kernel");
            cache_.emplace(ptx,k);
        }catch(...){(void)cuModuleUnload(k.module);throw;}
        ++stats.jit_misses;stats.jit_ms+=ms(begin);return k.function;
    }
public:
    explicit cuda_executor(std::shared_ptr<native_cuda_context> ctx):ctx_(std::move(ctx)){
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
    cuda_executor(const cuda_executor&)=delete;cuda_executor& operator=(const cuda_executor&)=delete;
    cuda_stats execute(fabric& f,const program& p,const std::vector<cuda_binding>& bindings,
                       cuda_route route=cuda_route::automatic,bool fuse=true,bool fuse_projection_activation=true){
        const auto begin=clock::now();
        const auto plan=compile(p,fuse);
        if(route!=cuda_route::interpreter&&route!=cuda_route::compiled&&route!=cuda_route::automatic)
            throw std::invalid_argument("tensor CUDA route");
        if(bindings.empty()||bindings.size()>max_registers)throw std::invalid_argument("tensor CUDA binding count");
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
        for(size_t i=0;i<bindings.size();++i){
            const auto& b=bindings[i];
            if(!b.object||!b.extent||b.base.offset%2||b.extent%2||b.base.space!=address_space::device_memory||
               b.extent>UINT64_MAX-b.base.offset)throw std::invalid_argument("invalid CUDA binding");
            for(size_t j=0;j<i;++j){
                const auto& a=bindings[j];
                // Require one logical ID per physical registration, even for disjoint ranges.
                if(a.object==b.object||a.base.registration_id==b.base.registration_id)
                    throw std::invalid_argument("duplicate CUDA object registration");
            }
        }
        std::vector<fabric::native_binding> native;native.reserve(p.registers.size());
        for(size_t i=0;i<p.registers.size();++i){
            const auto& v=p.registers[i];const cuda_binding* b=nullptr;
            for(const auto& candidate:bindings)if(candidate.object==v.address.object){b=&candidate;break;}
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
            init();
            std::vector<CUfunction> kernels; kernels.reserve(plan.passes.size());
            std::vector<bool> tensor_paths; tensor_paths.reserve(plan.passes.size());
            std::vector<unsigned char> paired(plan.passes.size(),0); // 1 grouped GEMV, 2 SwiGLU, 3 consumed, 4 projection residual, 5 gated group
            bool need_metadata=false;
            // All JIT and selection completes before any destination write.
            for(size_t j=0;j<plan.passes.size();++j){
                auto pass=plan.passes[j];
                const auto& i=p.code[pass.first];CUfunction fn=nullptr;
                tensor_paths.push_back(false);
                if(paired[j]==3){kernels.push_back(nullptr);continue;}
                if(fuse&&pass.count==1&&j+1<plan.passes.size()&&plan.passes[j+1].count==1){
                    const auto& next=p.code[plan.passes[j+1].first];
                    if(groupable(p,i,next)){
                        bool gated=false;
                        if(fuse_projection_activation&&j+3<plan.passes.size()&&
                           plan.passes[j+2].count==1&&plan.passes[j+3].count==1){
                            gated=gated_group(p,i,next,p.code[plan.passes[j+2].first],p.code[plan.passes[j+3].first]);
                        }
                        fn=grouped_kernel(reg(p,i.b).type,reg(p,next.b).type,gated);
                        paired[j]=gated?5:1;paired[j+1]=3;
                        if(gated){paired[j+2]=3;paired[j+3]=3;}
                        kernels.push_back(fn);continue;
                    }
                    if(residual_pair(p,i,next)){
                        fn=residual_kernel(reg(p,i.b).type);
                        paired[j]=4;paired[j+1]=3;kernels.push_back(fn);continue;
                    }
                    if(swiglu_pair(p,i,next)){
                        if(route!=cuda_route::interpreter){
                            auto source=cuda_detail::compiled_ptx(encoded,pass.first,2);
                            fn=compiled_kernel(source,out);
                        }
                        if(!fn){fn=pointwise_;need_metadata=true;++out.interpreted;}
                        else ++out.compiled;
                        paired[j]=2;paired[j+1]=3;kernels.push_back(fn);continue;
                    }
                }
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
                    bool hot=route==cuda_route::compiled||cache_.count(source)>0;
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
            try{
                native_cuda_check(cuEventRecord(start_,stream_),"tensor start");
                for(size_t j=0;j<plan.passes.size();++j){
                    if(paired[j]==3)continue;
                    auto pass=plan.passes[j];const auto& i=p.code[pass.first];
                    auto d=ptr[i.dst];CUdeviceptr a=i.a==none?0:ptr[i.a],b=i.b==none?0:ptr[i.b];
                    auto n=static_cast<uint32_t>(reg(p,i.dst).elements());
                    if(paired[j]==1||paired[j]==5){
                        const auto& next=p.code[plan.passes[j+1].first];
                        auto d2=ptr[next.dst],b2=ptr[next.b];
                        auto shape=quant_geometry(p,i);
                        void* args[]={&d,&a,&b,&d2,&b2,&shape.n,&shape.k};
                        native_cuda_check(cuLaunchKernel(kernels[j],shape.m*shape.n,1,1,128,1,1,0,stream_,args,nullptr),"grouped resident projection");
                        ++out.launches;out.quantized_projections+=2;++out.grouped_projections;out.transformer_passes+=2;
                        if(paired[j]==5){++out.fused_swiglu;++out.fused_projection_activation;}
                        out.logical_bytes+=reg(p,i.dst).address.bytes+reg(p,next.dst).address.bytes+
                            reg(p,i.a).address.bytes+reg(p,i.b).address.bytes+reg(p,next.b).address.bytes;
                        continue;
                    }
                    if(paired[j]==4){
                        const auto& next=p.code[plan.passes[j+1].first];
                        auto residual=ptr[next.a],output=ptr[next.dst];
                        auto shape=quant_geometry(p,i);
                        void* args[]={&d,&a,&b,&shape.m,&shape.n,&shape.k,&residual,&output};
                        native_cuda_check(cuLaunchKernel(kernels[j],shape.m*shape.n,1,1,128,1,1,0,stream_,args,nullptr),"resident projection residual");
                        ++out.launches;++out.quantized_projections;++out.transformer_passes;++out.fused_residual;
                        out.logical_bytes+=reg(p,i.dst).address.bytes+reg(p,i.a).address.bytes+reg(p,i.b).address.bytes+
                            reg(p,next.a).address.bytes+reg(p,next.dst).address.bytes;
                        continue;
                    }
                    if(paired[j]==2){
                        b=ptr[p.code[plan.passes[j+1].first].b];
                        pass.count=2;++out.fused_swiglu;
                    }
                    if(transformer(i.code)){
                        auto fn=kernels[j];auto& v=reg(p,i.dst);
                        if(quantized_matmul(i.code)){
                            auto shape=quant_geometry(p,i);
                            void* args[]={&d,&a,&b,&shape.m,&shape.n,&shape.k};
                            native_cuda_check(cuLaunchKernel(fn,shape.m*shape.n,1,1,128,1,1,0,stream_,args,nullptr),"packed resident projection");
                            ++out.quantized_projections;
                        }else if(i.code==op::matmul_f32||i.code==op::matmul_f32_t){
                            auto shape=f32_geometry(p,i);uint32_t transposed=i.code==op::matmul_f32_t;
                            void* args[]={&d,&a,&b,&shape.m,&shape.n,&shape.k,&transposed};
                            native_cuda_check(cuLaunchKernel(fn,shape.m*shape.n,1,1,128,1,1,0,stream_,args,nullptr),"F32 resident projection");
                        }else if(quantized_dequant(i.code)){
                            void* args[]={&d,&a,&n};
                            native_cuda_check(cuLaunchKernel(fn,(n+255)/256,1,1,256,1,1,0,stream_,args,nullptr),"packed dequantization");
                        }else if(i.code==op::rope){
                            auto pairs=n/2;void* args[]={&d,&a,&b,&pairs};
                            native_cuda_check(cuLaunchKernel(fn,(pairs+255)/256,1,1,256,1,1,0,stream_,args,nullptr),"RoPE pairs");
                        }else{
                            auto rows=uint32_t(v.shape[0]),width=uint32_t(v.shape[1]);auto epsilon=i.imm;
                            void* args[]={&d,&a,&b,&rows,&width,&epsilon};
                            native_cuda_check(cuLaunchKernel(fn,(rows+127)/128,1,1,128,1,1,0,stream_,args,nullptr),"transformer row operation");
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
                        native_cuda_check(cuLaunchKernel(kernels[j],blocks,1,1,128,1,1,0,stream_,args,nullptr),"resident matrix");
                        ++out.launches;if(use_tensor)++out.matrix_tensor;else ++out.matrix_scalar;
                        out.logical_bytes+=shape.a_bytes()+shape.b_bytes()+shape.c_bytes();continue;
                    }
                    if(i.code==op::sum_parallel){
                        n=static_cast<uint32_t>(reg(p,i.a).elements());auto blocks=reduction_blocks(n);
                        auto scratch=scratch_;
                        void* first[]={&scratch,&a,&n};
                        native_cuda_check(cuLaunchKernel(tree_,blocks,1,1,256,1,1,0,stream_,first,nullptr),"parallel sum partials");
                        void* second[]={&d,&scratch,&blocks};
                        native_cuda_check(cuLaunchKernel(tree_,1,1,1,256,1,1,0,stream_,second,nullptr),"parallel sum finish");
                        out.launches+=2;++out.parallel_reductions;out.logical_bytes+=uint64_t(n)*4+uint64_t(blocks)*8+4;continue;
                    }
                    if(i.code==op::sum){
                        n=static_cast<uint32_t>(reg(p,i.a).elements());
                        void* args[]={&d,&a,&n};
                        native_cuda_check(cuLaunchKernel(sum_,1,1,1,1,1,1,0,stream_,args,nullptr),"ordered tensor sum");
                        ++out.launches;out.logical_bytes+=uint64_t(n)*4+4;continue;
                    }
                    if(i.code==op::copy&&pass.count==1){
                        if(d!=a){
                            native_cuda_check(cuMemcpyDtoDAsync(d,a,host_size(reg(p,i.dst).address.bytes),stream_),"resident tensor copy");
                            out.logical_bytes+=reg(p,i.dst).address.bytes*2;
                        }
                        continue;
                    }
                    auto code=code_+pass.first*sizeof(encoded[0]);
                    auto count=static_cast<uint32_t>(pass.count);
                    void* args[]={&d,&a,&b,&n,&code,&count};
                    unsigned blocks=static_cast<unsigned>((uint64_t(n)+255)/256);
                    if(blocks>4096)blocks=4096;
                    native_cuda_check(cuLaunchKernel(kernels[j],blocks,1,1,256,1,1,0,stream_,args,nullptr),"resident tensor pointwise");
                    ++out.launches;out.logical_bytes+=uint64_t(n)*4*(1+(a!=0)+(b!=0));
                }
                native_cuda_check(cuEventRecord(stop_,stream_),"tensor stop");
                native_cuda_check(cuEventSynchronize(stop_),"tensor completion");
                float elapsed=0;native_cuda_check(cuEventElapsedTime(&elapsed,start_,stop_),"tensor elapsed");
                out.kernel_ms=elapsed;
            }catch(...){
                failed_=true;
                if(cuStreamSynchronize(stream_)!=CUDA_SUCCESS)std::abort();
                throw;
            }
        });
        out.wall_ms=ms(begin);return out;
    }
};
}
