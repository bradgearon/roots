#pragma once
// Model-free mixed DAG: original packed RAX projections and pinned GGML
// bridge operations. External inputs and constant operands are explicit.
// No recorded outputs are embedded in the executable package.
#include "cognition-bridge.h"
#include "ggml-alloc.h"
#include "llama.h"
#include "rax-runtime.h"
#include <memory>
#include <algorithm>
#include <bit>
#include <cstring>
#include <iostream>

namespace roots::rax2::cognition::mixed {
namespace br=roots::rax2::cognition::bridges;
namespace rt=roots::rax2::runtime;
using Shape=std::array<std::int64_t,4>;
constexpr std::uint64_t cap=512ull*1024*1024;
inline void require_mixed(bool ok,const char* msg){if(!ok)throw std::runtime_error(msg);}
inline void cuda_mixed(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
template<class T> inline T scalar(std::istream& in){T v{};br::read(in,&v,1);return v;}
inline Shape shape(std::istream& in){Shape s{};br::read(in,s.data(),4);(void)br::elements(s);return s;}
inline std::size_t extent(const Shape& s){return 4*br::elements(s);}
inline void charge(std::uint64_t& remaining,std::uint64_t n){
    require_mixed(n<=remaining,"mixed resident memory budget");remaining-=n;
}
struct Device{
    void* p=nullptr;
    explicit Device(std::size_t n){if(n)cuda_mixed(cudaMalloc(&p,n));}
    ~Device(){if(p)cudaFree(p);}
    Device(const Device&)=delete;
    Device& operator=(const Device&)=delete;
};
struct Value{
    Shape shape{};
    void* p=nullptr;
};
struct Port{
    Value value;
    bool constant=false;
    std::unique_ptr<Device> storage;
    std::vector<float> host;
    Port(std::istream& in,std::uint64_t& remaining){
        const auto k=scalar<std::uint32_t>(in);
        require_mixed(k<=1,"mixed port kind");constant=k==1;
        value.shape=shape(in);const auto n=extent(value.shape);
        charge(remaining,n);storage=std::make_unique<Device>(n);value.p=storage->p;
        host.resize(n/4);
        if(constant){
            br::read(in,host.data(),host.size());check_finite();
            cuda_mixed(cudaMemcpy(value.p,host.data(),n,cudaMemcpyHostToDevice));
        }
    }
    void check_finite(){for(float v:host)require_mixed(std::isfinite(v),"nonfinite mixed input");}
    void feed(std::istream& in,cudaStream_t stream){
        if(constant)return;
        br::read(in,host.data(),host.size());check_finite();
        cuda_mixed(cudaMemcpyAsync(value.p,host.data(),extent(value.shape),cudaMemcpyHostToDevice,stream));
    }
};
struct Node{
    Value output;
    std::vector<Value> inputs;
    bool projection=false;
    rt::Plan plan{};
    std::unique_ptr<Device> weights,work,dest;
    std::unique_ptr<ggml_context,decltype(&ggml_free)> ctx{nullptr,ggml_free};
    std::unique_ptr<ggml_backend_buffer,decltype(&ggml_backend_buffer_free)> buffer{nullptr,ggml_backend_buffer_free};
    std::vector<ggml_tensor*> x;
    ggml_tensor* y=nullptr;
    ggml_cgraph* graph=nullptr;
    Node(std::istream& in,const std::vector<Value>& prior,ggml_backend_t backend,
         ggml_backend_dev_t dev,std::uint64_t& remaining){
        const auto kind=scalar<std::uint32_t>(in),n=scalar<std::uint32_t>(in);
        require_mixed(kind<=1&&n>=1&&n<=2,"mixed node header");
        for(unsigned j=0;j<n;++j){
            const auto id=scalar<std::uint32_t>(in);
            require_mixed(id<prior.size(),"mixed forward or missing dependency");inputs.push_back(prior[id]);
        }
        output.shape=shape(in);const auto out_bytes=extent(output.shape);
        projection=kind==0;
        if(projection){
            const auto type=scalar<std::uint32_t>(in),route=scalar<std::uint32_t>(in);
            const auto weight_bytes=scalar<std::uint64_t>(in);
            require_mixed(inputs.size()==1&&inputs[0].shape[1]==1&&inputs[0].shape[2]==1&&inputs[0].shape[3]==1&&
                output.shape[1]==1&&output.shape[2]==1&&output.shape[3]==1&&
                route>=3&&route<=6&&rt::prepare(plan,type,unsigned(output.shape[0]),
                    unsigned(inputs[0].shape[0]),1,rt::Route(route))&&weight_bytes==plan.weight_bytes,
                "mixed dense projection plan");
            charge(remaining,weight_bytes);charge(remaining,plan.workspace_bytes);charge(remaining,out_bytes);
            weights=std::make_unique<Device>(plan.weight_bytes);work=std::make_unique<Device>(plan.workspace_bytes);
            dest=std::make_unique<Device>(out_bytes);output.p=dest->p;
            // Stream weight blocks from the package, not the teacher.
            std::vector<std::uint8_t> staging(std::min<std::size_t>(plan.weight_bytes,4*1024*1024));
            for(std::size_t offset=0;offset<plan.weight_bytes;){
                const auto count=std::min(staging.size(),plan.weight_bytes-offset);
                br::read(in,staging.data(),count);
                cuda_mixed(cudaMemcpy(static_cast<std::uint8_t*>(weights->p)+offset,
                    staging.data(),count,cudaMemcpyHostToDevice));offset+=count;
            }
        }else{
            br::Record spec;
            spec.op=scalar<std::uint32_t>(in);br::read(in,spec.params.data(),spec.params.size());
            spec.output.slot=unsigned(n+1);spec.output.shape=output.shape;
            spec.output.values.resize(br::elements(output.shape));
            charge(remaining,out_bytes);
            for(unsigned j=0;j<n;++j){
                br::Tensor t;t.slot=j+1;t.shape=inputs[j].shape;t.values.resize(br::elements(t.shape));
                charge(remaining,extent(t.shape));spec.inputs.push_back(std::move(t));
            }
            br::validate(spec);
            ctx.reset(ggml_init({1024*1024,nullptr,true}));require_mixed(bool(ctx),"mixed bridge metadata");
            auto make=[&](const Shape& s){
                auto* t=ggml_new_tensor(ctx.get(),GGML_TYPE_F32,4,s.data());
                require_mixed(t&&ggml_nbytes(t)==extent(s),"mixed bridge tensor");return t;
            };
            for(const auto& v:inputs)x.push_back(make(v.shape));
            y=make(output.shape);y->op=ggml_op(spec.op);
            std::memcpy(y->op_params,spec.params.data(),sizeof(y->op_params));
            for(unsigned j=0;j<n;++j)y->src[j]=x[j];
            require_mixed(ggml_backend_dev_supports_op(dev,y),"unsupported mixed CUDA bridge");
            graph=ggml_new_graph_custom(ctx.get(),32,false);ggml_build_forward_expand(graph,y);
            buffer.reset(ggml_backend_alloc_ctx_tensors(ctx.get(),backend));
            require_mixed(bool(buffer),"mixed bridge allocation");output.p=y->data;
        }
    }
    bool execute(ggml_backend_t backend,cudaStream_t stream){
        if(projection){
            (void)rt::native_cache_take_executable();
            cuda_mixed(rt::submit(plan,0,weights->p,plan.weight_bytes,
                static_cast<const float*>(inputs[0].p),extent(inputs[0].shape),
                static_cast<float*>(output.p),extent(output.shape),work->p,plan.workspace_bytes,stream));
            const auto* key=rt::native_cache_take_executable();
            if(key)std::cout<<"rax_cognition_mixed_native="<<key<<std::endl;
            return key!=nullptr;
        }
        // The stock bridge's inputs live on the GPU. Use explicit device
        // copies into its own GGML graph buffers, no host intermediate data.
        // Synchronize across the backend graph boundary before reusing them.
        for(unsigned j=0;j<inputs.size();++j)
            cuda_mixed(cudaMemcpyAsync(x[j]->data,inputs[j].p,extent(inputs[j].shape),cudaMemcpyDeviceToDevice,stream));
        cuda_mixed(cudaStreamSynchronize(stream));
        require_mixed(ggml_backend_graph_compute(backend,graph)==GGML_STATUS_SUCCESS,"mixed bridge compute");
        ggml_backend_synchronize(backend);return false;
    }
    void write_output(std::ostream& out){
        std::vector<float> host(br::elements(output.shape));
        cuda_mixed(cudaMemcpy(host.data(),output.p,extent(output.shape),cudaMemcpyDeviceToHost));
        for(auto v:host)require_mixed(std::isfinite(v),"nonfinite mixed output");
        br::write(out,host.data(),host.size());
    }
};
inline int run(const std::filesystem::path& package,const std::filesystem::path& input,
               const std::filesystem::path& destination,bool final_only=false){
    static_assert(std::endian::native==std::endian::little);
    static_assert(GGML_MAX_OP_PARAMS==64);
    require_mixed(std::filesystem::file_size(package)<=cap,"mixed package budget");
    std::ifstream spec(package,std::ios::binary);char magic[8];br::read(spec,magic,8);
    require_mixed(std::string_view(magic,8)=="RAXMIX01","mixed package magic");
    const auto ports=scalar<std::uint32_t>(spec),nodes=scalar<std::uint32_t>(spec);
    require_mixed(ports>=1&&ports<=16&&nodes>=2&&nodes<=32,"mixed graph size");
    llama_backend_init();struct Lifetime{~Lifetime(){llama_backend_free();}} lifetime;
    cuda_mixed(cudaSetDevice(0));
    auto dev=ggml_backend_dev_by_name("CUDA0");require_mixed(dev!=nullptr,"mixed CUDA0 unavailable");
    std::unique_ptr<ggml_backend,decltype(&ggml_backend_free)> backend(
        ggml_backend_dev_init(dev,nullptr),ggml_backend_free);
    require_mixed(bool(backend),"mixed backend");
    const auto stream=reinterpret_cast<cudaStream_t>(roots_cuda_backend_compute_stream(backend.get()));
    require_mixed(stream!=nullptr,"mixed CUDA stream");
    std::uint64_t remaining=cap,in_bytes=0,out_bytes=0,constant_bytes=0;
    std::vector<std::unique_ptr<Port>> roots;
    std::vector<std::unique_ptr<Node>> graph;
    std::vector<Value> prior;
    unsigned projections=0;
    for(unsigned i=0;i<ports;++i){
        auto p=std::make_unique<Port>(spec,remaining);
        if(p->constant)constant_bytes+=extent(p->value.shape);else in_bytes+=extent(p->value.shape);
        prior.push_back(p->value);roots.push_back(std::move(p));
    }
    for(unsigned i=0;i<nodes;++i){
        auto n=std::make_unique<Node>(spec,prior,backend.get(),dev,remaining);
        out_bytes+=extent(n->output.shape);projections+=n->projection;
        prior.push_back(n->output);graph.push_back(std::move(n));
    }
    require_mixed(spec.peek()==std::char_traits<char>::eof()&&!spec.bad(),"mixed trailing package data");
    if(final_only)out_bytes=extent(graph.back()->output.shape);
    const auto bytes=std::filesystem::file_size(input);
    require_mixed(in_bytes&&bytes&&bytes%in_bytes==0,"mixed input records");
    const auto cases=bytes/in_bytes;
    require_mixed(cases<=4096&&out_bytes*cases<=cap,"mixed output budget");
    require_mixed(!std::filesystem::exists(destination),"mixed output destination exists");
    std::ifstream in(input,std::ios::binary);std::ofstream out(destination,std::ios::binary);
    require_mixed(bool(in)&&bool(out),"mixed invocation files");
    std::uint64_t native=0;
    for(std::uint64_t k=0;k<cases;++k){
        for(auto& p:roots)p->feed(in,stream);
        for(auto& n:graph)native+=n->execute(backend.get(),stream);
        cuda_mixed(cudaStreamSynchronize(stream));
        if(final_only)graph.back()->write_output(out);
        else for(auto& n:graph)n->write_output(out);
    }
    out.flush();require_mixed(bool(out),"mixed output flush");
    std::cout<<"rax_cognition_mixed_invoke=yes cases="<<cases<<" nodes="<<nodes
        <<" projections="<<projections<<" bridges="<<nodes-projections<<" native_calls="<<native
        <<" input_bytes="<<in_bytes<<" output_bytes="<<out_bytes*cases
        <<" constant_bytes="<<constant_bytes<<" resident_bytes="<<cap-remaining
        <<" output_mode="<<(final_only?"final":"audit")
        <<" model_loaded=no admitted_cognitive_programs=0"<<std::endl;
    return 0;
}
}
