#pragma once
// Standalone sparse routed expert chain. Original selected expert IDs are
// caller inputs; no teacher, tokenizer, cached activation or answer.
#include "cognition-mixed.h"
#include <array>
#include <limits>
namespace roots::rax2::cognition::routed_chain {
namespace mx=roots::rax2::cognition::mixed;
namespace rt=roots::rax2::runtime;
namespace br=roots::rax2::cognition::bridges;
using mx::Device;
using mx::charge;
using mx::scalar;
inline void require(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
struct Projection {
    rt::RoutedPlan plan{};
    std::vector<rt::ExpertRegion> regions;
    std::vector<std::unique_ptr<Device>> weights;
    std::unique_ptr<Device> table,workspace,status;
    Projection(std::istream& in,std::uint64_t& remaining){
        std::array<std::uint32_t,8> h{};br::read(in,h.data(),h.size());
        const auto [type,rows,cols,experts,slots,vectors,route,count]=h;
        require(slots&&slots<=32&&count&&count<=experts&&
            rt::prepare_routed(plan,type,rows,cols,experts,slots,vectors,rt::Route(route)),
            "invalid routed chain projection");
        const auto bytes=std::uint64_t(count)*plan.matrix.expert_bytes;
        charge(remaining,bytes);charge(remaining,plan.workspace_bytes);
        charge(remaining,plan.status_bytes);charge(remaining,std::uint64_t(experts)*sizeof(rt::ExpertRegion));
        regions.resize(experts);
        std::vector<std::uint8_t> raw(std::min<std::size_t>(plan.matrix.expert_bytes,4*1024*1024));
        for(unsigned i=0;i<count;++i){
            auto id=scalar<std::uint32_t>(in);
            require(id<experts&&!regions[id].address,"duplicate or invalid chain expert");
            auto d=std::make_unique<Device>(plan.matrix.expert_bytes);
            for(std::size_t off=0;off<plan.matrix.expert_bytes;){
                const auto n=std::min(raw.size(),plan.matrix.expert_bytes-off);
                br::read(in,raw.data(),n);
                mx::cuda_mixed(cudaMemcpy(static_cast<std::uint8_t*>(d->p)+off,raw.data(),n,cudaMemcpyHostToDevice));
                off+=n;
            }
            regions[id]={std::uint64_t(reinterpret_cast<std::uintptr_t>(d->p)),plan.matrix.expert_bytes};
            weights.push_back(std::move(d));
        }
        table=std::make_unique<Device>(regions.size()*sizeof(rt::ExpertRegion));
        mx::cuda_mixed(cudaMemcpy(table->p,regions.data(),regions.size()*sizeof(rt::ExpertRegion),cudaMemcpyHostToDevice));
        workspace=std::make_unique<Device>(plan.workspace_bytes);
        status=std::make_unique<Device>(plan.status_bytes);
    }
    bool contains(int id)const{return id>=0&&unsigned(id)<regions.size()&&regions[id].address;}
    bool submit(const void* x,const void* ids,void* y,cudaStream_t stream){
        (void)rt::native_cache_take_executable();
        mx::cuda_mixed(rt::submit_routed_indirect(plan,static_cast<const rt::ExpertRegion*>(table->p),
            regions.size()*sizeof(rt::ExpertRegion),static_cast<const float*>(x),plan.input_bytes,
            static_cast<const std::int32_t*>(ids),plan.id_bytes,static_cast<float*>(y),plan.output_bytes,
            static_cast<std::uint32_t*>(status->p),plan.status_bytes,workspace->p,plan.workspace_bytes,stream));
        const auto* key=rt::native_cache_take_executable();
        if(key)std::cout<<"rax_cognition_chain_native="<<key<<std::endl;
        return key!=nullptr;
    }
    void check_status()const{
        std::vector<std::uint32_t> values(plan.slots);
        mx::cuda_mixed(cudaMemcpy(values.data(),status->p,plan.status_bytes,cudaMemcpyDeviceToHost));
        for(auto v:values)require(v==0,"routed chain expert status");
    }
};
inline void write_values(std::ostream& out,const void* source,std::size_t bytes){
    std::vector<float> host(bytes/4);
    mx::cuda_mixed(cudaMemcpy(host.data(),source,bytes,cudaMemcpyDeviceToHost));
    for(float v:host)require(std::isfinite(v),"nonfinite routed chain output");
    br::write(out,host.data(),host.size());
}
inline int run(const std::filesystem::path& package,const std::filesystem::path& input,
               const std::filesystem::path& destination,bool final_only=false){
    static_assert(std::endian::native==std::endian::little);
    require(std::filesystem::file_size(package)<=mx::cap,"routed chain package budget");
    std::ifstream spec(package,std::ios::binary);char magic[8];br::read(spec,magic,8);
    require(std::string_view(magic,8)=="RAXCHN01","routed chain package magic");
    // Explicit candidate GLU kind and observed byte offsets, not inferred at
    // runtime. Qualification compares the whole GLU output against the teacher.
    const auto activation=scalar<std::uint32_t>(spec);
    const auto gate_offset=scalar<std::uint64_t>(spec),up_offset=scalar<std::uint64_t>(spec);
    require(activation<=1,"unsupported routed chain activation");
    llama_backend_init();struct Lifetime{~Lifetime(){llama_backend_free();}} lifetime;
    mx::cuda_mixed(cudaSetDevice(0));
    auto dev=ggml_backend_dev_by_name("CUDA0");require(dev!=nullptr,"CUDA0 unavailable");
    std::unique_ptr<ggml_backend,decltype(&ggml_backend_free)> backend(
        ggml_backend_dev_init(dev,nullptr),ggml_backend_free);
    require(bool(backend),"routed chain CUDA backend");
    auto stream=reinterpret_cast<cudaStream_t>(roots_cuda_backend_compute_stream(backend.get()));
    require(stream!=nullptr,"routed chain CUDA stream");
    std::uint64_t remaining=mx::cap;
    Projection up(spec,remaining),down(spec,remaining);
    require(spec.peek()==std::char_traits<char>::eof()&&!spec.bad(),"trailing routed chain data");
    const auto& a=up.plan;const auto& b=down.plan;
    require(a.input_vectors==1&&b.input_vectors==a.slots&&a.slots==b.slots&&
        a.matrix.experts==b.matrix.experts&&a.matrix.rows==2ull*b.matrix.cols&&
        gate_offset%4==0&&up_offset%4==0&&
        ((gate_offset==0&&up_offset==4ull*b.matrix.cols)||(up_offset==0&&gate_offset==4ull*b.matrix.cols)),
        "routed split-view geometry");
    require(a.output_bytes<=br::tensor_cap&&b.input_bytes<=br::tensor_cap&&
        b.output_bytes<=br::tensor_cap&&a.input_bytes<=br::tensor_cap,"routed chain activation extent");
    charge(remaining,a.input_bytes);charge(remaining,a.id_bytes);
    charge(remaining,a.output_bytes);charge(remaining,b.input_bytes);charge(remaining,b.output_bytes);
    Device x(a.input_bytes),ids(a.id_bytes),result(b.output_bytes);
    // Allocate a real GGML parent tensor and two strided views matching
    // the recorded layout. RAX writes directly into the parent; GeGLU
    // reads those views, and the down projection consumes its GPU output.
    std::unique_ptr<ggml_context,decltype(&ggml_free)> ctx(
        ggml_init({1024*1024,nullptr,true}),ggml_free);
    require(bool(ctx),"routed chain metadata");
    auto* parent=ggml_new_tensor_2d(ctx.get(),GGML_TYPE_F32,a.matrix.rows,a.slots);
    require(parent!=nullptr,"routed chain parent");
    const auto row_stride=std::size_t(a.matrix.rows)*sizeof(float);
    auto* gate=ggml_view_2d(ctx.get(),parent,b.matrix.cols,a.slots,row_stride,std::size_t(gate_offset));
    auto* uv=ggml_view_2d(ctx.get(),parent,b.matrix.cols,a.slots,row_stride,std::size_t(up_offset));
    auto* glu=ggml_new_tensor_2d(ctx.get(),GGML_TYPE_F32,b.matrix.cols,a.slots);
    require(gate&&uv&&glu,"routed chain GLU tensors");
    glu->op=GGML_OP_GLU;
    glu->op_params[0]=activation==0?GGML_GLU_OP_GEGLU:GGML_GLU_OP_SWIGLU;
    glu->op_params[1]=0;glu->src[0]=gate;glu->src[1]=uv;
    require(ggml_backend_dev_supports_op(dev,glu),"unsupported strided GLU on CUDA");
    auto* graph=ggml_new_graph_custom(ctx.get(),32,false);
    ggml_build_forward_expand(graph,glu);
    std::unique_ptr<ggml_backend_buffer,decltype(&ggml_backend_buffer_free)> buffer(
        ggml_backend_alloc_ctx_tensors(ctx.get(),backend.get()),ggml_backend_buffer_free);
    require(bool(buffer)&&parent->data&&glu->data&&ggml_nbytes(parent)==a.output_bytes&&
        ggml_nbytes(glu)==b.input_bytes,"routed GLU buffer allocation");
    const auto record=a.id_bytes+a.input_bytes;
    const auto output_bytes=final_only?b.output_bytes:a.output_bytes+b.input_bytes+b.output_bytes;
    const auto input_bytes=std::filesystem::file_size(input);
    require(input_bytes&&input_bytes%record==0&&input_bytes/record<=4096&&
        input_bytes/record*output_bytes<=mx::cap,"routed chain invocation extent");
    require(!std::filesystem::exists(destination),"routed chain output exists");
    std::ifstream in(input,std::ios::binary);std::ofstream out(destination,std::ios::binary);
    require(bool(in)&&bool(out),"routed chain invocation files");
    std::vector<float> input_values(a.input_bytes/4);
    std::vector<std::int32_t> selected(a.slots);
    std::uint64_t native=0,cases=input_bytes/record;
    for(std::uint64_t k=0;k<cases;++k){
        br::read(in,selected.data(),selected.size());br::read(in,input_values.data(),input_values.size());
        for(auto id:selected)require(up.contains(id)&&down.contains(id),"expert absent from both qualified bindings");
        for(float v:input_values)require(std::isfinite(v),"nonfinite routed chain input");
        mx::cuda_mixed(cudaMemcpyAsync(ids.p,selected.data(),a.id_bytes,cudaMemcpyHostToDevice,stream));
        mx::cuda_mixed(cudaMemcpyAsync(x.p,input_values.data(),a.input_bytes,cudaMemcpyHostToDevice,stream));
        native+=up.submit(x.p,ids.p,parent->data,stream);
        mx::cuda_mixed(cudaStreamSynchronize(stream));up.check_status();
        require(ggml_backend_graph_compute(backend.get(),graph)==GGML_STATUS_SUCCESS,"routed chain GLU compute");
        ggml_backend_synchronize(backend.get());
        native+=down.submit(glu->data,ids.p,result.p,stream);
        mx::cuda_mixed(cudaStreamSynchronize(stream));down.check_status();
        if(!final_only){
            write_values(out,parent->data,a.output_bytes);write_values(out,glu->data,b.input_bytes);
        }
        write_values(out,result.p,b.output_bytes);
    }
    out.flush();require(bool(out),"routed chain output flush");
    std::cout<<"rax_cognition_chain_invoke=yes cases="<<cases<<" native_calls="<<native
        <<" nodes=5 projections=2 views=2 bridges=1 input_bytes="<<record
        <<" output_bytes="<<cases*output_bytes<<" resident_bytes="<<mx::cap-remaining
        <<" output_mode="<<(final_only?"final":"audit")<<" model_loaded=no admitted_cognitive_programs=0"<<std::endl;
    return 0;
}
}
