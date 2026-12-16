#pragma once
#include "native-cuda-provider.h"
#include "tensor-subgraph.h"
#include <algorithm>
namespace roots::memory::compute::tensor {
// CUDA graph nodes retain parameter values, not owner allocations. The
// executor checks and holds all allocations through every graph launch.
class cuda_graph_builder {
    CUgraph graph_=nullptr;
    const subgraph& plan_;
    std::vector<CUgraphNode> done_,edges_;
    size_t active_=size_t(-1),active_count_=0,nodes_=0;
    CUgraphNode scratch_tail_=nullptr;
    bool uses_scratch_=false;
    void append(CUgraphNode node){
        if(++nodes_>65536)throw std::length_error("CUDA graph node limit");
        edges_.assign(1,node);done_[active_]=node;
    }
    void finish(){
        if(active_==size_t(-1))return;
        if(!done_[active_]){
            CUgraphNode n=nullptr;
            native_cuda_check(cuGraphAddEmptyNode(&n,graph_,edges_.data(),edges_.size()),"tensor graph empty pass");
            append(n);
        }
        for(size_t j=1;j<active_count_;++j)done_[active_+j]=done_[active_];
        if(uses_scratch_)scratch_tail_=done_[active_];
    }
public:
    explicit cuda_graph_builder(const subgraph& plan):plan_(plan),done_(plan.nodes.size(),nullptr){
        native_cuda_check(cuGraphCreate(&graph_,0),"create tensor graph");
    }
    ~cuda_graph_builder(){if(graph_)(void)cuGraphDestroy(graph_);}
    cuda_graph_builder(const cuda_graph_builder&)=delete;
    void begin(size_t pass,bool scratch,size_t count=1){
        finish();
        if(!count||pass>=done_.size()||count>done_.size()-pass)throw std::logic_error("invalid fused graph pass range");
        active_=pass;active_count_=count;uses_scratch_=scratch;edges_.clear();
        // All passes in a fused group are contiguous. Union incoming
        // dependencies, omit internal edges, deduplicate predecessors.
        // finish() maps every original member to the final fused node.
        for(size_t j=pass;j<pass+count;++j)for(auto pred:plan_.nodes.at(j).predecessors){
            if(pred>=pass&&pred<pass+count)continue;
            if(pred>=pass||!done_.at(pred))throw std::logic_error("unfinished graph dependency");
            auto node=done_[pred];
            if(std::find(edges_.begin(),edges_.end(),node)==edges_.end())edges_.push_back(node);
        }
        // Independent reductions share the same persistent device scratch.
        if(scratch&&scratch_tail_&&std::find(edges_.begin(),edges_.end(),scratch_tail_)==edges_.end())
            edges_.push_back(scratch_tail_);
    }
    void kernel(CUfunction fn,unsigned blocks,unsigned threads,void** args){
        CUDA_KERNEL_NODE_PARAMS p{};p.func=fn;p.gridDimX=blocks;p.gridDimY=1;p.gridDimZ=1;
        p.blockDimX=threads;p.blockDimY=1;p.blockDimZ=1;p.kernelParams=args;
        CUgraphNode n=nullptr;
        native_cuda_check(cuGraphAddKernelNode(&n,graph_,edges_.data(),edges_.size(),&p),"add tensor graph kernel");
        append(n);
    }
    // Captured RAX submissions are child graphs with the same dependency
    // and scratch ordering as native tensor passes. CUDA clones the child.
    void child(CUgraph graph){
        CUgraphNode n=nullptr;
        native_cuda_check(cuGraphAddChildGraphNode(&n,graph_,edges_.data(),edges_.size(),graph),"add resident RAX subgraph");
        append(n);
    }
    void copy(CUdeviceptr dst,CUdeviceptr src,size_t bytes){
        CUDA_MEMCPY3D p{};p.srcMemoryType=CU_MEMORYTYPE_DEVICE;p.srcDevice=src;p.srcPitch=bytes;p.srcHeight=1;
        p.dstMemoryType=CU_MEMORYTYPE_DEVICE;p.dstDevice=dst;p.dstPitch=bytes;p.dstHeight=1;
        p.WidthInBytes=bytes;p.Height=1;p.Depth=1;
        CUcontext context=nullptr;native_cuda_check(cuCtxGetCurrent(&context),"tensor graph context");
        CUgraphNode n=nullptr;
        native_cuda_check(cuGraphAddMemcpyNode(&n,graph_,edges_.data(),edges_.size(),&p,context),"add tensor graph copy");
        append(n);
    }
    CUgraphExec instantiate(){
        finish();CUgraphExec exec=nullptr;
#if CUDA_VERSION >= 12000
        CUDA_GRAPH_INSTANTIATE_PARAMS params{};
        native_cuda_check(cuGraphInstantiateWithParams(&exec,graph_,&params),"instantiate tensor graph");
#else
        native_cuda_check(cuGraphInstantiate(&exec,graph_,nullptr,nullptr,0),"instantiate tensor graph");
#endif
        return exec;
    }
};
}
