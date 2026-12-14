#pragma once
#include "packed-executor.h"
#include "sha256.h"
#include "../roots-llama/roots-rct-omit.h"
#include "../roots-llama/roots-live-graph-hook.h"
#include <gguf.h>
#include <ggml-backend.h>
#include <map>
#include <memory>
#include <exception>
namespace roots::mobile {
class PackedGraph {
    PackageIndex package_;
    struct Weight {PackageIndex::Entry spec;rct::MatrixProgram matrix;};
    std::map<std::string,Weight,std::less<>> weights_;
    roots_rct_omit_state omit_{};
    RowWorkers workers_;
    PackedWorkspace scratch_;
    std::exception_ptr failure_;
    uint64_t expected_omitted_=0,resident_=0,dispatches_=0;
    bool verified_base_=false;
    roots_live_graph_hook hook_{this,check,window,prepare,dispatch,false};
    const Weight* find(const ggml_tensor* t)const{
        if(!t)return nullptr;auto it=weights_.find(ggml_get_name(t));
        return it==weights_.end()?nullptr:&it->second;
    }
    bool selected(const ggml_tensor* t)const{return t&&roots_rct_omitted(t);}
    bool consumer(const ggml_tensor* t)const{
        if(!t||t->op!=GGML_OP_MUL_MAT)return false;
        auto* w=t->src[0];auto* x=t->src[1];
        if(!selected(w)||w->view_src||!x||selected(x))return false;
        auto* e=find(w);if(!e)return false;
        for(unsigned i=2;i<GGML_MAX_SRC;++i)if(t->src[i])return false;
        const auto& s=e->spec;
        return int(w->type)==int(s.type)&&w->ne[0]==s.cols&&w->ne[1]==s.rows&&
            w->ne[2]==1&&w->ne[3]==1&&ggml_nbytes(w)==s.bytes&&
            x->type==GGML_TYPE_F32&&t->type==GGML_TYPE_F32&&x->ne[0]==s.cols&&
            t->ne[0]==s.rows&&x->ne[1]==t->ne[1]&&x->ne[1]>=1&&x->ne[1]<=256&&
            x->ne[2]==1&&x->ne[3]==1&&t->ne[2]==1&&t->ne[3]==1&&
            ggml_is_contiguous(w)&&ggml_is_contiguous(x)&&ggml_is_contiguous(t);
    }
    bool has_selected(const ggml_tensor* t)const{
        if(!t)return false;if(selected(t))return true;
        for(auto* s:t->src)if(selected(s))return true;return false;
    }
    static bool cpu(ggml_backend_t b){
        auto d=ggml_backend_get_device(b);return d&&ggml_backend_dev_type(d)==GGML_BACKEND_DEVICE_TYPE_CPU;
    }
    static bool check(void* user,ggml_backend_t b,ggml_tensor* const* nodes,int n,ggml_tensor* const* in,int ni)noexcept{
        auto& s=*static_cast<PackedGraph*>(user);
        try{
            for(int i=0;i<ni;++i)if(s.selected(in[i]))throw std::runtime_error("RCT selected tensor would be copied to another backend");
            for(int i=0;i<n;++i)if(s.has_selected(nodes[i])){
                require(cpu(b)&&s.consumer(nodes[i]),"unsupported RCT graph consumer or placement");
            }
            return true;
        }catch(...){s.failure_=std::current_exception();return false;}
    }
    static int window(void* user,ggml_backend_t,ggml_tensor* const* nodes,int n)noexcept{
        auto& s=*static_cast<PackedGraph*>(user);
        if(s.has_selected(nodes[0]))return 1;
        int i=1;while(i<n&&!s.has_selected(nodes[i]))++i;return i;
    }
    static bool prepare(void*,ggml_backend_t,ggml_tensor* const*,int)noexcept{return true;}
    static int dispatch(void* user,ggml_backend_t b,ggml_tensor* const* nodes,int n)noexcept{
        auto& s=*static_cast<PackedGraph*>(user);
        if(!s.has_selected(nodes[0]))return 0;
        try{
            auto* t=nodes[0];require(n==1&&cpu(b)&&s.consumer(t),"RCT dispatch geometry");
            auto* x=t->src[1];auto* w=t->src[0];auto* e=s.find(w);
            require(x->buffer&&t->buffer&&x->data&&t->data&&ggml_backend_buffer_is_host(x->buffer)&&ggml_backend_buffer_is_host(t->buffer),"RCT requires CPU tensor memory");
            // Borrow scheduler-owned host spans. The hook runs after the
            // preceding stock window is retired; no activation copies.
            auto* src=static_cast<const float*>(x->data);auto* dst=static_cast<float*>(t->data);
            const auto cols=e->spec.cols,rows=e->spec.rows;
            auto xp=reinterpret_cast<uintptr_t>(src),yp=reinterpret_cast<uintptr_t>(dst);
            auto xb=ggml_nbytes(x),yb=ggml_nbytes(t);
            require(xp<=UINTPTR_MAX-xb&&yp<=UINTPTR_MAX-yb&&!(xp<yp+yb&&yp<xp+xb),"RCT activation/output overlap");
            for(unsigned k=0;k<unsigned(x->ne[1]);++k)
                packed_project(e->matrix,{src+size_t(k)*cols,cols},{dst+size_t(k)*rows,rows},s.scratch_,s.workers_);
            ++s.dispatches_;return 1;
        }catch(...){s.failure_=std::current_exception();return -1;}
    }
    void validate_metadata(){
        auto path=(package_.dir/"base.gguf").string();
        std::unique_ptr<gguf_context,decltype(&gguf_free)> g(gguf_init_from_file(path.c_str(),{true,nullptr}),gguf_free);
        require(bool(g),"RCT GGUF metadata");
        const auto data=gguf_get_data_offset(g.get());require(data<=package_.base_bytes,"RCT GGUF data offset");
        for(const auto& e:package_.entries){
            const auto i=gguf_find_tensor(g.get(),e.name.c_str());require(i>=0,"RCT selected tensor absent");
            auto* ne=gguf_get_tensor_ne(g.get(),i);auto off=gguf_get_tensor_offset(g.get(),i);
            require(ne&&ne[0]==e.cols&&ne[1]==e.rows&&ne[2]==1&&ne[3]==1&&
                unsigned(gguf_get_tensor_type(g.get(),i))==e.type&&gguf_get_tensor_size(g.get(),i)==e.bytes&&
                off<=package_.base_bytes-data&&data+off==e.offset,"RCT selection/GGUF mismatch");
        }
        // Compact manifests remove whole pages exclusive to selected
        // projections. Verify the coverage without hashing each base block.
        auto mask=package_.dir/"compact.zero-blocks";
        if(fs::exists(mask)){
            require(package_.version=="RPK2"&&package_.mode=="fused-direct","RCT compact package mode");
            std::ifstream f(mask);std::string magic;uint64_t block=0,n=0;
            require(bool(f>>magic>>block>>n)&&magic=="RCZ1"&&block==package_.block_bytes&&n&&n<=package_.block_count,"RCT compact mask");
            std::set<uint64_t> seen;
            for(uint64_t j=0;j<n;++j){
                uint64_t i=0;require(bool(f>>i)&&i<package_.block_count&&seen.insert(i).second,"RCT compact mask index");
                const uint64_t a=i*block,b=a+block;
                require(a>=std::max<uint64_t>(data,64ull*1024*1024)&&b<=package_.base_bytes,"RCT compact mask extent");
                const PackageIndex::Entry* owner=nullptr;
                for(const auto& e:package_.entries)if(a>=e.offset&&b<=e.offset+e.bytes){owner=&e;break;}
                require(owner,"RCT compact block outside compressed tensor");
                for(int64_t t=0;t<gguf_get_n_tensors(g.get());++t){
                    if(owner->name==gguf_get_tensor_name(g.get(),t))continue;
                    const auto off=gguf_get_tensor_offset(g.get(),t),size=gguf_get_tensor_size(g.get(),t);
                    require(off<=package_.base_bytes-data&&size<=package_.base_bytes-data-off,"RCT GGUF extent");
                    require(data+off>=b||data+off+size<=a,"RCT compact block overlaps another tensor");
                }
            }
            require(!(f>>magic),"RCT compact trailing data");
        }
    }
public:
    PackedGraph(const fs::path& dir,unsigned threads,uint64_t budget,bool verify_base):
        package_(dir),workers_(std::min(threads,16u)),verified_base_(verify_base){
        require(sha256_file(dir/"selection.txt",package_.selection_bytes)==package_.selection_hash,"RCT selection SHA256");
        if(verify_base)require(sha256_file(dir/"base.gguf",package_.base_bytes)==package_.base_hash,"RCT base SHA256");
        validate_metadata();
        for(const auto& e:package_.entries){
            require(e.archive_bytes<=budget-resident_,"RCT resident budget");
            require(sha256_file(package_.archive(e.id),e.archive_bytes)==e.hash,"RCT archive SHA256");
            auto m=package_.open(e.id);
            uint64_t bytes=0;for(const auto& tile:m.tiles)bytes+=tile.object.bytes();
            require(bytes<=budget-resident_,"RCT resident weight budget");
            resident_+=bytes;expected_omitted_+=e.bytes;
            require(omit_.weights.emplace(e.name,roots_rct_weight_spec{e.rows,e.cols,e.bytes,int(e.type),e.ops,1}).second,"RCT duplicate selection");
            weights_.emplace(e.name,Weight{e,std::move(m)});
        }
        require(!weights_.empty(),"RCT no selected weights");
    }
    struct LoadScope {roots_rct_omit_state* prev;~LoadScope(){roots_rct_omit_set(prev);}};
    struct GraphScope {roots_live_graph_hook* prev;~GraphScope(){roots_live_graph_set(prev);}};
    LoadScope loading(){return {roots_rct_omit_set(&omit_)};}
    GraphScope executing(){failure_=nullptr;return {roots_live_graph_set(&hook_)};}
    void verify_load()const{
        require(omit_.skipped==weights_.size()&&omit_.skipped_bytes==expected_omitted_,"RCT not all selected tensors mapped without copying");
    }
    void rethrow_failure(){if(failure_)std::rethrow_exception(failure_);}
    uint64_t dispatches()const{return dispatches_;}
    uint64_t calls()const{return scratch_.calls;}
    uint64_t resident_bytes()const{return resident_;}
    uint64_t omitted_bytes()const{return omit_.skipped_bytes;}
    uint64_t scratch_bytes()const{return scratch_.scratch_bytes();}
    bool base_verified()const{return verified_base_;}
};
}
