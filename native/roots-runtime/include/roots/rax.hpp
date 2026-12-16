#pragma once
// Shared native RAX CPU adapter to the existing Roots TensorProvider.
// No second graph, allocator, model reader or instruction set.
#include "roots/runtime.hpp"
#include "../../../rax-reference/rax-packed-cpu.h"
namespace roots::runtime {
class MixedRaxCpuProvider final:public mixed::TensorProvider {
    roots::memory::RowWorkers workers_;
    mixed::MappedRamProvider ram_;
    mixed::TensorProvider* reference_=&ram_;
    std::function<void*(const roots::memory::fabric::native_span&)> mapper_;
    uint64_t calls_=0;
    static std::optional<roots::rax2::runtime::Plan> plan(const mixed::Tensor& t){
        if(t.program.code.size()!=1)return {};
        auto i=t.program.code.front();if(!isa::quantized_matmul(i.code))return {};
        auto shape=isa::quant_geometry(t.program,i);if(shape.m>2048)return {};
        auto dtype=isa::reg(t.program,i.b).type;
        namespace rx=roots::rax2::runtime;
        for(unsigned type:{2u,3u,6u,7u,8u,12u,13u,14u}){
            rx::Plan p;
            if(isa::ggml_dtype(type)==dtype&&rx::prepare_plan(p,type,shape.n,shape.k,1,rx::Route::fp32))return p;
        }
        return {};
    }
public:
    explicit MixedRaxCpuProvider(unsigned workers=4):workers_(workers){}
    MixedRaxCpuProvider(unsigned workers,mixed::TensorProvider& reference,
        std::function<void*(const roots::memory::fabric::native_span&)> mapper):
        workers_(workers),reference_(&reference),mapper_(std::move(mapper)){}
    bool uses_rax(const mixed::Tensor& t)const{(void)isa::validate(t.program);return plan(t).has_value();}
    uint64_t rax_calls()const noexcept{return calls_;}
    bool supports(const mixed::Tensor& t,const std::vector<mixed::Binding>& b)const override{
        return reference_->supports(t,b);
    }
    void execute(roots::memory::fabric& owner,const mixed::Tensor& t,const std::vector<mixed::Binding>& b)override{
        if(!supports(t,b))throw std::invalid_argument("RAX CPU requires RAM registrations");
        (void)isa::validate(t.program);
        auto p=plan(t);
        if(!p){reference_->execute(owner,t,b);return;}
        auto i=t.program.code.front();
        auto x=isa::reg(t.program,i.a),w=isa::reg(t.program,i.b),y=isa::reg(t.program,i.dst);
        if(!mixed::binding(b,y.address.object).writable)throw std::invalid_argument("RAX output read-only");
        using mem=roots::memory::fabric;
        std::vector<mem::native_binding> spans{
            {mixed::locate(b,w.address),w.address.bytes,false},
            {mixed::locate(b,x.address),x.address.bytes,false},
            {mixed::locate(b,y.address),y.address.bytes,true}};
        owner.with_allocations(spans,[&](const auto& native){
            std::array<unsigned char*,3> ptr{};
            for(unsigned j=0;j<3;++j){
                auto& s=native[j];ptr[j]=static_cast<unsigned char*>(mapper_?mapper_(s):s.data->direct_host_destination(s.offset,s.length));
                if(!ptr[j])throw std::runtime_error("RAX native RAM span");
            }
            struct Finish{roots::memory::allocation* a;~Finish(){a->finish_mapped_write();}} finish{native[2].data};
            roots::rax2::cpu::submit_fp32(*p,{ptr[0],size_t(w.address.bytes)},
                {ptr[1],size_t(x.address.bytes)},{ptr[2],size_t(y.address.bytes)},unsigned(x.shape[0]),workers_);
        });
        ++calls_;
    }
};
}
