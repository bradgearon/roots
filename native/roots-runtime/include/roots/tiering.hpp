#pragma once
#include "roots/mixed.hpp"
#include <cmath>
#include <limits>
namespace roots::runtime {
// A .NET-style method tier controller. A tier describes a qualified
// implementation, not a different ISA or native code supplied by the LLM.
enum class Tier { reference, prepared, native_aot, native_jit };
inline const char* tier_name(Tier t){
    switch(t){case Tier::reference:return "reference";case Tier::prepared:return "prepared";
        case Tier::native_aot:return "native_aot";case Tier::native_jit:return "native_jit";}
    throw std::invalid_argument("invalid method tier");
}
struct TierPolicy {
    CompilationMode mode=CompilationMode::hybrid;
    uint64_t hot_after=3;
    uint64_t expected_reuses=16; // prospective calls, including next one
};
struct TierRoute {
    Tier tier;std::string name;
    std::shared_ptr<mixed::TensorProvider> provider;
    double steady_us,setup_us;
    bool qualified,ready;
};
struct TierReport {
    Tier tier;std::string name;uint64_t successful_calls;
    double estimated_total_us;bool cold;
};
// All specialization identity inputs are trusted owner metadata. A method
// is scoped to a specific model/weight generation and numerical contract,
// plus its exact symbolic program and endpoint/extent signature. A different
// model generation requires a new method; binding addresses are never cached.
struct MethodIdentity {
    std::string generation,interface_id,hardware_profile;
};
struct MethodBinding {uint64_t object,extent;std::string endpoint;bool writable;};
inline bool same_method(const mixed::Tensor& a,const mixed::Tensor& b){
    const auto& x=a.program;const auto& y=b.program;
    if(a.fuse!=b.fuse||x.work_budget!=y.work_budget||x.register_budget!=y.register_budget||
       x.registers.size()!=y.registers.size()||x.code.size()!=y.code.size())return false;
    for(size_t i=0;i<x.registers.size();++i)if(!isa::same_view(x.registers[i],y.registers[i]))return false;
    for(size_t i=0;i<x.code.size();++i){
        auto p=x.code[i],q=y.code[i];
        if(p.code!=q.code||p.dst!=q.dst||p.a!=q.a||p.b!=q.b||
           std::bit_cast<uint32_t>(p.imm)!=std::bit_cast<uint32_t>(q.imm)||p.matrix!=q.matrix)return false;
    }
    return true;
}
class TieredMethod final:public mixed::TensorProvider {
    MethodIdentity identity_;
    mixed::Tensor method_;
    std::vector<MethodBinding> signature_;
    std::vector<TierRoute> routes_;
    TierPolicy policy_;
    uint64_t calls_=0;
    std::optional<TierReport> last_;
    bool match(const mixed::Tensor& t,const std::vector<mixed::Binding>& bindings)const{
        if(!same_method(method_,t)||signature_.size()!=bindings.size())return false;
        for(auto& e:signature_){
            auto it=std::find_if(bindings.begin(),bindings.end(),[&](auto& b){return b.object==e.object;});
            if(it==bindings.end()||it->extent!=e.extent||it->base.hardware_id!=e.endpoint||it->writable!=e.writable)return false;
        }
        return true;
    }
    bool permitted(const TierRoute& r)const{
        if(!r.qualified||!r.provider)return false;
        switch(policy_.mode){
        case CompilationMode::reference:return r.tier==Tier::reference;
        case CompilationMode::aot:return r.tier==Tier::native_aot&&r.ready;
        case CompilationMode::jit:if(r.tier==Tier::native_aot)return false;break;
        case CompilationMode::hybrid:break;
        default:return false;
        }
        if(r.tier==Tier::native_aot&&!r.ready)return false;
        if(r.tier==Tier::native_jit&&calls_<policy_.hot_after)return false;
        return true;
    }
    struct Choice {size_t index;double total;};
    std::optional<Choice> choose(const mixed::Tensor& t,const std::vector<mixed::Binding>& b)const{
        if(!match(t,b))return {};
        std::optional<Choice> best;
        const double horizon=calls_<policy_.hot_after?1.0:double(policy_.expected_reuses);
        for(size_t i=0;i<routes_.size();++i){
            const auto& r=routes_[i];
            if(!permitted(r)||!r.provider->supports(t,b))continue;
            const double total=r.steady_us*horizon+(r.ready?0:r.setup_us);
            if(std::isfinite(total)&&(!best||total<best->total))best=Choice{i,total};
        }
        return best;
    }
public:
    TieredMethod(MethodIdentity identity,mixed::Tensor method,std::vector<MethodBinding> signature,
            std::vector<TierRoute> routes,TierPolicy policy={})
        :identity_(std::move(identity)),method_(std::move(method)),signature_(std::move(signature)),
         routes_(std::move(routes)),policy_(policy){
        if(identity_.generation.empty()||identity_.interface_id.empty()||identity_.hardware_profile.empty()||
           signature_.empty()||signature_.size()>isa::max_batch_registers||routes_.empty()||routes_.size()>16||
           !policy_.expected_reuses||policy_.expected_reuses>1000000||policy_.hot_after>1000000)
            throw std::invalid_argument("method profile geometry");
        switch(policy_.mode){case CompilationMode::reference:case CompilationMode::aot:
            case CompilationMode::jit:case CompilationMode::hybrid:break;default:throw std::invalid_argument("method compilation policy");}
        (void)isa::validate(method_.program);
        std::set<uint64_t> ids;
        for(auto& b:signature_)if(!b.object||!b.extent||b.endpoint.empty()||!ids.insert(b.object).second)
            throw std::invalid_argument("method binding signature");
        for(auto v:method_.program.registers){
            auto it=std::find_if(signature_.begin(),signature_.end(),[&](auto& b){return b.object==v.address.object;});
            if(it==signature_.end()||v.address.offset>it->extent||v.address.bytes>it->extent-v.address.offset)
                throw std::invalid_argument("method register signature");
        }
        std::set<std::string> names;
        for(auto& r:routes_){
            (void)tier_name(r.tier);
            if(r.name.empty()||!names.insert(r.name).second||!std::isfinite(r.steady_us)||r.steady_us<0||
               !std::isfinite(r.setup_us)||r.setup_us<0||(r.qualified&&!r.provider))
                throw std::invalid_argument("method route profile");
        }
    }
    const MethodIdentity& identity()const noexcept{return identity_;}
    uint64_t successful_calls()const noexcept{return calls_;}
    const std::optional<TierReport>& last()const noexcept{return last_;}
    bool supports(const mixed::Tensor& t,const std::vector<mixed::Binding>& b)const override{return choose(t,b).has_value();}
    // Owner serialized. No dispatch retry; a failed native launch may have
    // written output. Promote only after successful completion. Native AOT
    // candidates must guarantee no JIT fallback themselves; the existing
    // automatic CUDA adapter is not a strict AOT-only provider.
    void execute(roots::memory::fabric& f,const mixed::Tensor& t,const std::vector<mixed::Binding>& b)override{
        auto chosen=choose(t,b);if(!chosen)throw std::runtime_error("no qualified method tier");
        auto& route=routes_[chosen->index];bool cold=!route.ready;
        last_.reset();
        route.provider->execute(f,t,b);
        route.ready=true;
        if(calls_!=UINT64_MAX)++calls_;
        last_=TierReport{route.tier,route.name,calls_,chosen->total,cold};
    }
};
// Multiple methods can share an owner and a dispatcher. Ambiguous method
// registrations fail closed; callers may use explicit per-stage dispatch.
class TieredProvider final:public mixed::TensorProvider {
    std::vector<std::shared_ptr<TieredMethod>> methods_;
    TieredMethod* select(const mixed::Tensor& t,const std::vector<mixed::Binding>& b)const{
        TieredMethod* found=nullptr;
        for(auto& m:methods_)if(m->supports(t,b)){if(found)throw std::invalid_argument("ambiguous tiered method");found=m.get();}
        return found;
    }
public:
    explicit TieredProvider(std::vector<std::shared_ptr<TieredMethod>> methods):methods_(std::move(methods)){
        if(methods_.empty()||methods_.size()>128||std::any_of(methods_.begin(),methods_.end(),[](auto& m){return !m;}))
            throw std::invalid_argument("tiered method catalog");
    }
    bool supports(const mixed::Tensor& t,const std::vector<mixed::Binding>& b)const override{return select(t,b)!=nullptr;}
    void execute(roots::memory::fabric& f,const mixed::Tensor& t,const std::vector<mixed::Binding>& b)override{
        auto* m=select(t,b);if(!m)throw std::runtime_error("no matching tiered method");m->execute(f,t,b);
    }
};
}
