#pragma once
#include "affine-graph.h"
#include <cstring>
#include <istream>
#include <memory>
namespace roots::memory::affine::program {
enum class route:word {split=0,fused=1,automatic=2};
struct stage {
    word rows,k;
    int min_exponent,max_exponent;
    std::int32_t bias;
    int bias_exponent;
    bool relu,bounded;
    route backend;
    double budget;
};
class plan {
    word input_;
    std::vector<stage> stages_;
public:
    plan(word input,std::vector<stage> stages):input_(input),stages_(std::move(stages)){
        if(!input_||input_>max_words||stages_.empty()||stages_.size()>32)
            throw std::invalid_argument("RAG1 graph extent");
        word previous=input_;
        for(const auto& s:stages_){
            if(!s.rows||s.k!=previous||u64(s.rows)*s.k>max_words||(s.rows>1&&s.k%block_words))
                throw std::invalid_argument("RAG1 stage shape");
            exponent_check(s.min_exponent);exponent_check(s.max_exponent);exponent_check(s.bias_exponent);
            scalar_check(s.bias);
            if(s.min_exponent>s.max_exponent||s.max_exponent-s.min_exponent>31||
               !std::isfinite(s.budget)||s.budget<0||(!s.bounded&&s.budget!=0)||
               word(s.backend)>word(route::automatic))
                throw std::invalid_argument("RAG1 stage policy");
            previous=s.rows;
        }
    }
    word input()const{return input_;}
    const std::vector<stage>& stages()const{return stages_;}
    word output()const{return stages_.back().rows;}
    // Logical resident peak for consecutive intermediate packed images,
    // worst-case 8-bit blocks. Scratch, weights and input are excluded.
    u64 intermediate_upper_bytes()const{
        u64 peak=0,prior=0;
        for(auto s:stages_){
            const u64 next=u64(blocks(s.rows))*sizeof(descriptor)+4*((u64(s.rows)+3)/4);
            peak=std::max(peak,prior+next);prior=next;
        }
        return peak;
    }
};
inline std::vector<repack_op> candidates(const stage& s,int source,double inherited){
    std::vector<repack_op> out;
    // Finest feasible grid first. Bias is a fixed real dyadic constant,
    // not a different numeric bias at every candidate exponent.
    for(int e=s.min_exponent;e<=s.max_exponent;++e){
        std::int32_t bias=0;
        if(!regrid(s.bias,s.bias_exponent-e,0,false,bias))continue;
        repack_op op{e,bias,s.relu,true,s.bounded};
        try{(void)bounded_output_error(source,op,inherited,s.budget);}
        catch(const std::invalid_argument&){continue;}
        if(!s.bounded&&inherited!=0)continue;
        out.push_back(op);
    }
    if(out.empty())throw std::invalid_argument("RAG1 no exponent fits error/bias policy");
    return out;
}
struct trace {
    int exponent=0;route backend=route::split;word attempts=0;u64 bytes=0;
    double absolute_error=0,split_ms=0,fused_ms=0;
};
// Explicitly specialize the selected exponents and backend routes for
// repeated execution. This is a calibrated policy, not a guarantee that
// a new activation fits. All runtime error/range checks remain active.
inline plan specialize(const plan& p,const std::vector<trace>& measured){
    if(measured.size()!=p.stages().size())throw std::invalid_argument("RAG1 specialization extent");
    auto stages=p.stages();
    for(size_t i=0;i<stages.size();++i){
        auto& s=stages[i];const auto t=measured[i];
        if(t.exponent<s.min_exponent||t.exponent>s.max_exponent||
           (t.backend!=route::split&&t.backend!=route::fused)||
           (s.backend!=route::automatic&&s.backend!=t.backend)||
           !std::isfinite(t.absolute_error)||t.absolute_error<0||t.absolute_error>s.budget)
            throw std::invalid_argument("RAG1 specialization policy");
        s.min_exponent=s.max_exponent=t.exponent;s.backend=t.backend;
    }
    return plan(p.input(),std::move(stages));
}
struct cpu_execution {image output;std::vector<trace> stages;};
inline cpu_execution execute_cpu(const plan& p,const std::vector<const image*>& weights,const image& input){
    if(input.count()!=p.input()||weights.size()!=p.stages().size())throw std::invalid_argument("RAG1 binding extent");
    for(size_t i=0;i<weights.size();++i)
        if(!weights[i]||weights[i]->count()!=u64(p.stages()[i].rows)*p.stages()[i].k)
            throw std::invalid_argument("RAG1 weight binding");
    const image* previous=&input;std::unique_ptr<image> resident;
    std::vector<trace> traces;
    for(size_t i=0;i<weights.size();++i){
        const auto s=p.stages()[i];const auto& w=*weights[i];
        const auto acc=matvec(w,s.rows,s.k,*previous);
        const auto error=matvec_error_bound(w,s.rows,s.k,*previous);
        auto ops=candidates(s,acc.front().exponent,error);
        std::unique_ptr<image> next;trace t;
        for(auto op:ops){
            ++t.attempts;
            try{next=std::make_unique<image>(s.bounded?repack_bounded(acc,op,error,s.budget):repack_exact(acc,op));}
            catch(const std::invalid_argument&){continue;}
            catch(const std::overflow_error&){continue;}
            t.exponent=op.exponent;break;
        }
        if(!next)throw std::invalid_argument("RAG1 no representable output grid");
        t.bytes=next->resident_bytes();t.absolute_error=next->transform().error_bound();
        resident=std::move(next);previous=resident.get();traces.push_back(t);
    }
    return {std::move(*resident),std::move(traces)};
}
// RAG1 is a portable little-endian schedule, not native code or a weight
// archive. Exact size, flags, version, and geometry are checked on load.
inline void put32(std::vector<unsigned char>& b,word v){for(unsigned i=0;i<4;++i)b.push_back(static_cast<unsigned char>(v>>(8*i)));}
inline word get32(const std::vector<unsigned char>& b,size_t& pos){
    if(pos>b.size()||b.size()-pos<4)throw std::invalid_argument("RAG1 truncated");
    word v=0;for(unsigned i=0;i<4;++i)v|=word(b[pos++])<<(8*i);return v;
}
inline std::int32_t signed32(word v){std::int32_t x=0;std::memcpy(&x,&v,4);return x;}
inline std::vector<unsigned char> serialize(const plan& p){
    static_assert(sizeof(double)==8&&std::numeric_limits<double>::is_iec559);
    std::vector<unsigned char> b{'R','A','G','1'};
    put32(b,1);put32(b,p.input());put32(b,word(p.stages().size()));
    for(auto s:p.stages()){
        put32(b,s.rows);put32(b,s.k);put32(b,word(s.min_exponent));put32(b,word(s.max_exponent));
        put32(b,word(s.bias));put32(b,word(s.bias_exponent));
        put32(b,word(s.relu)|(word(s.bounded)<<1)|(word(s.backend)<<2));
        u64 bits=0;std::memcpy(&bits,&s.budget,8);put32(b,word(bits));put32(b,word(bits>>32));
    }
    return b;
}
inline plan deserialize(const std::vector<unsigned char>& b){
    if(b.size()<16||b[0]!='R'||b[1]!='A'||b[2]!='G'||b[3]!='1')throw std::invalid_argument("RAG1 magic");
    size_t p=4;
    if(get32(b,p)!=1)throw std::invalid_argument("RAG1 version");
    const word input=get32(b,p),n=get32(b,p);
    if(!n||n>32||b.size()!=16+size_t(n)*36)throw std::invalid_argument("RAG1 length");
    std::vector<stage> stages;
    for(word i=0;i<n;++i){
        stage s{};
        s.rows=get32(b,p);s.k=get32(b,p);s.min_exponent=signed32(get32(b,p));s.max_exponent=signed32(get32(b,p));
        s.bias=signed32(get32(b,p));s.bias_exponent=signed32(get32(b,p));
        const word flags=get32(b,p);
        if(flags&~15u||(flags>>2)>2)throw std::invalid_argument("RAG1 flags");
        s.relu=(flags&1)!=0;s.bounded=(flags&2)!=0;s.backend=route(flags>>2);
        const u64 lo=get32(b,p),hi=get32(b,p),bits=lo|(hi<<32);std::memcpy(&s.budget,&bits,8);
        stages.push_back(s);
    }
    return plan(input,std::move(stages));
}
// Text compiler: input_count stage_count, then rows k min max bias
// bias_exp relu(0/1) bounded(0/1) route(0..2) budget per stage.
inline plan compile_text(std::istream& in){
    word input=0,n=0;
    if(!(in>>input>>n)||!n||n>32)throw std::invalid_argument("RAG1 text header");
    std::vector<stage> stages;
    for(word i=0;i<n;++i){
        stage s{};word relu=0,bounded=0,backend=0;
        if(!(in>>s.rows>>s.k>>s.min_exponent>>s.max_exponent>>s.bias>>s.bias_exponent>>relu>>bounded>>backend>>s.budget)||
           relu>1||bounded>1||backend>2)throw std::invalid_argument("RAG1 text instruction");
        s.relu=relu!=0;s.bounded=bounded!=0;s.backend=route(backend);stages.push_back(s);
    }
    std::string extra;if(in>>extra)throw std::invalid_argument("RAG1 trailing text");
    return plan(input,std::move(stages));
}
}
