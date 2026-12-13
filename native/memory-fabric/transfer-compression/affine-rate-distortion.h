#pragma once
#include "affine-adaptive.h"
#include <queue>
namespace roots::memory::affine {
// Empirical squared-error limits on decoded FP32 source weights.
// The absolute pointwise error certificate is stored in RAC1 state.
// Shared exponent and existing GPU ABI are unchanged.
struct rate_options {
    double max_tensor_nrmse=0.025;
    double max_block_nrmse=0.20;
    u64 max_grid_bound=1u<<20;
    bool all_widths=false;
};
struct rate_image {
    adaptive_image encoded;
    double weight_nrmse,worst_block_nrmse;
    std::array<word,9> width_counts{};
};
namespace rate_detail {
struct candidate {
    std::array<std::int32_t,block_words> values{};
    double sse=0,absolute=0;
    word payload_words=0;
    bool valid=false;
};
struct choices {
    std::array<candidate,9> c{};
    double norm=0;
    word selected=0;
};
inline candidate evaluate(const float* src,const std::array<double,block_words>& scaled,
                          word n,int exponent,integer base,integer stride,word limit,
                          u64 grid_bound,bool all_widths){
    candidate out;integer lo=grid_limit,hi=-grid_limit;
    for(word j=0;j<n;++j){
        const integer q=stride?std::max<integer>(0,std::min<integer>(limit,
            integer(std::round((scaled[j]-double(base))/double(stride))))):0;
        const integer v=base+stride*q;
        if(v < -grid_limit||v>grid_limit)return {};
        out.values[j]=std::int32_t(v);lo=std::min(lo,v);hi=std::max(hi,v);
        const double actual=std::ldexp(double(v),exponent),err=actual-double(src[j]);
        out.sse+=err*err;
        out.absolute=std::max(out.absolute,adaptive_detail::upper_error(double(src[j]),actual));
    }
    if(magnitude(lo)+u64(hi-lo)>grid_bound)return {};
    integer gcd=0;for(word j=0;j<n;++j)gcd=std::gcd(gcd,integer(out.values[j])-lo);
    const integer high=gcd?(hi-lo)/gcd:0;
    if(high>limit)return {};
    word bits=high==0?0:high<=15?4:8;
    if(all_widths){bits=0;for(word h=word(high);h;h>>=1)++bits;}
    out.payload_words=(n*bits+31)/32;out.valid=true;return out;
}
inline void consider(candidate& a,candidate b){
    if(b.valid&&(!a.valid||b.sse<a.sse||(b.sse==a.sse&&b.payload_words<a.payload_words)))a=std::move(b);
}
inline choices search(const float* src,word n,int exponent,rate_options opt){
    choices out;
    std::array<double,block_words> scaled{};
    double lo=double(grid_limit),hi=-double(grid_limit),sum=0;
    for(word j=0;j<n;++j){
        const double x=src[j];
        out.norm+=x*x;scaled[j]=std::ldexp(x,-exponent);
        lo=std::min(lo,scaled[j]);hi=std::max(hi,scaled[j]);sum+=scaled[j];
    }
    const double mean=sum/n;
    out.c[0]=evaluate(src,scaled,n,exponent,integer(std::round(mean)),0,0,opt.max_grid_bound,opt.all_widths);
    for(word i=1;i<=8;++i){
        if(!opt.all_widths&&i!=4&&i!=8)continue;
        const word limit=(1u<<i)-1;
        const double span=hi-lo;
        const integer stride=std::max<integer>(1,integer(std::ceil(span/limit)));
        candidate best;
        // Try full-range and modest clipped grids. Clipping is never
        // hidden: all actual reconstruction errors enter the local gate
        // and the global rate-distortion budget.
        for(double shrink:{1.0,0.95,0.85,0.70}){
            integer step=std::max<integer>(1,integer(std::round(double(stride)*shrink)));
            integer base=integer(std::round((lo+hi-double(step)*limit)/2));
            for(int iteration=0;iteration<3;++iteration){
                consider(best,evaluate(src,scaled,n,exponent,base,step,limit,opt.max_grid_bound,opt.all_widths));
                // Least-squares fit B+S*q with q fixed, then reassign.
                double sq=0,sqq=0,sxq=0;
                for(word j=0;j<n;++j){
                    const double q=std::max(0.0,std::min(double(limit),std::round((scaled[j]-double(base))/double(step))));
                    sq+=q;sqq+=q*q;sxq+=scaled[j]*q;
                }
                const double denom=n*sqq-sq*sq;
                if(denom<=0)break;
                const double fitted=(n*sxq-sum*sq)/denom;
                if(!std::isfinite(fitted))break;
                step=std::max<integer>(1,integer(std::round(fitted)));
                base=integer(std::round((sum-double(step)*sq)/n));
            }
        }
        // Additional endpoint anchors for asymmetric distributions.
        consider(best,evaluate(src,scaled,n,exponent,integer(std::floor(lo)),stride,limit,opt.max_grid_bound,opt.all_widths));
        consider(best,evaluate(src,scaled,n,exponent,integer(std::ceil(hi))-stride*limit,stride,limit,opt.max_grid_bound,opt.all_widths));
        out.c[i]=std::move(best);
    }
    const double local_budget=out.norm*opt.max_block_nrmse*opt.max_block_nrmse;
    for(auto& c:out.c)if(c.valid&&c.sse>local_budget)c.valid=false;
    bool found=false;
    for(word i=0;i<9;++i)if(out.c[i].valid&&(!found||out.c[i].sse<out.c[out.selected].sse||
       (out.c[i].sse==out.c[out.selected].sse&&out.c[i].payload_words<out.c[out.selected].payload_words))){
        found=true;out.selected=i;
    }
    if(!found)throw std::invalid_argument("RAC1 rate local error gate");
    return out;
}
struct move {double slope,cost;word block,to;};
struct later {bool operator()(const move& a,const move& b)const{
    return a.slope!=b.slope?a.slope>b.slope:a.block!=b.block?a.block>b.block:a.to>b.to;
}};
using queue=std::priority_queue<move,std::vector<move>,later>;
}
// The expensive block search is shared across all requested tensor budgets.
// No promise of a global optimum: greedy incremental cost per byte saved.
class rate_plan {
    std::vector<rate_detail::choices> blocks_;
    word count_=0;int exponent_=0;
    rate_options options_;
    double norm_=0;
public:
    rate_plan(const std::vector<float>& source,rate_options opt):options_(opt){
        if(source.empty()||source.size()>max_words||!std::isfinite(opt.max_tensor_nrmse)||
           opt.max_tensor_nrmse<0||opt.max_tensor_nrmse>1||!std::isfinite(opt.max_block_nrmse)||
           opt.max_block_nrmse<0||opt.max_block_nrmse>1||!opt.max_grid_bound||
           opt.max_grid_bound>u64(grid_limit))throw std::invalid_argument("RAC1 rate options");
        double peak=0;
        for(float x:source){
            if(!std::isfinite(x))throw std::invalid_argument("RAC1 rate finite source");
            peak=std::max(peak,std::fabs(double(x)));
        }
        count_=word(source.size());exponent_=min_exp;
        if(peak==0)exponent_=0;
        else{
            const double headroom=std::max(1.0,(double(opt.max_grid_bound)-1)/3);
            while(exponent_<max_exp&&std::ldexp(peak,-exponent_)>headroom)++exponent_;
            if(std::ldexp(peak,-exponent_)>headroom)throw std::invalid_argument("RAC1 rate grid headroom");
        }
        blocks_.reserve(blocks(count_));
        for(word b=0;b<blocks(count_);++b){
            auto c=rate_detail::search(source.data()+size_t(b)*block_words,block_length(count_,b),exponent_,opt);
            norm_+=c.norm;blocks_.push_back(std::move(c));
        }
    }
    rate_image encode(const std::vector<float>& source,double tensor_nrmse)const{
        if(source.size()!=count_||!std::isfinite(tensor_nrmse)||tensor_nrmse<0||
           tensor_nrmse>options_.max_tensor_nrmse)throw std::invalid_argument("RAC1 rate target");
        // Caller must provide the same source used to construct the plan.
        // Re-check all final values before returning an encoded image.
        std::vector<word> selected;selected.reserve(blocks_.size());
        double sse=0;
        for(const auto& c:blocks_){selected.push_back(c.selected);sse+=c.c[c.selected].sse;}
        const double budget=norm_*tensor_nrmse*tensor_nrmse;
        if(sse>budget)throw std::invalid_argument("RAC1 rate minimum error exceeds tensor budget");
        rate_detail::queue pending;
        auto enqueue=[&](word b){
            const auto& c=blocks_[b];const auto& from=c.c[selected[b]];
            bool found=false;rate_detail::move best{};
            for(word i=0;i<9;++i){
                const auto& to=c.c[i];if(!to.valid||to.payload_words>=from.payload_words)continue;
                const double cost=std::max(0.0,to.sse-from.sse);
                if(cost>budget-sse)continue;
                rate_detail::move m{cost/double((from.payload_words-to.payload_words)*4),cost,b,i};
                if(!found||rate_detail::later{}(best,m)){best=m;found=true;}
            }
            if(found)pending.push(best);
        };
        for(word b=0;b<blocks_.size();++b)enqueue(b);
        while(!pending.empty()){
            const auto m=pending.top();pending.pop();
            if(m.cost>budget-sse){enqueue(m.block);continue;}
            selected[m.block]=m.to;sse+=m.cost;enqueue(m.block);
        }
        std::vector<std::int32_t> grid;grid.reserve(count_);
        double abs_error=0;
        for(word b=0;b<blocks_.size();++b){
            const auto& c=blocks_[b].c[selected[b]];
            const word n=block_length(count_,b);
            grid.insert(grid.end(),c.values.begin(),c.values.begin()+n);
            abs_error=std::max(abs_error,c.absolute);
        }
        auto tensor=image::pack(grid,exponent_,abs_error,options_.all_widths);
        word zero=0,four=0,eight=0;
        std::array<word,9> width_counts{};
        double total_sse=0,total_norm=0,worst=0,checked_abs=0;
        for(word b=0;b<blocks_.size();++b){
            const auto d=tensor.descriptors()[b];
            ++width_counts[d.bits];
            if(!d.bits)++zero;else if(d.bits==4)++four;else if(d.bits==8)++eight;
            double es=0,ns=0;
            for(word j=0;j<block_length(count_,b);++j){
                const word i=b*block_words+j;
                const double original=source[i],value=tensor.at(i).real();
                if(!std::isfinite(original))throw std::invalid_argument("RAC1 rate changed source");
                const double err=value-original;
                es+=err*err;ns+=original*original;
                checked_abs=std::max(checked_abs,adaptive_detail::upper_error(original,value));
            }
            total_sse+=es;total_norm+=ns;
            const double nr=ns>0?std::sqrt(es/ns):es==0?0:(std::numeric_limits<double>::infinity)();
            worst=std::max(worst,nr);
        }
        const double nrmse=total_norm>0?std::sqrt(total_sse/total_norm):total_sse==0?0:(std::numeric_limits<double>::infinity)();
        // Empirical RMS gates (not interval arithmetic). Exact pointwise
        // maximum error remains the upward-rounded certificate.
        if(checked_abs>abs_error||nrmse>tensor_nrmse||worst>options_.max_block_nrmse||
           tensor.transform().get().bound>options_.max_grid_bound)
            throw std::invalid_argument("RAC1 rate final measured error gate");
        return {{std::move(tensor),abs_error,zero,four,eight},nrmse,worst,width_counts};
    }
};
}
