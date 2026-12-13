#pragma once
// RAC1: exact bounded integer algebra over affine-packed dyadic values.
// No wire ABI; distinct from bit-preserving RCP1 and lossy RCT dictionaries.
#include "compression-assembly.h"
#include <cmath>
#include <numeric>
#include <limits>
namespace roots::memory::affine {
using word=std::uint32_t;
using integer=std::int64_t;
using u64=std::uint64_t;
inline constexpr word block_words=256, max_words=compression::max_words;
inline constexpr integer grid_limit=2147483647;
inline constexpr int min_exp=-149,max_exp=127;
inline u64 magnitude(integer x){return x<0?u64(-(x+1))+1:u64(x);}
inline void exponent_check(int e){if(e<min_exp||e>max_exp)throw std::invalid_argument("RAC1 exponent range");}
inline void scalar_check(integer x){if(magnitude(x)>u64(grid_limit))throw std::overflow_error("RAC1 scalar range");}
inline word blocks(word n){return compression::page_count(n);}
inline word block_length(word n,word b){return compression::page_length(n,b);}
struct descriptor {std::int32_t base;word stride,offset,bits;};
static_assert(sizeof(descriptor)==16);
struct metadata {integer gain=1,bias=0;u64 bound=0;int exponent=0;};
struct result {
    integer grid;int exponent;
    // The integer result is exact; conversion to binary64 can round once.
    double real()const{return std::ldexp(static_cast<double>(grid),exponent);}
};
class state {
    metadata m_;
    u64 original_bound_;
    double error_;
    void set(integer gain,integer bias){
        scalar_check(gain);scalar_check(bias);
        const u64 bound=magnitude(gain)*original_bound_+magnitude(bias);
        if(bound>u64(grid_limit))throw std::overflow_error("RAC1 transformed grid envelope");
        m_.gain=gain;m_.bias=bias;m_.bound=bound;
    }
public:
    state(u64 bound=0,int e=0,double error=0):m_{1,0,bound,e},original_bound_(bound),error_(error){
        exponent_check(e);
        if(bound>u64(grid_limit)||!std::isfinite(error)||error<0)throw std::invalid_argument("RAC1 grid bound");
    }
    metadata get()const{return m_;}
    double error_bound()const{return error_;}
    void add_grid(integer b){scalar_check(b);set(m_.gain,m_.bias+b);}
    void mul_grid(integer a){
        scalar_check(a);
        const double factor=double(magnitude(a));
        double error=error_*factor;
        if(!std::isfinite(error))throw std::overflow_error("RAC1 error envelope");
        if(error_!=0&&factor!=0&&(error==0||std::fma(error_,factor,-error)>0))
            error=std::nextafter(error,(std::numeric_limits<double>::infinity)());
        if(!std::isfinite(error))throw std::overflow_error("RAC1 error envelope");
        set(m_.gain*a,m_.bias*a);error_=error;
    }
    void shift_exponent(int delta){
        const integer e=integer(m_.exponent)+delta;
        if(e<min_exp||e>max_exp)throw std::overflow_error("RAC1 shifted exponent");
        double error=std::ldexp(error_,delta);
        if(!std::isfinite(error))throw std::overflow_error("RAC1 shifted error envelope");
        if(error_!=0&&(error==0||std::ldexp(error,-delta)<error_))
            error=std::nextafter(error,(std::numeric_limits<double>::infinity)());
        if(!std::isfinite(error))throw std::overflow_error("RAC1 shifted error envelope");
        error_=error;m_.exponent=int(e);
    }
    void mul_dyadic(integer numerator,int shift){
        auto next=*this;next.mul_grid(numerator);next.shift_exponent(shift);*this=next;
    }
};
inline std::int32_t float_grid(float f,int e,bool exact){
    exponent_check(e);
    if(!std::isfinite(f))throw std::invalid_argument("RAC1 finite floats only");
    const double scaled=std::ldexp(double(f),-e),rounded=std::round(scaled);
    if(exact&&scaled!=rounded)throw std::invalid_argument("RAC1 float not on exact grid");
    if(rounded < -double(grid_limit)||rounded>double(grid_limit))throw std::overflow_error("RAC1 float grid range");
    return std::int32_t(rounded);
}
// Finest common binary grid on which all finite FP32 input values are exact.
// Zero (including -0) has no grid constraint. Actual packing can still reject.
inline int exact_exponent(const std::vector<float>& values){
    int e=max_exp;bool nonzero=false;
    for(float f:values){
        if(!std::isfinite(f))throw std::invalid_argument("RAC1 finite floats only");
        if(f==0)continue;
        int k=0;
        word sig=word(std::ldexp(std::frexp(std::fabs(double(f)),&k),24));
        int zeros=0;while(!(sig&1u)){sig>>=1;++zeros;}
        e=std::min(e,k-24+zeros);nonzero=true;
    }
    return nonzero?e:0;
}
#if defined(__CUDACC__)
#define ROOTS_RAC_HD __host__ __device__
#else
#define ROOTS_RAC_HD
#endif
// Return four unsigned lanes in a register, never a dense array.
// Last group has zero-padded lanes. Widths 1..8 use a continuous bitstream.
// For odd widths a four-lane group can straddle two words. The next
// word is read only if the group crosses AND the next word exists in the
// same block. Per-block extent is derived from the logical tail length.
ROOTS_RAC_HD inline word lanes(const word* data,descriptor d,word group,word n=block_words){
    if(!d.bits)return 0;
    if(d.bits==8)return data[d.offset+group];
    if(d.bits==4){
        const word x=(data[d.offset+group/2]>>((group%2)*16))&0xffffu;
        return (x&0xfu)|((x&0xf0u)<<4)|((x&0xf00u)<<8)|((x&0xf000u)<<12);
    }
    const word position=group*4*d.bits,index=position/32,shift=position%32;
    const word extent=(n*d.bits+31)/32;
    word v=data[d.offset+index]>>shift;
    if(shift+4*d.bits>32&&index+1<extent)
        v|=data[d.offset+index+1]<<(32-shift);
    const word mask=(1u<<d.bits)-1;
    return (v&mask)|(((v>>d.bits)&mask)<<8)|(((v>>(2*d.bits))&mask)<<16)|(((v>>(3*d.bits))&mask)<<24);
}
ROOTS_RAC_HD inline integer correct_dot(descriptor a,descriptor b,metadata ma,metadata mb,
                                       word n,word sa,word sb,word cross){
    const integer ba=ma.gain*a.base+ma.bias,bb=mb.gain*b.base+mb.bias;
    const integer da=ma.gain*a.stride,db=mb.gain*b.stride;
    return ba*bb*n+da*bb*sa+ba*db*sb+da*db*cross;
}
#undef ROOTS_RAC_HD
inline void dot_bound(metadata a,metadata b,word n){
    // Conservative absolute bound on every term, every partial sum, and
    // the complete result, not just the final sum after cancellation.
    const u64 per=a.bound*b.bound;
    if(per&&n>u64((std::numeric_limits<integer>::max)())/per)
        throw std::overflow_error("RAC1 dot accumulator envelope");
}
class image {
    word count_=0;
    std::vector<descriptor> desc_;
    std::vector<word> packed_;
    state state_;
    image()=default;
public:
    static image pack(const std::vector<std::int32_t>& values,int e=0,double error=0,bool all_widths=false){
        exponent_check(e);
        if(values.empty()||values.size()>max_words)throw std::invalid_argument("RAC1 input extent");
        image out;out.count_=word(values.size());u64 bound=0;
        for(word b=0;b<blocks(out.count_);++b){
            const word start=b*block_words,n=block_length(out.count_,b);
            const auto mm=std::minmax_element(values.begin()+start,values.begin()+start+n);
            const integer base=*mm.first,delta=integer(*mm.second)-base;
            integer stride=0;
            for(word j=0;j<n;++j)stride=std::gcd(stride,integer(values[start+j])-base);
            const integer high=stride?delta/stride:0;
            if(high>255)throw std::invalid_argument("RAC1 block needs wider/raw fallback");
            const u64 envelope=magnitude(base)+u64(delta);
            if(envelope>u64(grid_limit))throw std::overflow_error("RAC1 block grid envelope");
            bound=std::max(bound,envelope);
            word bits=high==0?0:high<=15?4:8;
            if(all_widths){bits=0;for(word h=word(high);h;h>>=1)++bits;}
            const word offset=word(out.packed_.size());
            out.desc_.push_back({std::int32_t(base),word(stride),offset,bits});
            out.packed_.resize(out.packed_.size()+(n*bits+31)/32,0);
            if(bits)for(word j=0;j<n;++j){
                const word q=word((integer(values[start+j])-base)/stride);
                const word position=j*bits,index=offset+position/32,shift=position%32;
                out.packed_[index]|=q<<shift;
                if(shift+bits>32)out.packed_[index+1]|=q>>(32-shift);
            }
        }
        out.state_=state(bound,e,error);return out;
    }
    // Validated packed import, without a dense intermediate. The error
    // certificate is provenance supplied by a trusted encoder; validation
    // establishes structural/numeric safety, not original-source accuracy.
    static image from_packed(word count,int exponent,double error,
                             std::vector<descriptor> descriptors,std::vector<word> payload){
        exponent_check(exponent);
        if(descriptors.size()!=blocks(count)||payload.size()>(u64(count)+3)/4)
            throw std::invalid_argument("RAC1 imported extent");
        u64 offset=0,bound=0;
        for(word b=0;b<descriptors.size();++b){
            const auto d=descriptors[b];const word n=block_length(count,b);
            if(d.bits>8||d.offset!=offset||(!d.bits&&d.stride)||(d.bits&&!d.stride))
                throw std::invalid_argument("RAC1 imported descriptor");
            const word words=(n*d.bits+31)/32;
            if(offset+words>payload.size())throw std::invalid_argument("RAC1 imported payload extent");
            if(words&&(n*d.bits)%32&&payload[size_t(offset+words-1)]>>((n*d.bits)%32))
                throw std::invalid_argument("RAC1 imported padding");
            word low=255,high=0;
            for(word j=0;j<(n+3)/4;++j){
                word v=lanes(payload.data(),d,j,n);
                for(word l=0;l<4&&j*4+l<n;++l){
                    const word q=(v>>(8*l))&255u;
                    low=std::min(low,q);high=std::max(high,q);
                }
            }
            if(low!=0||(d.bits&&high==0))throw std::invalid_argument("RAC1 imported noncanonical range");
            const u64 envelope=magnitude(d.base)+u64(d.stride)*high;
            if(envelope>u64(grid_limit))throw std::invalid_argument("RAC1 imported grid envelope");
            bound=std::max(bound,envelope);offset+=words;
        }
        if(offset!=payload.size())throw std::invalid_argument("RAC1 imported trailing payload");
        image out;out.count_=count;out.state_=state(bound,exponent,error);
        out.desc_=std::move(descriptors);out.packed_=std::move(payload);return out;
    }
    static image floats(const std::vector<float>& input,int e,bool exact=true){
        if(input.empty()||input.size()>max_words)throw std::invalid_argument("RAC1 float extent");
        std::vector<std::int32_t> grid;grid.reserve(input.size());
        for(float f:input)grid.push_back(float_grid(f,e,exact));
        return pack(grid,e,exact?0:std::ldexp(0.5,e));
    }
    static image exact_floats(const std::vector<float>& input){return floats(input,exact_exponent(input),true);}
    word count()const{return count_;}
    const std::vector<descriptor>& descriptors()const{return desc_;}
    const std::vector<word>& payload()const{return packed_;}
    const state& transform()const{return state_;}
    u64 resident_bytes()const{return u64(desc_.size())*sizeof(descriptor)+u64(packed_.size())*4;}
    void add_grid(integer b){state_.add_grid(b);}
    void add_float(float b){state_.add_grid(float_grid(b,state_.get().exponent,true));}
    void mul_grid(integer a){state_.mul_grid(a);}
    void shift_exponent(int e){state_.shift_exponent(e);}
    void mul_dyadic(integer a,int e){state_.mul_dyadic(a,e);}
    result at(word i)const{
        if(i>=count_)throw std::out_of_range("RAC1 index");
        const auto d=desc_[i/block_words];const word j=i%block_words;
        const word q=(lanes(packed_.data(),d,j/4,block_length(count_,i/block_words))>>(8*(j%4)))&255;
        const auto m=state_.get();
        return {m.gain*(integer(d.base)+integer(d.stride)*q)+m.bias,m.exponent};
    }
    result sum()const{
        const auto m=state_.get();dot_bound(m,metadata{1,0,1,0},count_);
        integer total=0;
        for(word b=0;b<desc_.size();++b){
            const auto d=desc_[b];const word n=block_length(count_,b);
            word qsum=0;
            for(word j=0;j<(n+3)/4;++j){
                word v=lanes(packed_.data(),d,j,n);
                for(word k=0;k<4;++k){qsum+=v&255;v>>=8;}
            }
            total+=(m.gain*d.base+m.bias)*n+m.gain*d.stride*qsum;
        }
        return {total,m.exponent};
    }
};
inline integer block_dot(const image& a,word ai,const image& b,word bi,word n){
    const auto da=a.descriptors()[ai],db=b.descriptors()[bi];
    word sa=0,sb=0,cross=0;
    for(word j=0;j<(n+3)/4;++j){
        word x=lanes(a.payload().data(),da,j,n),y=lanes(b.payload().data(),db,j,n);
        for(word k=0;k<4;++k){const word u=x&255,v=y&255;sa+=u;sb+=v;cross+=u*v;x>>=8;y>>=8;}
    }
    return correct_dot(da,db,a.transform().get(),b.transform().get(),n,sa,sb,cross);
}
inline result dot(const image& a,const image& b){
    if(a.count()!=b.count())throw std::invalid_argument("RAC1 dot extent");
    const auto ma=a.transform().get(),mb=b.transform().get();
    dot_bound(ma,mb,a.count());integer sum=0;
    for(word i=0;i<blocks(a.count());++i)sum+=block_dot(a,i,b,i,block_length(a.count(),i));
    return {sum,ma.exponent+mb.exponent};
}
inline void matrix_geometry(word count,word rows,word k,word x){
    if(!rows||!k||k!=x||u64(rows)*k!=count||(rows>1&&k%block_words))
        throw std::invalid_argument("RAC1 matvec shape: complete row blocks required");
}
inline std::vector<result> matvec(const image& a,word rows,word k,const image& x){
    matrix_geometry(a.count(),rows,k,x.count());
    const auto ma=a.transform().get(),mx=x.transform().get();
    dot_bound(ma,mx,k);
    std::vector<result> out(rows);const word nb=blocks(k);
    for(word r=0;r<rows;++r){
        integer sum=0;for(word b=0;b<nb;++b)sum+=block_dot(a,r*nb+b,x,b,block_length(k,b));
        out[r]={sum,ma.exponent+mx.exponent};
    }
    return out;
}
// Upward-rounded, nonnegative binary64 bounds, including underflow.
// Exact zero stays zero; any nonzero underflow rounds to denorm_min.
// These bounds apply to ideal real-valued linear operations and exclude
// a final conversion of the exact dyadic result to binary64.
inline double error_add_up(double a,double b){
    if(a==0)return b;
    if(b==0)return a;
    return std::nextafter(a+b,(std::numeric_limits<double>::infinity)());
}
inline double error_mul_up(double a,double b){
    if(a==0||b==0)return 0;
    return std::nextafter(a*b,(std::numeric_limits<double>::infinity)());
}
inline double product_error_bound(const state& a,const state& b,word k){
    const auto ma=a.get(),mb=b.get();
    const double ea=a.error_bound(),eb=b.error_bound();
    const double va=std::ldexp(double(ma.bound),ma.exponent);
    const double vb=std::ldexp(double(mb.bound),mb.exponent);
    const double terms=error_add_up(error_add_up(error_mul_up(ea,vb),error_mul_up(eb,va)),error_mul_up(ea,eb));
    return error_mul_up(terms,double(k));
}
inline double dot_error_bound(const image& a,const image& b){
    if(a.count()!=b.count())throw std::invalid_argument("RAC1 dot extent");
    return product_error_bound(a.transform(),b.transform(),a.count());
}
inline double matvec_error_bound(const image& a,word rows,word k,const image& x){
    matrix_geometry(a.count(),rows,k,x.count());
    return product_error_bound(a.transform(),x.transform(),k);
}
}
