#pragma once
#include <algorithm>
#include <bit>
#include <cstdint>
#include <cmath>
#include <limits>
#include <map>
#include <span>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace roots::rax2 {
using U=std::uint64_t; using I=std::int64_t; using Id=std::uint32_t;
inline constexpr std::size_t max_values=16u*1024u*1024u;
inline void need(bool b,const char* msg){if(!b) throw std::runtime_error(msg);}
inline U mask(unsigned n){return n==64?~U(0):((U(1)<<n)-1);}
inline unsigned width(std::size_t n){return n<=1?0:std::bit_width(n-1);}
inline I add(I a,I b){
    constexpr I lo=std::numeric_limits<I>::min(), hi=std::numeric_limits<I>::max();
    need(!(b>0&&a>hi-b)&&!(b<0&&a<lo-b),"add overflow"); return a+b;
}
inline I sub(I a,I b){
    constexpr I lo=std::numeric_limits<I>::min(), hi=std::numeric_limits<I>::max();
    need(!(b>0&&a<lo+b)&&!(b<0&&a>hi+b),"sub overflow"); return a-b;
}
inline U magnitude(I x){return x<0?U(0)-U(x):U(x);}
inline I mul(I a,I b){
    const bool neg=(a<0)!=(b<0); const U x=magnitude(a), y=magnitude(b);
    const U lim=neg?(U(1)<<63):U(std::numeric_limits<I>::max());
    need(!x||y<=lim/x,"multiply overflow"); const U p=x*y;
    if(neg&&p==(U(1)<<63)) return std::numeric_limits<I>::min();
    return neg?-I(p):I(p);
}
inline I shl(I x,unsigned n){
    need(n<64,"shift width"); if(n==63){need(x==0||x==-1,"shift overflow");return x?std::numeric_limits<I>::min():0;}
    return mul(x,I(U(1)<<n));
}
enum class Op:std::uint8_t{add,sub,mul,shift};
// Interned exact signed integers. prepare is compile time; execute is a
// sparse method-table lookup only. No dense N*N table or runtime insertion.
class MethodBank{
    std::vector<I> values_;
    std::unordered_map<I,Id> ids_;
    using Key=std::tuple<Op,Id,Id>;
    std::map<Key,Id> methods_;
    std::vector<Id> compiled_results_;
    Key key(Op op,Id a,Id b)const{
        need(a<values_.size()&&b<values_.size(),"reference out of range");
        if((op==Op::add||op==Op::mul)&&a>b)std::swap(a,b);
        return {op,a,b};
    }
public:
    Id intern(I v){
        if(auto it=ids_.find(v);it!=ids_.end())return it->second;
        need(values_.size()<max_values,"bank limit");
        Id id=Id(values_.size());values_.push_back(v);ids_.emplace(v,id);return id;
    }
    I value(Id i)const{need(i<values_.size(),"reference out of range");return values_[i];}
    Id prepare(Op op,Id a,Id b){
        const Key k=key(op,a,b);
        if(auto it=methods_.find(k);it!=methods_.end())return it->second;
        const I x=value(a),y=value(b); I r{};
        switch(op){case Op::add:r=add(x,y);break;case Op::sub:r=sub(x,y);break;
        case Op::mul:r=mul(x,y);break;case Op::shift:need(y>=0&&y<64,"shift width");r=shl(x,unsigned(y));break;
        default:throw std::runtime_error("unknown method");}
        Id out=intern(r);methods_.emplace(k,out);return out;
    }
    Id execute(Op op,Id a,Id b)const{
        auto it=methods_.find(key(op,a,b));need(it!=methods_.end(),"unprepared method");return it->second;
    }
    // A compiled instruction may use this dense method handle directly:
    // one table read, no operand resolution or pair-key lookup.
    Id compile_method(Op op,Id a,Id b){
        Id result=prepare(op,a,b);
        need(compiled_results_.size()<max_values,"compiled method limit");
        Id handle=Id(compiled_results_.size());compiled_results_.push_back(result);return handle;
    }
    Id execute_method(Id handle)const{
        need(handle<compiled_results_.size(),"compiled method handle");
        return compiled_results_[handle];
    }
    std::size_t method_count()const{return methods_.size();}
};
// Exact finite binary32 decomposition. Raw bits remain authoritative for
// signed zero, NaNs, infinities and bitwise round trips.
struct Dyadic{I mantissa;int exponent;};
inline Dyadic finite_f32(std::uint32_t u){
    unsigned e=(u>>23)&255u,m=u&0x7fffffu;need(e!=255,"nonfinite float");
    I n=I(m|(e?0x800000u:0u));if(u>>31)n=-n;
    return {n,e?int(e)-150:-149};
}
inline double half(std::uint16_t u){
    unsigned e=(u>>10)&31,m=u&1023;need(e!=31,"nonfinite half");
    double v=std::ldexp(double(m|(e?1024u:0u)),e?int(e)-25:-24);
    return u&0x8000?-v:v;
}
inline U get_le(std::span<const std::uint8_t> b,std::size_t p,unsigned n){
    need(n<=8&&p<=b.size()&&n<=b.size()-p,"truncated field");
    U x=0;for(unsigned i=0;i<n;++i)x|=U(b[p+i])<<(8*i);return x;
}
inline void put_le(std::vector<std::uint8_t>& b,U x,unsigned n){
    for(unsigned i=0;i<n;++i)b.push_back(std::uint8_t(x>>(8*i)));
}
// Packed local dictionary. Empty dictionary means literal stream. A one
// entry bank uses zero index bits. Raw fallback includes all bank overhead.
struct Words{
    std::size_t count{};unsigned bytes{},bits{};
    std::vector<U> dict;std::vector<std::uint8_t> data;
    bool packed()const{return !dict.empty();}
    std::size_t payload_bytes()const{return data.size()+dict.size()*bytes;}
    U index(std::size_t i)const{
        need(packed()&&i<count,"index out of range");if(!bits)return 0;
        const std::size_t bit=i*bits,p=bit/8; const unsigned shift=unsigned(bit%8);
        U x=0;for(unsigned j=0;j<(shift+bits+7)/8;++j)x|=U(data[p+j])<<(8*j);
        return (x>>shift)&mask(bits);
    }
    U at(std::size_t i)const{
        need(i<count,"word out of range");
        if(!packed())return get_le(data,i*bytes,bytes);
        U k=index(i);need(k<dict.size(),"invalid dictionary ID");return dict[std::size_t(k)];
    }
    void validate()const{
        need(count>0&&count<=max_values&&(bytes==1||bytes==2||bytes==4||bytes==8),"invalid word geometry");
        need(dict.size()<=65536,"dictionary limit");
        need(bits==(packed()?width(dict.size()):0),"invalid index width");
        need(data.size()==(packed()?(count*bits+7)/8:count*bytes),"invalid payload size");
        for(U x:dict)need((x&~mask(bytes*8))==0,"wide dictionary value");
        if(packed()){
            auto sorted=dict;std::sort(sorted.begin(),sorted.end());
            need(std::adjacent_find(sorted.begin(),sorted.end())==sorted.end(),"duplicate dictionary values");
            for(std::size_t i=0;i<count;++i)need(index(i)<dict.size(),"invalid dictionary ID");
            if(count*bits%8)need((data.back()>>(count*bits%8))==0,"noncanonical padding");
        }
    }
};
inline Words encode(std::span<const U> input,unsigned bytes,unsigned max_dict=65536){
    need(!input.empty()&&input.size()<=max_values&&(bytes==1||bytes==2||bytes==4||bytes==8)&&max_dict>=1&&max_dict<=65536,"encode geometry");
    Words w;w.count=input.size();w.bytes=bytes;
    std::unordered_map<U,Id> ids;ids.reserve(std::min<std::size_t>(max_dict,input.size()));
    std::vector<Id> indices;indices.reserve(input.size());
    bool overflow=false;
    for(U x:input){
        need((x&~mask(bytes*8))==0,"word too wide");
        if(overflow)continue;
        auto it=ids.find(x);
        if(it==ids.end()){
            if(w.dict.size()==max_dict){overflow=true;continue;}
            Id k=Id(w.dict.size());w.dict.push_back(x);it=ids.emplace(x,k).first;
        }
        indices.push_back(it->second);
    }
    w.bits=width(w.dict.size());
    if(overflow||(input.size()*w.bits+7)/8+w.dict.size()*bytes>=input.size()*bytes){
        w.dict.clear();w.bits=0;w.data.reserve(input.size()*bytes);
        for(U x:input)put_le(w.data,x,bytes);
    }else{
        w.data.resize((input.size()*w.bits+7)/8);
        for(std::size_t i=0;i<indices.size()&&w.bits;++i){
            const std::size_t bit=i*w.bits,p=bit/8;const unsigned shift=unsigned(bit%8);
            const U x=U(indices[i])<<shift;
            for(unsigned j=0;j<(shift+w.bits+7)/8;++j)w.data[p+j]|=std::uint8_t(x>>(8*j));
        }
    }
    w.validate();return w;
}
inline U checksum(std::span<const std::uint8_t> b){
    U h=14695981039346656037ull;for(auto x:b){h^=x;h*=1099511628211ull;}return h;
}
// RNR2 local, little-endian word-bank archive. FNV detects accidental
// corruption only; a RootsMap signed/hashed manifest is needed for remote use.
inline std::vector<std::uint8_t> archive(const Words& w){
    w.validate();std::vector<std::uint8_t> b;
    b.reserve(40+w.payload_bytes());put_le(b,0x32524e52,4);put_le(b,1,2);
    put_le(b,w.bytes,1);put_le(b,w.bits,1);put_le(b,w.count,8);
    put_le(b,w.dict.size(),4);put_le(b,w.data.size(),8);
    for(U x:w.dict)put_le(b,x,w.bytes);
    b.insert(b.end(),w.data.begin(),w.data.end());put_le(b,checksum(b),8);return b;
}
inline Words parse(std::span<const std::uint8_t> b){
    need(b.size()>=36&&b.size()<=max_values*8+65536*8+36,"archive size");
    need(get_le(b,0,4)==0x32524e52&&get_le(b,4,2)==1,"archive version");
    need(checksum(b.first(b.size()-8))==get_le(b,b.size()-8,8),"archive checksum");
    Words w;w.bytes=unsigned(get_le(b,6,1));w.bits=unsigned(get_le(b,7,1));
    const U n=get_le(b,8,8),d=get_le(b,16,4),p=get_le(b,20,8);
    need(n>0&&n<=max_values&&d<=65536&&(w.bytes==1||w.bytes==2||w.bytes==4||w.bytes==8),"archive bounds");
    need(w.bits==(d?width(std::size_t(d)):0),"archive bits");
    need(p==(d?(n*w.bits+7)/8:n*w.bytes)&&28+d*w.bytes+p+8==b.size(),"archive lengths");
    w.count=std::size_t(n);std::size_t off=28;
    for(U i=0;i<d;++i,off+=w.bytes)w.dict.push_back(get_le(b,off,w.bytes));
    w.data.assign(b.begin()+off,b.end()-8);w.validate();return w;
}
inline int lane(U x,unsigned j){int v=int((x>>(8*j))&255);return v<128?v:v-256;}
struct Matrix{
    unsigned rows{},cols{},lanes{};Words words;
    unsigned groups()const{return (cols+lanes-1)/lanes;}
    void validate()const{
        need(rows&&cols&&rows<=65536&&cols<=65536&&(lanes==4||lanes==8),"matrix shape");
        need(U(rows)*groups()==words.count&&words.bytes==lanes,"matrix word shape");words.validate();
    }
};
inline Matrix compile(std::span<const std::int8_t> a,unsigned r,unsigned c,unsigned l=4,unsigned cap=256){
    need(r&&c&&r<=65536&&c<=65536&&(l==4||l==8)&&U(r)*c==a.size(),"matrix shape");
    unsigned g=(c+l-1)/l;need(U(r)*g<=max_values,"matrix cap");
    std::vector<U> v(std::size_t(r)*g);
    for(unsigned y=0;y<r;++y)for(unsigned x=0;x<c;++x)
        v[std::size_t(y)*g+x/l]|=U(std::uint8_t(a[std::size_t(y)*c+x]))<<(8*(x%l));
    Matrix m{r,c,l,encode(v,l,cap)};m.validate();return m;
}
inline int product(U w,std::span<const std::int8_t> x,unsigned g,unsigned l){
    int sum=0;for(unsigned j=0;j<l&&std::size_t(g)*l+j<x.size();++j)
        sum+=lane(w,j)*int(x[std::size_t(g)*l+j]);return sum;
}
// LUT results are tied to this call's activations. Nothing is cached across
// different input versions. A bounded cost gate avoids giant scratch tables.
inline std::vector<I> execute(const Matrix& m,std::span<const std::int8_t> x){
    need(x.size()==m.cols,"activation shape");
    const unsigned g=m.groups();const auto d=m.words.dict.size();std::vector<I> y(m.rows);
    const bool lut=d&&d<=256&&d<m.rows&&std::size_t(g)*d<=max_values;
    std::vector<int> table;
    if(lut){
        table.resize(std::size_t(g)*d);
        for(unsigned k=0;k<g;++k)for(std::size_t j=0;j<d;++j)
            table[std::size_t(k)*d+j]=product(m.words.dict[j],x,k,m.lanes);
    }
    for(unsigned r=0;r<m.rows;++r)for(unsigned k=0;k<g;++k){
        std::size_t i=std::size_t(r)*g+k;
        y[r]+=lut?table[std::size_t(k)*d+m.words.index(i)]:product(m.words.at(i),x,k,m.lanes);
    }
    return y;
}
inline std::vector<I> dense(std::span<const std::int8_t> w,unsigned rows,unsigned cols,std::span<const std::int8_t> x){
    need(U(rows)*cols==w.size()&&x.size()==cols,"dense shape");std::vector<I> y(rows);
    for(unsigned r=0;r<rows;++r)for(unsigned c=0;c<cols;++c)y[r]+=int(w[std::size_t(r)*cols+c])*int(x[c]);return y;
}
// GGML Q4_K: 256 logical weights, two FP16 scales, 12 packed scale/min
// bytes and 128 packed nibble bytes. Keep the nibbles as method IDs.
inline void q4_scale(std::span<const std::uint8_t> b,unsigned g,unsigned& s,unsigned& m){
    const auto* p=b.data()+4;
    if(g<4){s=p[g]&63;m=p[g+4]&63;}
    else{s=(p[g+4]&15)|((p[g-4]>>6)<<4);m=(p[g+4]>>4)|((p[g]>>6)<<4);}
}
inline unsigned q4_id(std::span<const std::uint8_t> b,unsigned g,unsigned j){
    return (b[16+(g/2)*32+j]>>((g%2)*4))&15;
}
inline std::vector<double> q4_execute(std::span<const std::uint8_t> raw,unsigned rows,unsigned blocks,std::span<const std::int8_t> x,bool reference){
    need(rows&&rows<=65536&&blocks&&blocks<=256&&U(rows)*blocks*144==raw.size()&&U(blocks)*256==x.size(),"Q4_K geometry");
    std::vector<int> table;std::vector<int> sums;
    if(reference){
        table.resize(x.size()*16);sums.resize(std::size_t(blocks)*8);
        for(std::size_t i=0;i<x.size();++i){
            sums[i/32]+=x[i];for(unsigned q=0;q<16;++q)table[i*16+q]=int(x[i])*int(q);
        }
    }
    std::vector<double> y(rows);
    for(unsigned r=0;r<rows;++r)for(unsigned k=0;k<blocks;++k){
        auto b=raw.subspan((std::size_t(r)*blocks+k)*144,144);
        double d=half(std::uint16_t(get_le(b,0,2))),dm=half(std::uint16_t(get_le(b,2,2)));
        for(unsigned g=0;g<8;++g){
            unsigned s,m;q4_scale(b,g,s,m);const std::size_t start=std::size_t(k)*256+g*32;
            if(reference){
                int v=0;for(unsigned j=0;j<32;++j)v+=table[(start+j)*16+q4_id(b,g,j)];
                y[r]+=d*double(s)*v-dm*double(m)*sums[start/32];
            }else{
                for(unsigned j=0;j<32;++j)y[r]+=(d*double(s)*q4_id(b,g,j)-dm*double(m))*x[start+j];
            }
        }
    }
    return y;
}
} // namespace
