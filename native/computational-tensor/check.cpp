#include "rct.hpp"
#include <iostream>
#include <random>
using namespace roots::rct;
static void require(bool ok) { if (!ok) throw std::runtime_error("RCT qualification failed"); }
template<class F> static void rejects(F f) {
    bool ok=false; try { f(); } catch (const std::exception&) { ok=true; } require(ok);
}
int main() try {
    std::mt19937 rng(613);
    for (unsigned n:{1u,63u,64u,65u,255u,256u})
        for (unsigned b=2;b<=8;++b) {
            std::vector<I> a(n),x(n);
            for (unsigned i=0;i<n;++i) {
                a[i]=I(rng()%(1u<<b))-(I(1)<<(b-1));
                x[i]=I(rng()%256)-128;
            }
            const auto w=pack(a,-3,b),v=pack(x,0,8);
            for (unsigned p=2;p<=b;++p) {
                I reference=0;
                const I div=I(1)<<(b-p);
                for (unsigned i=0;i<n;++i) {
                    const I q=a[i]>=0?a[i]/div:-((-a[i]+div-1)/div);
                    require(at(w.get(),i,p)==q); reference+=q*x[i];
                }
                require(dot(w.get(),v.get(),p)==reference);
            }
        }
    constexpr unsigned rows=3,cols=259;
    std::vector<float> original(rows*cols);
    std::vector<I> x(cols);
    for (auto& a:x) a=I(rng()%256)-128;
    std::vector<Desc> ds; std::vector<U> words;
    for (unsigned r=0;r<rows;++r)
        for (unsigned k=0;k<cols;k+=block_size) {
            auto n=std::min(block_size,cols-k);
            for (unsigned i=0;i<n;++i)
                original[r*cols+k+i]=float(int(rng()%2001)-1000)*(k?0.03125f:0.5f);
            auto w=quantize(std::span<const float>(original).subspan(r*cols+k,n),8);
            w.d.offset=words.size(); ds.push_back(w.d);
            words.insert(words.end(),w.data.begin(),w.data.end());
        }
    for (unsigned p=2;p<=8;++p)
        for (bool use_relu:{false,true}) {
            const auto y=execute({rows,cols,ds,words},x,p,use_relu);
            for (unsigned r=0;r<rows;++r) {
                double ref=0,encoded=0;
                for (unsigned k=0;k<cols;++k) {
                    ref+=double(original[r*cols+k])*double(x[k]);
                    const auto w=view(ds[r*2+k/block_size],words);
                    encoded+=std::ldexp(double(at(w,k%block_size,p)*x[k]),w.d.exponent+w.d.bits-int(p));
                }
                if (use_relu) { ref=std::max(0.0,ref); encoded=std::max(0.0,encoded); }
                const double actual=std::ldexp(double(at(y[r].value.get(),0)),y[r].value.d.exponent);
                require(actual==encoded);
                require(std::abs(actual-ref)<=y[r].weight_error_bound);
            }
        }
    for (I v:{std::numeric_limits<I>::min(),I(-1),I(0),I(1),std::numeric_limits<I>::max()}) {
        auto b=pack(std::span<const I>(&v,1),0,width(v));
        require(at(b.get(),0)==v); relu(b); require(at(b.get(),0)==std::max(I(0),v));
    }
    rejects([]{ add(std::numeric_limits<I>::max(),1); });
    rejects([]{ add(std::numeric_limits<I>::min(),-1); });
    rejects([]{ align(std::numeric_limits<I>::max(),1); });
    rejects([]{ align(1,63); });
    rejects([]{ const I v=128; pack(std::span<const I>(&v,1),0,8); });
    rejects([]{ const float v=std::numeric_limits<float>::infinity(); quantize(std::span<const float>(&v,1),8); });
    rejects([]{ view({9,256,0,8},{}); });
    rejects([&]{ execute({rows,cols,ds,words},x,9,false); });
    std::cout<<"validated=yes signed_prefix=yes exact_dot=yes exact_alignment=yes bound=yes packed_relu=yes overflow_rejected=yes\n";
    return 0;
} catch(const std::exception& e) { std::cerr<<e.what()<<"\n"; return 1; }
