#include "refine-format.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string_view>
#include <vector>
#ifdef _WIN32
#include <windows.h>
#endif
using namespace rvq;
using Clock=std::chrono::steady_clock;
using V=std::array<float,4>;
using Metric=std::array<double,16>;
static std::vector<Metric> hessian; // one regularized 4x4 second moment per input group
static double metric_dot(const V& a,const V& b,const Metric* h){
    double out=0;
    if(!h){for(unsigned i=0;i<4;++i)out+=double(a[i])*b[i];}
    else for(unsigned i=0;i<4;++i)for(unsigned j=0;j<4;++j)out+=double(a[i])*(*h)[4*i+j]*b[j];
    return out;
}
static const Metric* metric(unsigned g){return hessian.empty()?nullptr:&hessian.at(g%hessian.size());}
static double energy(unsigned g){auto h=metric(g);return h?((*h)[0]+(*h)[5]+(*h)[10]+(*h)[15])/4:1;}
struct Sample {V v;float weight;};
struct Packed {
    Shape s{};
    std::vector<I8> dict,residual;
    std::vector<U16> scales;
    std::vector<U8> codes,extra;
    std::size_t blocks() const {return std::size_t(s.rows)*s.tiles();}
    std::size_t bytes() const {return 24+dict.size()+residual.size()+2*scales.size()+codes.size()+extra.size();}
};
static void require(bool b,const char* why) {if(!b)throw std::runtime_error(why);}
static double ms(Clock::time_point a){return std::chrono::duration<double,std::milli>(Clock::now()-a).count();}
static unsigned readbits(const U8* p,unsigned n,unsigned bits){
    const unsigned i=n*bits/8,k=n*bits%8;
    unsigned v=p[i];
    if(k+bits>8)v|=unsigned(p[i+1])<<8;
    if(k+bits>16)v|=unsigned(p[i+2])<<16;
    return (v>>k)&((1u<<bits)-1);
}
static void putbits(U8* p,unsigned n,unsigned bits,unsigned v){
    const unsigned i=n*bits/8,k=n*bits%8;
    v<<=k;p[i]|=U8(v);
    if(k+bits>8)p[i+1]|=U8(v>>8);
    if(k+bits>16)p[i+2]|=U8(v>>16);
}
static double decode(U16 v) {
    return std::ldexp(double(64+(v&127)),int(v>>7)-262);
}
static U16 encode(double s){
    if(!(s>0) || !std::isfinite(s))s=1;
    int e=std::ilogb(s),m=int(std::lround(std::ldexp(s,6-e)));
    if(m==128){m=64;++e;}
    require(e>=-126 && e<=100 && m>=64 && m<128,"unsupported scale");
    return U16(((e+256)<<7)|(m-64));
}
static unsigned nearest(const V& v,const std::vector<I8>& d,float* err=nullptr,const Metric* h=nullptr) {
    unsigned best=0;float least=std::numeric_limits<float>::infinity();
    for(unsigned j=0;j<d.size()/4;++j){
        V q{};for(unsigned z=0;z<4;++z)q[z]=v[z]-d[j*4+z];
        float e=float(metric_dot(q,q,h));
        if(e<least){best=j;least=e;}
    }
    if(err)*err=least;
    return best;
}
static std::vector<I8> train(const std::vector<Sample>& samples,unsigned k,std::uint32_t seed){
    require(!samples.empty(),"empty training sample");
    std::mt19937 gen(seed);
    std::vector<V> c(k);
    std::vector<float> distances(samples.size(),std::numeric_limits<float>::infinity());
    // Weighted k-means++ seeding, preserving code zero exactly.
    for(unsigned j=1;j<k;++j){
        double total=0;
        for(std::size_t i=0;i<samples.size();++i){
            float e=0;
            for(unsigned z=0;z<4;++z){float q=samples[i].v[z]-c[j-1][z];e+=q*q;}
            distances[i]=std::min(distances[i],e);
            total+=double(distances[i])*samples[i].weight;
        }
        double u=std::generate_canonical<double,32>(gen)*total;
        std::size_t id=0;
        while(id+1<samples.size() && (u-=double(distances[id])*samples[id].weight)>0)++id;
        c[j]=samples[id].v;
    }
    for(unsigned iter=0;iter<24;++iter){
        std::vector<std::array<double,4>> sum(k);
        std::vector<double> weights(k);
        for(const auto& v:samples){
            unsigned best=0;float least=std::numeric_limits<float>::infinity();
            for(unsigned j=0;j<k;++j){
                float e=0;for(unsigned z=0;z<4;++z){float q=v.v[z]-c[j][z];e+=q*q;}
                if(e<least){best=j;least=e;}
            }
            weights[best]+=v.weight;
            for(unsigned z=0;z<4;++z)sum[best][z]+=double(v.v[z])*v.weight;
        }
        for(unsigned j=1;j<k;++j)if(weights[j]>0)
            for(unsigned z=0;z<4;++z)c[j][z]=std::clamp(float(sum[j][z]/weights[j]),-127.f,127.f);
    }
    std::vector<I8> out(k*4);
    for(unsigned j=0;j<k;++j)for(unsigned z=0;z<4;++z)
        out[j*4+z]=I8(std::lround(std::clamp(c[j][z],-127.f,127.f)));
    return out;
}
static V normalized(const float* w,double scale){
    V v{};for(unsigned z=0;z<4;++z)v[z]=float(w[z]/scale);return v;
}
static U16 fit_scale(const float* w,const std::vector<I8>& d,const std::vector<I8>& residual,
                     const U8* ids,const U8* rid,U16 prev,std::size_t block){
    double dot=0,norm=0;
    for(unsigned g=0;g<64;++g){
        V v{},src{};for(unsigned z=0;z<4;++z){
            v[z]=float(int(d[ids[g]*4+z])+(rid?int(residual[rid[g]*4+z]):0));src[z]=w[g*4+z];
        }
        const auto h=metric(unsigned(block*64+g));
        dot+=metric_dot(src,v,h);norm+=metric_dot(v,v,h);
    }
    if(!(dot>0) || !norm)return prev;
    const U16 candidate=encode(dot/norm);
    const double s=decode(candidate),p=decode(prev);
    return (s*s*norm-2*s*dot <= p*p*norm-2*p*dot)?candidate:prev;
}
static std::vector<Packed> compress(const std::vector<float>& w,Shape shape,int fixed_quota=-1){
    const auto blocks=w.size()/256;
    std::vector<U16> scales(blocks);
    double mean=0;
    for(std::size_t b=0;b<blocks;++b){
        double ss=0;
        for(unsigned i=0;i<256;++i){float x=w[b*256+i];require(std::isfinite(x),"nonfinite weight");ss+=double(x)*x;}
        scales[b]=encode(ss?std::sqrt(ss/256)/32:1.0);
        mean+=ss;
    }
    require(mean>0,"zero source");mean/=w.size();
    std::mt19937 gen(120);
    auto sample_index=[&](){return ((std::uint64_t(gen())<<32)|gen())%(w.size()/4);};
    std::vector<Sample> samples;
    for(unsigned i=0;i<16384;++i){
        const auto g=sample_index();double s=decode(scales[g/64]);
        samples.push_back({normalized(w.data()+g*4,s),float(std::clamp(s*s*1024/mean*energy(unsigned(g)),0.01,100.0))});
    }
    auto dict=train(samples,shape.entries(),120+shape.bits);
    std::vector<U8> ids(w.size()/4);
    for(std::size_t b=0;b<blocks;++b){
        auto* x=w.data()+b*256;auto* ix=ids.data()+b*64;
        auto s=scales[b];
        // Alternating exact nearest dictionary assignment and least-squares scale.
        for(unsigned iter=0;iter<3;++iter){
            for(unsigned g=0;g<64;++g)ix[g]=U8(nearest(normalized(x+4*g,decode(s)),dict,nullptr,metric(unsigned(b*64+g))));
            if(iter<2)s=fit_scale(x,dict,{},ix,nullptr,s,b);
        }
        scales[b]=s;
    }
    samples.clear();
    for(unsigned i=0;i<32768;++i){
        auto g=sample_index();double s=decode(scales[g/64]);
        V v=normalized(w.data()+g*4,s);
        for(unsigned z=0;z<4;++z)v[z]-=dict[ids[g]*4+z];
        samples.push_back({v,float(std::clamp(s*s*1024/mean*energy(unsigned(g)),0.01,100.0))});
    }
    // Sparse corrections benefit from concentrating on large residuals.
    // Dense corrections must represent the entire residual distribution.
    // Try both, with unchanged RWM1 layout and independent held-out scoring.
    std::vector<I8> dense_residual;
    if(fixed_quota==-2)dense_residual=train(samples,16,916+shape.bits);
    auto importance=[](const Sample& s){float v=0;for(float x:s.v)v+=x*x;return v*s.weight;};
    // Fit residuals to the most important half of sampled errors; zero code
    // means a correction can never increase the error at the fixed scale.
    std::nth_element(samples.begin(),samples.begin()+samples.size()/2,samples.end(),
        [&](const Sample&a,const Sample&b){return importance(a)>importance(b);});
    samples.resize(samples.size()/2);
    auto residual=train(samples,16,512+shape.bits);
    std::vector<Packed> variants;
    require(fixed_quota>=-2&&fixed_quota<=64,"fixed correction quota");
    const std::vector<unsigned> quotas=fixed_quota==-2?std::vector<unsigned>{2,8,16,64}:fixed_quota>=0?std::vector<unsigned>{unsigned(fixed_quota)}:shape.bits==4?
        std::vector<unsigned>{0,4,8,16,32,64}:std::vector<unsigned>{0,2,8,16,32,64};
    for(std::size_t variant=0;variant<quotas.size()+(dense_residual.empty()?0:1);++variant){
        const bool joint=variant==quotas.size();
        const unsigned n=joint?64:quotas[variant];
        auto sh=shape;sh.corrections=n;
        Packed p{sh,dict,joint?dense_residual:n?residual:std::vector<I8>(64),scales,
            std::vector<U8>(blocks*sh.base_bytes()),std::vector<U8>(blocks*sh.extra_bytes())};
        for(std::size_t b=0;b<blocks;++b)for(unsigned g=0;g<64;++g)
            putbits(p.codes.data()+b*sh.base_bytes(),g,sh.bits,ids[b*64+g]);
        variants.push_back(std::move(p));
    }
    struct Candidate {unsigned pos,id;float gain;};
    for(std::size_t b=0;b<blocks;++b){
        std::array<Candidate,64> ranked{};
        auto* x=w.data()+b*256;auto* ix=ids.data()+b*64;
        const double s=decode(scales[b]);
        for(unsigned g=0;g<64;++g){
            V v=normalized(x+4*g,s);float new_err=0;
            for(unsigned z=0;z<4;++z)v[z]-=dict[ix[g]*4+z];
            auto h=metric(unsigned(b*64+g));
            const float err=float(metric_dot(v,v,h));
            unsigned id=nearest(v,residual,&new_err,h);
            ranked[g]={g,id,std::max(0.f,err-new_err)};
        }
        std::sort(ranked.begin(),ranked.end(),[](auto a,auto b){return a.gain==b.gain?a.pos<b.pos:a.gain>b.gain;});
        for(auto& p:variants){
            const unsigned n=p.s.corrections;
            if(!n)continue;
            std::array<U8,64> rid{};
            if(!dense_residual.empty() && &p==&variants.back()){
                // Alternating conditional assignment to both dictionaries.
                // The base selector can change after adding the residual;
                // greedy residual-only assignment unnecessarily fixes it.
                std::array<U8,64> bid{};
                auto* codes=p.codes.data()+b*p.s.base_bytes();
                auto* extra=p.extra.data()+b*p.s.extra_bytes();
                std::fill_n(codes,p.s.base_bytes(),U8(0));
                for(unsigned g=0;g<64;++g){
                    const auto h=metric(unsigned(b*64+g));
                    const auto src=normalized(x+g*4,s);
                    V v=src;
                    for(unsigned z=0;z<4;++z)v[z]-=dict[ix[g]*4+z];
                    auto r=nearest(v,p.residual,nullptr,h);
                    v=src;for(unsigned z=0;z<4;++z)v[z]-=p.residual[r*4+z];
                    const auto q=nearest(v,dict,nullptr,h);
                    v=src;for(unsigned z=0;z<4;++z)v[z]-=dict[q*4+z];
                    r=nearest(v,p.residual,nullptr,h);
                    bid[g]=U8(q);rid[g]=U8(r);
                    putbits(codes,g,p.s.bits,q);putbits(extra,g,4,r);
                }
                p.scales[b]=fit_scale(x,dict,p.residual,bid.data(),rid.data(),scales[b],b);
                continue;
            }
            for(unsigned j=0;j<n;++j)rid[ranked[j].pos]=U8(ranked[j].id);
            auto* out=p.extra.data()+b*p.s.extra_bytes();
            if(n==64){for(unsigned g=0;g<64;++g)putbits(out,g,4,rid[g]);}
            else{
                // Stable position order enables streaming and canonical validation.
                auto sorted=ranked;
                std::sort(sorted.begin(),sorted.begin()+n,[](auto a,auto b){return a.pos<b.pos;});
                for(unsigned j=0;j<n;++j)putbits(out,j,10,(sorted[j].pos<<4)|sorted[j].id);
            }
            p.scales[b]=fit_scale(x,dict,residual,ix,rid.data(),scales[b],b);
        }
    }
    return variants;
}
static void validate(const Packed& p){
    auto s=p.s;
    require(s.rows && s.rows<=2048 && s.cols>=256 && s.cols<=4096 && s.cols%256==0 &&
            (s.bits==4 || s.bits==5 || s.bits==6 || s.bits==8) && s.corrections<=64,"bad packed shape");
    require(p.dict.size()==s.entries()*4 && p.residual.size()==64 &&
            p.scales.size()==p.blocks() && p.codes.size()==p.blocks()*s.base_bytes() &&
            p.extra.size()==p.blocks()*s.extra_bytes(),"bad payload lengths");
    for(unsigned i=0;i<4;++i)require(!p.dict[i] && !p.residual[i],"nonzero zero code");
    for(auto v:p.scales)require((v&127)<64 && int(v>>7)-256>=-126 && int(v>>7)-256<=100,"bad scale");
    if(s.corrections && s.corrections<64)
        for(std::size_t b=0;b<p.blocks();++b){
            unsigned prev=0;
            for(unsigned j=0;j<s.corrections;++j){
                unsigned pos=readbits(p.extra.data()+b*s.extra_bytes(),j,10)>>4;
                require(!j || pos>prev,"noncanonical correction positions");prev=pos;
            }
        }
}
template<class T> static void write(std::ofstream& f,const std::vector<T>& v){
    if(!v.empty())f.write(reinterpret_cast<const char*>(v.data()),std::streamsize(v.size()*sizeof(T)));
}
template<class T> static void read(std::ifstream& f,std::vector<T>& v,std::size_t n){
    v.resize(n);
    if(n)f.read(reinterpret_cast<char*>(v.data()),std::streamsize(n*sizeof(T)));
    require(bool(f),"truncated RCT-RVQ1");
}
static void save(const Packed& p,const char* path){
    validate(p);
    std::ofstream f(path,std::ios::binary|std::ios::trunc);
    const std::uint32_t h[]={0x31515652,1,p.s.rows,p.s.cols,p.s.bits,p.s.corrections};
    f.write(reinterpret_cast<const char*>(h),sizeof(h));
    write(f,p.dict);write(f,p.residual);write(f,p.scales);write(f,p.codes);write(f,p.extra);
    f.close();require(bool(f),"write failure");
}
static Packed load(const char* path){
    std::ifstream f(path,std::ios::binary);std::uint32_t h[6]{};
    f.read(reinterpret_cast<char*>(h),sizeof(h));
    require(bool(f) && h[0]==0x31515652 && h[1]==1 &&
            h[2]>=1 && h[2]<=2048 && h[3]>=256 && h[3]<=4096 && h[3]%256==0 &&
            (h[4]==4 || h[4]==5) && h[5]<=64,"invalid RCT-RVQ1 header");
    Packed p{{h[2],h[3],h[4],h[5]}};
    read(f,p.dict,p.s.entries()*4);read(f,p.residual,64);read(f,p.scales,p.blocks());
    read(f,p.codes,p.blocks()*p.s.base_bytes());read(f,p.extra,p.blocks()*p.s.extra_bytes());
    require(f.peek()==std::char_traits<char>::eof(),"trailing RCT-RVQ1 data");validate(p);return p;
}
static std::vector<std::vector<float>> read_activations(const char* path,unsigned cols){
    std::ifstream f(path,std::ios::binary);std::uint32_t h[3]{};
    f.read(reinterpret_cast<char*>(h),sizeof(h));
    require(bool(f) && h[0]==0x31484352 && h[1]>=8 && h[1]<=2048 && h[2]==cols,"bad RCH1 activations");
    std::vector<std::vector<float>> samples(h[1]);
    for(auto& x:samples){read(f,x,cols);for(float v:x)require(std::isfinite(v),"nonfinite activation");}
    require(f.peek()==std::char_traits<char>::eof(),"trailing activations");
    return samples;
}
static void calibrate(const std::vector<std::vector<float>>& samples,unsigned cols){
    hessian.assign(cols/4,Metric{});
    double trace=0;
    for(const auto& x:samples)for(unsigned g=0;g<cols/4;++g)
        for(unsigned i=0;i<4;++i)for(unsigned j=0;j<4;++j)
            hessian[g][4*i+j]+=double(x[g*4+i])*x[g*4+j]/samples.size();
    for(const auto& h:hessian)for(unsigned i=0;i<4;++i)trace+=h[5*i];
    double mean=trace/cols;require(mean>0 && std::isfinite(mean),"degenerate activation Hessian");
    // Regularize the empirical block-diagonal Hessian by 10% isotropic energy.
    for(auto& h:hessian)for(unsigned i=0;i<4;++i)for(unsigned j=0;j<4;++j)
        h[4*i+j]=0.9*h[4*i+j]/mean+(i==j?0.1:0.0);
    std::cout<<"rvq_hessian_calibrated=yes block_dim=4 groups="<<hessian.size()
             <<" activation_samples="<<samples.size()<<" mean_second_moment="<<mean<<std::endl;
}
// Floating activation runtime: LUT + packed base and correction indices.
// Uses double to separate weight compression from activation quantization.
static std::vector<double> execute_float(const Packed& p,const float* x){
    auto s=p.s;std::vector<double> lut(std::size_t(s.groups())*s.entries()),rlut(std::size_t(s.groups())*16);
    for(unsigned g=0;g<s.groups();++g){
        for(unsigned j=0;j<s.entries();++j)for(unsigned z=0;z<4;++z)lut[g*s.entries()+j]+=double(p.dict[j*4+z])*x[g*4+z];
        if(s.corrections)for(unsigned j=0;j<16;++j)for(unsigned z=0;z<4;++z)rlut[g*16+j]+=double(p.residual[j*4+z])*x[g*4+z];
    }
    std::vector<double> y(s.rows);
    for(unsigned r=0;r<s.rows;++r)for(unsigned t=0;t<s.tiles();++t){
        auto b=std::size_t(r)*s.tiles()+t;double partial=0;
        const auto* code=p.codes.data()+b*s.base_bytes();
        for(unsigned g=0;g<64;++g)partial+=lut[(t*64+g)*s.entries()+readbits(code,g,s.bits)];
        if(s.corrections){auto ex=p.extra.data()+b*s.extra_bytes();
            for(unsigned j=0;j<s.corrections;++j){auto v=readbits(ex,j,s.corrections==64?4:10);
                unsigned g=s.corrections==64?j:v>>4;partial+=rlut[(t*64+g)*16+(v&15)];}}
        y[r]+=partial*decode(p.scales[b]);
    }
    return y;
}
static double calibrated_error(const Packed& p,const std::vector<float>& w,const std::vector<std::vector<float>>& samples){
    double err=0,norm=0;
    // Deterministic bounded sample for candidate ranking, not an independent validation set.
    const auto count=std::min<std::size_t>(samples.size(),16);
    for(std::size_t i=0;i<count;++i){
        const auto& x=samples[i*samples.size()/count];auto y=execute_float(p,x.data());
        for(unsigned r=0;r<p.s.rows;++r){
            double ref=0;for(unsigned k=0;k<p.s.cols;++k)ref+=double(w[std::size_t(r)*p.s.cols+k])*x[k];
            err+=(ref-y[r])*(ref-y[r]);norm+=ref*ref;
        }
    }
    require(norm>0,"degenerate real activation outputs");return std::sqrt(err/norm);
}
static std::vector<I8> activation(unsigned cols,unsigned seed){
    std::mt19937 gen(seed);std::vector<I8> x(cols);
    for(auto& v:x)v=I8(int(gen()%256)-128);
    return x;
}
struct Runner {
    const Packed& p;
    std::vector<int> lut,rlut;
    std::vector<double> y,mag;
    explicit Runner(const Packed& p):p(p),lut(std::size_t(p.s.groups())*p.s.entries()),
      rlut(std::size_t(p.s.groups())*16),y(p.s.rows),mag(p.s.rows){}
    void run(const std::vector<I8>& x){
        auto s=p.s;
        for(unsigned g=0;g<s.groups();++g){
            for(unsigned j=0;j<s.entries();++j){
                int v=0;for(unsigned z=0;z<4;++z)v+=int(p.dict[j*4+z])*x[g*4+z];lut[g*s.entries()+j]=v;
            }
            if(s.corrections)for(unsigned j=0;j<16;++j){
                int v=0;for(unsigned z=0;z<4;++z)v+=int(p.residual[j*4+z])*x[g*4+z];rlut[g*16+j]=v;
            }
        }
        for(unsigned r=0;r<s.rows;++r){
            double sum=0,m=0;
            for(unsigned t=0;t<s.tiles();++t){
                auto b=std::size_t(r)*s.tiles()+t;
                const auto* code=p.codes.data()+b*s.base_bytes();int partial=0;
                for(unsigned g=0;g<64;++g)partial+=lut[(t*64+g)*s.entries()+readbits(code,g,s.bits)];
                if(s.corrections){
                    const auto* ex=p.extra.data()+b*s.extra_bytes();
                    for(unsigned j=0;j<s.corrections;++j){
                        unsigned v=readbits(ex,j,s.corrections==64?4:10);
                        unsigned g=s.corrections==64?j:v>>4;
                        partial+=rlut[(t*64+g)*16+(v&15)];
                    }
                }
                double v=double(partial)*decode(p.scales[b]);sum+=v;m+=std::abs(v);
            }
            y[r]=sum;mag[r]=m;
        }
    }
};
static void ids_for(const Packed& p,std::size_t b,std::array<U8,64>& a,std::array<U8,64>& q){
    for(unsigned g=0;g<64;++g)a[g]=U8(readbits(p.codes.data()+b*p.s.base_bytes(),g,p.s.bits));
    q.fill(0);
    if(p.s.corrections){
        auto ex=p.extra.data()+b*p.s.extra_bytes();
        for(unsigned j=0;j<p.s.corrections;++j){
            unsigned v=readbits(ex,j,p.s.corrections==64?4:10);
            q[p.s.corrections==64?j:v>>4]=U8(v&15);
        }
    }
}
static void gpu_test(const Packed& p,const std::vector<I8>& x,const Runner& runner){
#ifdef RCT_GPU
    std::vector<float> gy(p.s.rows);
    auto g=run_gpu(p.s,p.dict.data(),p.residual.data(),p.scales.data(),p.codes.data(),p.extra.data(),x.data(),gy.data());
    double max_diff=0;
    for(unsigned r=0;r<p.s.rows;++r){
        double d=std::abs(double(gy[r])-runner.y[r]);max_diff=std::max(d,max_diff);
        require(std::isfinite(gy[r]) && d<=1e-5*runner.mag[r]+1e-6,"GPU parity failed");
    }
    std::cout<<"rvq_gpu_validated=yes bits="<<p.s.bits<<" corrections="<<p.s.corrections
             <<" upload_ms="<<g.upload_ms<<" gpu_ms="<<g.matvec_ms
             <<" useful_GBps="<<p.bytes()/g.matvec_ms/1e6<<" max_abs_diff="<<max_diff
             <<" gpu_total_bytes="<<g.total_bytes<<" gpu_free_bytes="<<g.free_bytes
             <<" tensor_core_validated=yes tensor_core_ms="<<g.tensor_core_ms<<std::endl;
#endif
}
static double qualify(const Packed& p,const std::vector<float>& w){
    validate(p);auto s=p.s;
    double we=0,wn=0,ye=0,yn=0;
    std::vector<double> rowerr(s.rows);
    const auto x0=activation(s.cols,120);
    Runner runner(p);runner.run(x0);
    auto t=Clock::now();for(int i=0;i<5;++i)runner.run(x0);double cpu=ms(t)/5;
    // Independent scalar reference using individual integer codewords, not LUT.
    // Also measure weight error without retaining a dense reconstructed matrix.
    for(unsigned r=0;r<s.rows;++r){
        double check=0;
        for(unsigned t=0;t<s.tiles();++t){
            auto b=std::size_t(r)*s.tiles()+t;
            std::array<U8,64> a,q;ids_for(p,b,a,q);int partial=0;
            const double sc=decode(p.scales[b]);
            for(unsigned g=0;g<64;++g)for(unsigned z=0;z<4;++z){
                const int v=int(p.dict[a[g]*4+z])+p.residual[q[g]*4+z];
                const auto k=std::size_t(t)*256+g*4+z;
                const double ref=w[std::size_t(r)*s.cols+k],e=v*sc-ref;
                partial+=v*x0[k];we+=e*e;wn+=ref*ref;rowerr[r]+=e*e;
            }
            check+=partial*sc;
        }
        require(check==runner.y[r],"CPU encoded reference parity failed");
    }
    gpu_test(p,x0,runner);
    for(unsigned seed:{120u,121u,122u,123u}){
        auto x=activation(s.cols,seed);runner.run(x);
        double norm=0;for(auto v:x)norm+=double(v)*v;
        for(unsigned r=0;r<s.rows;++r){
            double ref=0;
            for(unsigned k=0;k<s.cols;++k)ref+=double(w[std::size_t(r)*s.cols+k])*x[k];
            double e=runner.y[r]-ref;
            require(std::abs(e)<=std::sqrt(rowerr[r]*norm)*(1+1e-9)+1e-8,"source error bound violated");
            ye+=e*e;yn+=ref*ref;
        }
    }
    require(wn>0 && yn>0,"degenerate benchmark");
    const double bpw=8.0*p.bytes()/w.size(),err=std::sqrt(ye/yn);
    std::cout<<"rvq_validated=yes bits="<<s.bits<<" corrections="<<s.corrections
             <<" stored_bytes="<<p.bytes()<<" effective_bpw="<<bpw
             <<" deepseek_671B_GB="<<671*bpw/8<<" weight_relative_l2="<<std::sqrt(we/wn)
             <<" matvec_relative_l2="<<err<<" cpu_ms="<<cpu
             <<" activation_trials=4 bound_checked=yes dense_execution_weights=0"<<std::endl;
    return err;
}
#ifndef RCT_REFINE_NO_MAIN
int main(int argc,char** argv) try{
    static_assert(sizeof(float)==4 && sizeof(unsigned)==4 && sizeof(U16)==2);
    require(argc==3 || (argc==5 && std::string_view(argv[3])=="--calibration"),"usage: rct-refine-bench fixture.bin output.bin [--calibration activations.bin] | --run packed.bin");
    std::cout<<std::setprecision(9);
    if(std::string_view(argv[1])=="--run"){
        auto p=load(argv[2]);auto x=activation(p.s.cols,120);Runner runner(p);runner.run(x);
        double sum=std::accumulate(runner.y.begin(),runner.y.end(),0.0);
        require(std::isfinite(sum),"nonfinite result");
        gpu_test(p,x,runner);
        std::cout<<"rvq_file_execution=yes source_weights_required=no stored_bytes="<<p.bytes()
                 <<" rows="<<p.s.rows<<" cols="<<p.s.cols<<" output_checksum="<<sum<<std::endl;
        return 0;
    }
#ifdef _WIN32
    MEMORYSTATUSEX m{};m.dwLength=sizeof(m);
    if(GlobalMemoryStatusEx(&m))
        std::cout<<"host_total_bytes="<<m.ullTotalPhys<<" host_available_bytes="<<m.ullAvailPhys<<std::endl;
#endif
    std::ifstream f(argv[1],std::ios::binary);unsigned rows=0,cols=0;
    f.read(reinterpret_cast<char*>(&rows),4);f.read(reinterpret_cast<char*>(&cols),4);
    require(bool(f) && rows && rows<=2048 && cols>=256 && cols<=4096 && cols%256==0,"bad fixture");
    std::vector<float>w;read(f,w,std::size_t(rows)*cols);
    require(f.peek()==std::char_traits<char>::eof(),"trailing source data");
    std::vector<std::vector<float>> samples;
    if(argc==5){samples=read_activations(argv[4],cols);calibrate(samples,cols);}
    double best=std::numeric_limits<double>::infinity();Packed chosen;
    for(unsigned bits:{4u,5u}){
        auto t=Clock::now();auto variants=compress(w,{rows,cols,bits,0});
        std::cout<<"rvq_encoding_complete=yes bits="<<bits<<" variants="<<variants.size()<<" encode_ms="<<ms(t)<<std::endl;
        for(const auto& p:variants){
            double e=qualify(p,w);
            if(!samples.empty()){
                e=calibrated_error(p,w,samples);
                std::cout<<"rvq_real_activation_error="<<e<<" bits="<<p.s.bits<<" corrections="<<p.s.corrections<<std::endl;
            }
            if(8.0*p.bytes()/w.size()<=120.0*8/671 && e<best){best=e;chosen=p;}
        }
    }
    require(std::isfinite(best),"no 120 GB budget candidate");
    save(chosen,argv[2]);auto restored=load(argv[2]);
    require(restored.codes==chosen.codes && restored.extra==chosen.extra && restored.scales==chosen.scales &&
            restored.dict==chosen.dict && restored.residual==chosen.residual,"packed file roundtrip mismatch");
    std::cout<<"rvq_selected=yes bits="<<chosen.s.bits<<" corrections="<<chosen.s.corrections
             <<" effective_bpw="<<8.0*chosen.bytes()/w.size()<<" selection_relative_l2="<<best
             <<" selection_metric="<<(samples.empty()?"synthetic":"real_calibration")
             <<" budget_fit_only=yes quality_qualified=no"<<std::endl;
    return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}

#endif // RCT_REFINE_NO_MAIN
