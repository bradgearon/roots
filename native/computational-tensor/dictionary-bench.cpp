#include "dictionary-gpu.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>
using Clock=std::chrono::steady_clock;
using V=std::array<float,4>;
using Q=std::array<std::int8_t,4>;
static double ms(Clock::time_point t) {
    return std::chrono::duration<double,std::milli>(Clock::now()-t).count();
}
static unsigned nearest(const Q& q,const std::vector<V>& c) {
    unsigned best=0; float d0=std::numeric_limits<float>::infinity();
    for (unsigned j=0;j<c.size();++j) {
        float d=0; for(unsigned k=0;k<4;++k) {float e=float(q[k])-c[j][k];d+=e*e;}
        if(d<d0){d0=d;best=j;}
    }
    return best;
}
static unsigned code_at(const std::uint8_t* p,unsigned g,unsigned bits) {
    const unsigned i=g*bits/8,s=g*bits%8;
    unsigned v=p[i];
    if(s+bits>8) v|=unsigned(p[i+1])<<8;
    return (v>>s)&((1u<<bits)-1);
}
static void put(std::uint8_t* p,unsigned g,unsigned bits,unsigned code) {
    const unsigned i=g*bits/8,s=g*bits%8,v=code<<s;
    p[i]|=std::uint8_t(v);
    if(s+bits>8) p[i+1]|=std::uint8_t(v>>8);
}
template<class T> static void write(std::ofstream& f,const std::vector<T>& v) {
    f.write(reinterpret_cast<const char*>(v.data()),std::streamsize(v.size()*sizeof(T)));
}
int main(int argc,char** argv) try {
    if(argc!=3) throw std::runtime_error("usage: rct-dictionary-bench fixture.bin archive.bin");
    std::ifstream f(argv[1],std::ios::binary);
    std::uint32_t rows=0,cols=0;
    f.read(reinterpret_cast<char*>(&rows),4); f.read(reinterpret_cast<char*>(&cols),4);
    if(!f || rows<1 || rows>2048 || cols<256 || cols>4096 || cols%256)
        throw std::runtime_error("bad fixture shape");
    const auto n=std::size_t(rows)*cols;
    std::vector<float> w(n);
    f.read(reinterpret_cast<char*>(w.data()),std::streamsize(n*4));
    if(!f || f.peek()!=std::char_traits<char>::eof()) throw std::runtime_error("bad fixture size");
    std::vector<Q> q(n/4);
    std::vector<std::int16_t> exps(n/256);
    std::vector<std::int8_t> x(cols);
    std::mt19937 gen(120);
    for(auto& a:x) a=std::int8_t(int(gen()%256)-128);
    std::vector<double> ref(rows);
    double wn=0,rn=0;
    for(std::size_t block=0;block<exps.size();++block) {
        double m=0;
        for(unsigned k=0;k<256;++k) {
            float v=w[block*256+k];
            if(!std::isfinite(v)) throw std::runtime_error("nonfinite source");
            m=std::max(m,std::abs(double(v)));
        }
        int e=m?std::ilogb(m)-6:0;
        while(m && std::ldexp(m,-e)>127) ++e;
        exps[block]=std::int16_t(e);
        for(unsigned k=0;k<256;++k) {
            auto i=block*256+k;
            q[i/4][i%4]=std::int8_t(std::lround(std::ldexp(double(w[i]),-e)));
            wn+=double(w[i])*w[i];
            ref[i/cols]+=double(w[i])*x[i%cols];
        }
    }
    for(double v:ref) rn+=v*v;
    if(!wn || !rn) throw std::runtime_error("degenerate fixture");
    std::vector<Q> train;
    const unsigned samples=unsigned(std::min<std::size_t>(8192,q.size()));
    for(unsigned i=0;i<samples;++i) train.push_back(q[(std::uint64_t(gen())<<32|gen())%q.size()]);
    for(unsigned bits:{4u,5u,6u}) {
        const auto begin=Clock::now();
        const unsigned k=1u<<bits, groups=cols/4, tiles=cols/256, bytes=64*bits/8;
        std::vector<V> centers(k);
        for(unsigned j=0;j<k;++j) for(unsigned z=0;z<4;++z) centers[j][z]=train[j%samples][z];
        for(unsigned iter=0;iter<16;++iter) {
            std::vector<V> sum(k); std::vector<unsigned> count(k);
            for(const Q& v:train) {
                auto id=nearest(v,centers); ++count[id];
                for(unsigned z=0;z<4;++z) sum[id][z]+=v[z];
            }
            for(unsigned j=0;j<k;++j)
                if(count[j]) for(unsigned z=0;z<4;++z) centers[j][z]=sum[j][z]/count[j];
        }
        std::vector<std::int8_t> dict(k*4);
        for(unsigned j=0;j<k;++j) for(unsigned z=0;z<4;++z) {
            dict[j*4+z]=std::int8_t(std::lround(centers[j][z]));
            centers[j][z]=dict[j*4+z];
        }
        std::vector<std::uint8_t> packed(exps.size()*bytes);
        double we=0;
        for(std::size_t g=0;g<q.size();++g) {
            const auto id=nearest(q[g],centers);
            put(packed.data()+g/64*bytes,unsigned(g%64),bits,id);
            for(unsigned z=0;z<4;++z) {
                auto err=std::ldexp(double(dict[id*4+z]),exps[g/64])-w[g*4+z];
                we+=err*err;
            }
        }
        const double encode_ms=ms(begin);
        std::vector<std::int32_t> lut(std::size_t(groups)*k);
        std::vector<double> y(rows),mag(rows);
        auto run=[&] {
            for(unsigned g=0;g<groups;++g) for(unsigned id=0;id<k;++id) {
                int d=0;for(unsigned z=0;z<4;++z)d+=int(dict[id*4+z])*int(x[g*4+z]);
                lut[g*k+id]=d;
            }
            for(unsigned r=0;r<rows;++r) {
                double sum=0,m=0;
                for(unsigned t=0;t<tiles;++t) {
                    const auto b=std::size_t(r)*tiles+t;
                    int partial=0;
                    for(unsigned g=0;g<64;++g) partial+=lut[(t*64+g)*k+code_at(packed.data()+b*bytes,g,bits)];
                    auto p=std::ldexp(double(partial),exps[b]);sum+=p;m+=std::abs(p);
                }
                y[r]=sum;mag[r]=m;
            }
        };
        run(); auto t0=Clock::now();for(unsigned i=0;i<3;++i)run();const double cpu_ms=ms(t0)/3;
        // Independently reconstruct only individual codewords to prove exact LUT arithmetic.
        for(unsigned r=0;r<std::min(rows,16u);++r) {
            double check=0;
            for(unsigned t=0;t<tiles;++t) {
                const auto b=std::size_t(r)*tiles+t;
                int accum=0;
                for(unsigned g=0;g<64;++g) {
                    auto id=code_at(packed.data()+b*bytes,g,bits);
                    for(unsigned z=0;z<4;++z) accum+=int(dict[id*4+z])*int(x[t*256+g*4+z]);
                }
                check+=std::ldexp(double(accum),exps[b]);
            }
            if(check!=y[r]) throw std::runtime_error("dictionary CPU parity failed");
        }
        double err=0;
        for(unsigned r=0;r<rows;++r) err+=(y[r]-ref[r])*(y[r]-ref[r]);
        const auto stored=16+packed.size()+exps.size()*sizeof(std::int16_t)+dict.size();
        std::cout<<"dict_validated=yes codewords="<<k<<" rows="<<rows<<" cols="<<cols
                 <<" stored_bytes="<<stored<<" effective_bpw="<<8.0*stored/n
                 <<" weight_relative_l2="<<std::sqrt(we/wn)<<" matvec_relative_l2="<<std::sqrt(err/rn)
                 <<" encode_ms="<<encode_ms<<" cpu_matvec_ms="<<cpu_ms<<std::endl;
#ifdef RCT_GPU
        std::vector<float> gy(rows);
        auto gpu=gpu_dictionary(rows,cols,bits,packed.data(),dict.data(),exps.data(),x.data(),gy.data());
        double max_diff=0;
        for(unsigned r=0;r<rows;++r) {
            double d=std::abs(double(gy[r])-y[r]);max_diff=std::max(d,max_diff);
            if(!std::isfinite(gy[r]) || d>1e-5*mag[r]+1e-5) throw std::runtime_error("GPU numerical parity failed");
        }
        std::cout<<"gpu_dict_validated=yes codewords="<<k<<" upload_ms="<<gpu.upload_ms
                 <<" gpu_matvec_ms="<<gpu.matvec_ms<<" useful_GBps="<<stored/gpu.matvec_ms/1e6
                 <<" max_cpu_gpu_abs_diff="<<max_diff<<std::endl;
#endif
        if(bits==5) {
            std::ofstream out(argv[2],std::ios::binary|std::ios::trunc);
            const std::uint32_t header[]={0x31444352,rows,cols,bits};
            out.write(reinterpret_cast<const char*>(header),sizeof(header));
            write(out,dict);write(out,exps);write(out,packed);
            out.close();if(!out) throw std::runtime_error("archive fixture write failed");
        }
    }
    return 0;
} catch(const std::exception& e) {std::cerr<<e.what()<<"\n";return 1;}
