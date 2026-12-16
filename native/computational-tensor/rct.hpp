#pragma once
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>
namespace roots::rct {
using I = std::int64_t;
using U = std::uint64_t;
inline constexpr unsigned block_size=256, abi_version=1;
struct Desc {
    U offset; // uint64 words, not bytes
    std::uint16_t count;
    std::int16_t exponent;
    std::uint8_t bits;
};
struct View {
    Desc d;
    std::span<const U> data;
    unsigned stride() const { return (d.count+63u)/64u; }
    U plane(unsigned p,unsigned w) const { return data[p*stride()+w]; }
};
inline View view(Desc d,std::span<const U> data) {
    if (!d.count || d.count>block_size || d.bits<2 || d.bits>64 ||
        d.exponent < -512 || d.exponent>512) throw std::runtime_error("invalid RCT block");
    const auto n=std::size_t(d.bits)*((d.count+63u)/64u);
    if (d.offset>data.size() || n>data.size()-std::size_t(d.offset))
        throw std::runtime_error("RCT payload out of range");
    return {d,data.subspan(std::size_t(d.offset),n)};
}
struct Block {
    Desc d{};
    std::vector<U> data;
    View get() const { return view(d,data); }
};
inline unsigned width(I v) {
    for (unsigned b=2;b<64;++b) {
        const I s=I(1)<<(b-1);
        if (v>=-s && v<s) return b;
    }
    return 64;
}
inline Block pack(std::span<const I> x,int exponent,unsigned bits) {
    if (x.empty() || x.size()>block_size || bits<2 || bits>64 ||
        exponent < -512 || exponent>512) throw std::runtime_error("invalid packing request");
    const unsigned s=unsigned((x.size()+63)/64);
    Block b{{0,std::uint16_t(x.size()),std::int16_t(exponent),std::uint8_t(bits)},
            std::vector<U>(s*bits)};
    for (unsigned i=0;i<x.size();++i) {
        if (width(x[i])>bits) throw std::runtime_error("packing overflow");
        const U v=static_cast<U>(x[i]);
        for (unsigned p=0;p<bits;++p)
            b.data[p*s+i/64] |= ((v>>(bits-1-p))&1u)<<(i%64);
    }
    return b;
}
inline I at(View v,unsigned i,unsigned prefix=0) {
    const unsigned p=prefix?prefix:v.d.bits;
    if (i>=v.d.count || !p || p>v.d.bits) throw std::runtime_error("RCT index");
    U q=0;
    for (unsigned j=0;j<p;++j) q=(q<<1)|((v.plane(j,i/64)>>(i%64))&1u);
    if (p<64 && (q&(U(1)<<(p-1)))) q|=(~U(0)<<p);
    return std::bit_cast<I>(q);
}
inline Block quantize(std::span<const float> x,unsigned bits) {
    if (x.empty() || x.size()>block_size || bits<2 || bits>8)
        throw std::runtime_error("invalid weight block");
    double m=0;
    for (float v:x) {
        if (!std::isfinite(v)) throw std::runtime_error("non-finite weight");
        m=std::max(m,std::abs(double(v)));
    }
    const I limit=(I(1)<<(bits-1))-1;
    int e=m?std::ilogb(m)-int(bits-2):0;
    while (m && std::ldexp(m,-e)>double(limit)) ++e;
    std::vector<I> q;
    q.reserve(x.size());
    for (float v:x) q.push_back(I(std::round(std::ldexp(double(v),-e))));
    return pack(q,e,bits);
}
inline I coefficient(unsigned p,unsigned bits) {
    const I v=I(1)<<(bits-1-p);
    return p?v:-v;
}
// Exact dot of signed MSB prefix and signed packed activation. Mask tail.
inline I dot(View w,View x,unsigned p) {
    if (p<2 || p>w.d.bits || w.d.bits>8 || x.d.bits>8 || w.d.count!=x.d.count)
        throw std::runtime_error("unsupported RCT dot");
    I total=0;
    for (unsigned a=0;a<p;++a)
        for (unsigned b=0;b<x.d.bits;++b) {
            unsigned count=0;
            for (unsigned k=0;k<w.stride();++k) {
                U mask=~U(0);
                if (k+1==w.stride() && w.d.count%64) mask=(U(1)<<(w.d.count%64))-1;
                count+=std::popcount(w.plane(a,k)&x.plane(b,k)&mask);
            }
            total+=coefficient(a,p)*coefficient(b,x.d.bits)*I(count);
        }
    return total;
}
inline I add(I a,I b) {
    if ((b>0 && a>std::numeric_limits<I>::max()-b) ||
        (b<0 && a<std::numeric_limits<I>::min()-b))
        throw std::overflow_error("RCT accumulator overflow");
    return a+b;
}
inline I align(I v,unsigned shift) {
    if (!v || !shift) return v;
    if (shift>=63) throw std::overflow_error("RCT exponent alignment requires wider accumulator");
    const I factor=I(1)<<shift;
    if (v>std::numeric_limits<I>::max()/factor || v<std::numeric_limits<I>::min()/factor)
        throw std::overflow_error("RCT alignment overflow");
    return v*factor;
}
inline void relu(Block& b) {
    const auto s=b.get().stride();
    for (unsigned w=0;w<s;++w) {
        const U keep=~b.data[w];
        for (unsigned p=0;p<b.d.bits;++p) b.data[p*s+w]&=keep;
    }
}
struct Model {
    std::size_t rows,cols;
    std::span<const Desc> descriptors;
    std::span<const U> payload;
};
struct Row {
    Block value; // exact result relative to encoded prefix
    double weight_error_bound; // absolute error vs original binary32 weights
};
// Fixed K tiles, signed int8 input. Checked exact dyadic accumulation.
inline std::vector<Row> execute(Model m,std::span<const I> input,unsigned prefix,bool apply_relu) {
    if (!m.rows || !m.cols || input.size()!=m.cols || prefix<2 || prefix>8)
        throw std::runtime_error("invalid model or input dimensions");
    const auto tiles=(m.cols-1)/block_size+1;
    if (m.rows>m.descriptors.size()/tiles || m.rows*tiles!=m.descriptors.size())
        throw std::runtime_error("invalid descriptor count");
    std::vector<Block> x;
    std::vector<unsigned> l1;
    for (std::size_t k=0;k<m.cols;) {
        const auto n=std::min<std::size_t>(block_size,m.cols-k);
        auto a=input.subspan(k,n);
        x.push_back(pack(a,0,8));
        unsigned l=0;
        for (I v:a) l+=unsigned(v<0?-v:v);
        l1.push_back(l); k+=n;
    }
    std::vector<Row> out;
    out.reserve(m.rows);
    for (std::size_t r=0;r<m.rows;++r) {
        int e=1024;
        for (std::size_t t=0;t<tiles;++t) {
            const auto d=m.descriptors[r*tiles+t];
            if (d.count!=x[t].d.count || d.bits<prefix || d.bits>8 ||
                d.exponent < -155 || d.exponent>128)
                throw std::runtime_error("invalid compiled weight descriptor");
            e=std::min(e,int(d.exponent)+int(d.bits)-int(prefix));
        }
        I sum=0;
        double bound=0;
        for (std::size_t t=0;t<tiles;++t) {
            const auto w=view(m.descriptors[r*tiles+t],m.payload);
            const int shift=int(w.d.bits)-int(prefix);
            sum=add(sum,align(dot(w,x[t].get(),prefix),unsigned(int(w.d.exponent)+shift-e)));
            // Half-step quantization plus maximum dropped unsigned low bits.
            // This term is exactly dyadic in binary64 for float32 weights/int8 x.
            const double term=std::ldexp(double(l1[t])*(std::ldexp(1.0,shift)-0.5),w.d.exponent);
            if (term) bound=std::nextafter(bound+term,std::numeric_limits<double>::infinity());
        }
        auto b=pack(std::span<const I>(&sum,1),e,width(sum));
        if (apply_relu) relu(b);
        out.push_back({std::move(b),bound});
    }
    return out;
}
} // namespace roots::rct
