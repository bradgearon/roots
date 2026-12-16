#include "rct.hpp"
#include <charconv>
#include <fstream>
#include <iostream>
#include <string_view>
using namespace roots::rct;
int main(int argc,char** argv) try {
    if (argc!=4) throw std::runtime_error("usage: rct-pack matrix.txt packed.h bits");
    unsigned bits{};
    const std::string_view s(argv[3]);
    const auto c=std::from_chars(s.data(),s.data()+s.size(),bits);
    if (c.ec!=std::errc{} || c.ptr!=s.data()+s.size() || bits<2 || bits>8)
        throw std::runtime_error("bits must be 2..8");
    std::ifstream in(argv[1]);
    std::size_t rows{},cols{};
    if (!(in>>rows>>cols) || !rows || !cols || rows>100000000/cols)
        throw std::runtime_error("invalid matrix dimensions (reference limit 100M weights)");
    std::vector<Desc> ds;
    std::vector<U> words;
    for (std::size_t r=0;r<rows;++r)
        for (std::size_t k=0;k<cols;) {
            const auto n=std::min<std::size_t>(block_size,cols-k);
            std::vector<float> src(n);
            for (auto& v:src) if (!(in>>v)) throw std::runtime_error("incomplete matrix");
            auto b=quantize(src,bits);
            b.d.offset=words.size(); ds.push_back(b.d);
            words.insert(words.end(),b.data.begin(),b.data.end());
            k+=n;
        }
    in>>std::ws;
    if (!in.eof()) throw std::runtime_error("unexpected trailing matrix data");
    std::ofstream out(argv[2],std::ios::trunc);
    out<<"#pragma once\n#include \"rct.hpp\"\nnamespace compiled_rct {\n"
       <<"static_assert(roots::rct::abi_version == 1);\n"
       <<"inline constexpr roots::rct::Desc descriptors[] = {\n";
    for (auto d:ds) out<<"{"<<d.offset<<"ULL,"<<d.count<<","<<d.exponent<<","<<unsigned(d.bits)<<"},\n";
    out<<"};\ninline constexpr roots::rct::U payload[] = {\n";
    for (auto w:words) out<<w<<"ULL,\n";
    out<<"};\ninline const roots::rct::Model model{"<<rows<<","<<cols<<",descriptors,payload};\n"
       <<"inline constexpr unsigned bits="<<bits<<";\n}\n";
    out.close();
    if (!out) throw std::runtime_error("failed to write AOT header");
    std::cout<<"compiled=yes format=RCT-AOT1 rows="<<rows<<" cols="<<cols
             <<" planes="<<bits<<" payload_bytes="<<words.size()*sizeof(U)
             <<" descriptor_bytes="<<ds.size()*sizeof(Desc)<<"\n";
    return 0;
} catch(const std::exception& e) { std::cerr<<e.what()<<"\n"; return 1; }
