#pragma once
#include <cstdint>
#include <vector>
#include <ostream>
#include <string>
#include "container-assembly.h"

namespace roots::memory::container_assembly {
// Direct x86-64 lowering of bounded unsigned affine loops.
// The assembler only packages these bytes in the normal executable text
// section. No writable/executable pages, JIT, raw caller-supplied code,
// stack mutation or nonvolatile register use.
inline std::vector<uint8_t> x64_affine_bytes(a::affine f,bool windows){
    std::vector<uint8_t> code{0xf3,0x0f,0x1e,0xfa}; // ENDBR64 (also a NOP on older x64)
    auto emit=[&](std::initializer_list<uint8_t> v){code.insert(code.end(),v);};
    auto imm=[&](uint32_t v){for(unsigned i=0;i<4;++i)code.push_back(static_cast<uint8_t>(v>>(i*8)));};
    // Windows: RCX=data, RDX=count. SysV: RDI=data, RSI=count.
    emit({0x48,0x85,static_cast<uint8_t>(windows?0xd2:0xf6),0x74,0});
    const auto skip=code.size()-1,loop=code.size();
    emit({0x8b,static_cast<uint8_t>(windows?0x01:0x07)});
    if(f.mul!=1){emit({0x69,0xc0});imm(f.mul);}
    if(f.add){emit({0x05});imm(f.add);}
    emit({0x89,static_cast<uint8_t>(windows?0x01:0x07)});
    emit({0x48,0x83,static_cast<uint8_t>(windows?0xc1:0xc7),4});
    emit({0x48,0xff,static_cast<uint8_t>(windows?0xca:0xce),0x75,0});
    const auto back=code.size()-1,ret=code.size();
    code[skip]=static_cast<uint8_t>(ret-(skip+1));
    code[back]=static_cast<uint8_t>(static_cast<int>(loop)-static_cast<int>(back+1));
    emit({0xc3});
    return code;
}
inline void write_x64_code(std::ostream& out,const std::string& name,const std::vector<uint8_t>& code,bool windows){
    if(windows)out<<"ALIGN 16\nPUBLIC "<<name<<"\n"<<name<<" PROC\n";
    else out<<".p2align 4\n.globl "<<name<<"\n.hidden "<<name<<"\n.type "<<name<<", @function\n"<<name<<":\n";
    // MASM limits both expression complexity and source line length. Emit
    // consecutive short byte directives; no padding between chunks.
    constexpr size_t bytes_per_line=16;
    for(size_t i=0;i<code.size();++i){
        if(i%bytes_per_line==0)out<<(windows?"DB ":".byte ");
        else out<<',';
        out<<static_cast<unsigned>(code[i]);
        if(i%bytes_per_line==bytes_per_line-1||i+1==code.size())out<<'\n';
    }
    if(windows)out<<name<<" ENDP\n";
    else out<<".size "<<name<<", .-"<<name<<"\n";
}
inline void write_x64_affine(std::ostream& out,const std::string& name,a::affine f,bool windows){
    write_x64_code(out,name,x64_affine_bytes(f,windows),windows);
}
// AVX2 affine / unsigned sum / fused affine+sum. Every function returns u64
// (zero for affine-only). Only volatile GPRs and XMM/YMM0..5 are used.
// Widen BOTH halves before accumulating, preserving exact unsigned u32 sum.
// Unaligned vector accesses are allowed; the bounded scalar tail never overreads.
inline std::vector<uint8_t> x64_avx2_bytes(a::affine f,bool windows,bool write,bool reduce){
    std::vector<uint8_t> code{0xf3,0x0f,0x1e,0xfa};
    auto emit=[&](std::initializer_list<uint8_t> v){code.insert(code.end(),v);};
    auto imm=[&](uint32_t v){for(unsigned i=0;i<4;++i)code.push_back(static_cast<uint8_t>(v>>(8*i)));};
    auto branch=[&](uint8_t cc){emit({0x0f,cc});auto p=code.size();imm(0);return p;};
    auto patch=[&](size_t p,size_t target){
        auto d=static_cast<uint32_t>(static_cast<int64_t>(target)-static_cast<int64_t>(p+4));
        for(unsigned i=0;i<4;++i)code[p+i]=static_cast<uint8_t>(d>>(i*8));
    };
    emit({0x49,0x89,static_cast<uint8_t>(windows?0xca:0xfa),
          0x49,0x89,static_cast<uint8_t>(windows?0xd3:0xf3)});
    if(write&&f.mul!=1){emit({0xb8});imm(f.mul);emit({0xc5,0xf9,0x6e,0xc8,0xc4,0xe2,0x7d,0x58,0xc9});}
    if(write&&f.add){emit({0xb8});imm(f.add);emit({0xc5,0xf9,0x6e,0xd0,0xc4,0xe2,0x7d,0x58,0xd2});}
    if(reduce)emit({0xc5,0xe5,0xef,0xdb,0xc5,0xdd,0xef,0xe4});
    emit({0x49,0x83,0xfb,8});auto short_input=branch(0x82);
    const auto loop=code.size();
    emit({0xc4,0xc1,0x7e,0x6f,0x02});
    if(write&&f.mul!=1)emit({0xc4,0xe2,0x7d,0x40,0xc1});
    if(write&&f.add)emit({0xc5,0xfd,0xfe,0xc2});
    if(write)emit({0xc4,0xc1,0x7e,0x7f,0x02});
    if(reduce)emit({0xc4,0xe2,0x7d,0x35,0xe8,0xc4,0xe3,0x7d,0x39,0xc0,1,
                    0xc4,0xe2,0x7d,0x35,0xc0,0xc5,0xe5,0xd4,0xdd,0xc5,0xdd,0xd4,0xe0});
    emit({0x49,0x83,0xc2,32,0x49,0x83,0xeb,8,0x49,0x83,0xfb,8});
    patch(branch(0x83),loop);
    patch(short_input,code.size());
    if(reduce)emit({0xc5,0xe5,0xd4,0xdc,0xc4,0xe3,0x7d,0x39,0xdc,1,
                    0xc5,0xe1,0xd4,0xdc,0xc5,0xd9,0x73,0xdb,8,0xc5,0xe1,0xd4,0xdc,
                    0xc4,0xe1,0xf9,0x7e,0xd8});
    else emit({0x31,0xc0});
    emit({0xc5,0xf8,0x77,0x4d,0x85,0xdb});auto done=branch(0x84);
    const auto tail=code.size();emit({0x45,0x8b,0x02});
    if(write&&f.mul!=1){emit({0x45,0x69,0xc0});imm(f.mul);}
    if(write&&f.add){emit({0x41,0x81,0xc0});imm(f.add);}
    if(write)emit({0x45,0x89,0x02});
    if(reduce)emit({0x4c,0x01,0xc0});
    emit({0x49,0x83,0xc2,4,0x49,0xff,0xcb});patch(branch(0x85),tail);
    patch(done,code.size());emit({0xc3});
    return code;
}
}
