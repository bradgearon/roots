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
inline void write_x64_affine(std::ostream& out,const std::string& name,a::affine f,bool windows){
    const auto code=x64_affine_bytes(f,windows);
    if(windows)out<<"ALIGN 16\nPUBLIC "<<name<<"\n"<<name<<" PROC\nDB ";
    else out<<".p2align 4\n.globl "<<name<<"\n.hidden "<<name<<"\n.type "<<name<<", @function\n"<<name<<":\n.byte ";
    for(size_t i=0;i<code.size();++i){if(i)out<<',';out<<static_cast<unsigned>(code[i]);}
    if(windows)out<<"\n"<<name<<" ENDP\n";
    else out<<"\n.size "<<name<<", .-"<<name<<"\n";
}
}
