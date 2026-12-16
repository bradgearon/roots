#pragma once
// Portable, bounded typed instruction representation. No native pointers on the wire.
#include <charconv>
#include <cstddef>
#include <string>
#include <cstdint>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace roots::memory::assembly {
inline constexpr std::size_t max_instructions=8192;
inline constexpr std::size_t max_request_bytes=128*1024;
enum class opcode : uint32_t { add=1, mul=2, mad=3 };
struct instruction { opcode op; uint32_t x=0,y=0; };
static_assert(sizeof(instruction)==12);
struct affine {
    uint32_t mul=1,add=0;
    uint32_t apply(uint32_t x) const noexcept {return x*mul+add;}
};
inline uint32_t u32(std::string_view token) {
    uint32_t n=0;
    auto p=std::from_chars(token.data(),token.data()+token.size(),n);
    if(token.empty()||p.ec!=std::errc{}||p.ptr!=token.data()+token.size())
        throw std::invalid_argument("invalid u32 operand");
    return n;
}
inline instruction parse(std::string_view token) {
    auto colon=token.find(':');
    if(colon==std::string_view::npos)throw std::invalid_argument("expected op:operand");
    auto op=token.substr(0,colon),args=token.substr(colon+1);
    if(op=="add")return {opcode::add,u32(args),0};
    if(op=="mul")return {opcode::mul,u32(args),0};
    if(op=="mad"){
        auto sep=args.find(':');
        if(sep==std::string_view::npos)throw std::invalid_argument("expected mad:mul:add");
        return {opcode::mad,u32(args.substr(0,sep)),u32(args.substr(sep+1))};
    }
    throw std::invalid_argument("unsupported assembly opcode");
}
// Exact arithmetic in Z/(2^32). Compose in program order; no approximation.
inline affine compile(const std::vector<instruction>& program) {
    if(program.empty()||program.size()>max_instructions)
        throw std::length_error("assembly instruction count must be 1..8192");
    affine out;
    for(const auto& i:program){
        switch(i.op){
        case opcode::add:out.add+=i.x;break;
        case opcode::mul:out.mul*=i.x;out.add*=i.x;break;
        case opcode::mad:out.mul*=i.x;out.add=out.add*i.x+i.y;break;
        default:throw std::invalid_argument("invalid assembly opcode");
        }
    }
    return out;
}
// Wire v1: RFA1 + 32 ASCII session bytes + little-endian u64 ID +
// little-endian u32 count + count * (u32 opcode, u32 x, u32 y).
// Explicit encoding: no padding, native endianness or C++ ABI dependency.
inline constexpr std::string_view wire_magic="RFA1";
inline constexpr std::size_t wire_header=48,wire_instruction=12;
static_assert(wire_header+max_instructions*wire_instruction<=max_request_bytes);
inline bool valid_session(std::string_view s) noexcept {
    return s.size()==32&&s.find_first_not_of("0123456789abcdef")==std::string_view::npos;
}
inline void append_le(std::string& out,uint64_t value,unsigned width) {
    for(unsigned i=0;i<width;++i){out.push_back(static_cast<char>(value&255));value>>=8;}
}
inline uint64_t read_le(std::string_view s,std::size_t& at,unsigned width) {
    if(at>s.size()||width>s.size()-at||width>8)throw std::invalid_argument("truncated binary instruction");
    uint64_t value=0;
    for(unsigned i=0;i<width;++i)value|=uint64_t(static_cast<unsigned char>(s[at++]))<<(i*8);
    return value;
}
struct binary_program {std::string session;uint64_t id;std::vector<instruction> code;};
inline std::string encode(std::string_view session,uint64_t id,const std::vector<instruction>& code) {
    if(!valid_session(session)||!id)throw std::invalid_argument("invalid binary program handle");
    (void)compile(code);
    std::string out(wire_magic);out.reserve(wire_header+code.size()*wire_instruction);
    out.append(session);append_le(out,id,8);append_le(out,code.size(),4);
    for(auto i:code){
        append_le(out,static_cast<uint32_t>(i.op),4);append_le(out,i.x,4);append_le(out,i.y,4);
    }
    return out;
}
inline binary_program decode(std::string_view packet) {
    if(packet.size()<wire_header||packet.size()>max_request_bytes||packet.substr(0,4)!=wire_magic)
        throw std::invalid_argument("invalid binary program header");
    binary_program out{std::string(packet.substr(4,32)),0,{}};
    std::size_t at=36;
    out.id=read_le(packet,at,8);
    auto count=read_le(packet,at,4);
    if(!valid_session(out.session)||!out.id||!count||count>max_instructions||
       packet.size()!=wire_header+count*wire_instruction)
        throw std::invalid_argument("invalid binary program length or handle");
    out.code.reserve(static_cast<std::size_t>(count));
    for(uint64_t i=0;i<count;++i){
        auto op=read_le(packet,at,4);
        if(op<1||op>3)throw std::invalid_argument("invalid binary opcode");
        auto x=static_cast<uint32_t>(read_le(packet,at,4));
        auto y=static_cast<uint32_t>(read_le(packet,at,4));
        out.code.push_back({static_cast<opcode>(op),x,y});
    }
    return out;
}
enum class matrix_route { automatic, tensor, scalar };
struct matrix_shape {
    uint32_t m,n,k;
    void validate() const {
        if(!m||!n||!k||m>16384||n>16384||k>16384||macs()>(uint64_t(1)<<32))
            throw std::invalid_argument("matrix geometry/work limit");
    }
    uint64_t a_bytes() const noexcept {return uint64_t(m)*k*2;}
    uint64_t b_bytes() const noexcept {return uint64_t(k)*n*2;}
    uint64_t c_bytes() const noexcept {return uint64_t(m)*n*4;}
    uint64_t macs() const noexcept {return uint64_t(m)*n*k;}
    bool tensor_aligned() const noexcept {return m%16==0&&n%16==0&&k%16==0;}
};
inline matrix_route parse_route(std::string_view s) {
    if(s=="auto")return matrix_route::automatic;
    if(s=="tensor")return matrix_route::tensor;
    if(s=="scalar")return matrix_route::scalar;
    throw std::invalid_argument("matrix route must be auto, tensor or scalar");
}
}
