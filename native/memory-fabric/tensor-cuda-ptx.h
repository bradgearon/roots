#pragma once
// Trusted PTX templates. Program data never becomes arbitrary device code.
#include "tensor-assembly.h"
#include <iomanip>
#include <sstream>
namespace roots::memory::compute::tensor::cuda_detail {
inline uint32_t opcode(op o) {
    switch(o){
    case op::copy:return 0;case op::fill:return 1;case op::add:return 2;
    case op::sub:return 3;case op::mul:return 4;case op::div:return 5;
    case op::scale:return 6;case op::exp:return 7;case op::log:return 8;
    case op::rsqrt:return 9;case op::relu:return 10;case op::sum:return 11;case op::sum_parallel:return 12;case op::matmul:return 13;
    case op::silu:return 18;case op::rmsnorm:return 19;case op::softmax:return 20;
    case op::rope:return 21;case op::dequant_q4_k:return 22;case op::matmul_q4_k:return 23;
    case op::matmul_f32:return 24;case op::matmul_f32_t:return 25;
    case op::matmul_quantized:return 26;case op::dequant_quantized:return 27;
    case op::gelu:return 28;case op::tanh:return 29;case op::rope_split:return 30;case op::sin:return 31;case op::kv_store:return 32;case op::attention_window:return 33;case op::argmax_token:return 34;case op::token_gather:return 35;case op::window_pack:return 36;case op::matmul_f16_weight:return 37;case op::transpose_f32:return 38;case op::channel_store:return 39;case op::predictor_sample:return 40;
    }
    throw std::invalid_argument("unsupported CUDA tensor opcode");
}
struct encoded {uint32_t code,bits;};
static_assert(sizeof(encoded)==8);
inline encoded encode(const instruction& i){
    uint32_t bits;std::memcpy(&bits,&i.imm,4);return {opcode(i.code),bits};
}
inline constexpr const char* preamble=R"PTX(
.version 7.0
.target sm_52
.address_size 64
.visible .entry pointwise(
    .param .u64 dst,.param .u64 srca,.param .u64 srcb,
    .param .u32 n,.param .u64 code,.param .u32 count
){
    .reg .pred %p<8>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<8>;
    ld.param.u64 %rd0,[dst];
    ld.param.u64 %rd1,[srca];
    ld.param.u64 %rd2,[srcb];
    ld.param.u32 %r0,[n];
    ld.param.u64 %rd3,[code];
    ld.param.u32 %r1,[count];
    mov.u32 %r2,%tid.x;
    mov.u32 %r3,%ctaid.x;
    mov.u32 %r4,%ntid.x;
    mov.u32 %r5,%nctaid.x;
    mad.lo.u32 %r6,%r3,%r4,%r2;
    mul.lo.u32 %r7,%r5,%r4;
ITEM:
    setp.ge.u32 %p0,%r6,%r0;
    @%p0 bra FINISH;
    mul.wide.u32 %rd4,%r6,4;
    add.u64 %rd5,%rd0,%rd4;
    mov.b32 %f0,0;
    mov.b32 %f1,0;
    setp.eq.u64 %p1,%rd1,0;
    @%p1 bra NO_A;
    add.u64 %rd6,%rd1,%rd4;
    ld.global.b32 %f0,[%rd6];
NO_A:
    setp.eq.u64 %p2,%rd2,0;
    @%p2 bra NO_B;
    add.u64 %rd7,%rd2,%rd4;
    ld.global.b32 %f1,[%rd7];
NO_B:
)PTX";
inline constexpr const char* footer=R"PTX(
    st.global.b32 [%rd5],%f0;
    add.u32 %r6,%r6,%r7;
    bra ITEM;
FINISH:
    ret;
}
)PTX";
// F32 arithmetic preserves rounding boundaries. Transcendentals use PTX
// approximations (not bitwise host libm parity); no FTZ or implicit FMA.
inline const char* body(uint32_t o){
    switch(o){
    case 0:return "    // copy\n";
    case 1:return "    mov.f32 %f0,%f2;\n";
    case 2:return "    add.rn.f32 %f0,%f0,%f1;\n";
    case 3:return "    sub.rn.f32 %f0,%f0,%f1;\n";
    case 4:return "    mul.rn.f32 %f0,%f0,%f1;\n";
    case 5:return "    div.rn.f32 %f0,%f0,%f1;\n";
    case 6:return "    mul.rn.f32 %f0,%f0,%f2;\n";
    case 7:return "    mul.rn.f32 %f0,%f0,0f3fb8aa3b;\n    ex2.approx.f32 %f0,%f0;\n";
    case 8:return "    lg2.approx.f32 %f0,%f0;\n    mul.rn.f32 %f0,%f0,0f3f317218;\n";
    case 9:return "    sqrt.rn.f32 %f0,%f0;\n    div.rn.f32 %f0,0f3f800000,%f0;\n";
    case 10:return "    setp.lt.f32 %p3,%f0,0f00000000;\n    @%p3 mov.f32 %f0,0f00000000;\n";
    case 14:return "    add.rn.f32 %f0,%f0,%f0;\n";
    case 15:return "    sub.rn.f32 %f0,%f0,%f0;\n";
    case 16:return "    mul.rn.f32 %f0,%f0,%f0;\n";
    case 17:return "    div.rn.f32 %f0,%f0,%f0;\n";
    case 18:return "    neg.f32 %f3,%f0;\n    mul.rn.f32 %f3,%f3,0f3fb8aa3b;\n    ex2.approx.f32 %f3,%f3;\n    add.rn.f32 %f3,%f3,0f3f800000;\n    div.rn.f32 %f0,%f0,%f3;\n";
    case 28:return "    mul.rn.f32 %f3,%f0,%f0;\n    mul.rn.f32 %f3,%f3,0f3d372713;\n    add.rn.f32 %f3,%f3,0f3f800000;\n    mul.rn.f32 %f3,%f3,%f0;\n    mul.rn.f32 %f3,%f3,0f3f4c422a;\n    abs.f32 %f4,%f3;\n    mul.rn.f32 %f4,%f4,0fc038aa3b;\n    ex2.approx.f32 %f4,%f4;\n    sub.rn.f32 %f5,0f3f800000,%f4;\n    add.rn.f32 %f4,0f3f800000,%f4;\n    div.rn.f32 %f5,%f5,%f4;\n    setp.lt.f32 %p3,%f3,0f00000000;\n    @%p3 neg.f32 %f5,%f5;\n    add.rn.f32 %f5,%f5,0f3f800000;\n    mul.rn.f32 %f0,%f0,0f3f000000;\n    mul.rn.f32 %f0,%f0,%f5;\n";
    case 29:return "    mov.f32 %f3,%f0;\n    abs.f32 %f4,%f3;\n    mul.rn.f32 %f4,%f4,0fc038aa3b;\n    ex2.approx.f32 %f4,%f4;\n    sub.rn.f32 %f5,0f3f800000,%f4;\n    add.rn.f32 %f4,0f3f800000,%f4;\n    div.rn.f32 %f5,%f5,%f4;\n    setp.lt.f32 %p3,%f3,0f00000000;\n    @%p3 neg.f32 %f5,%f5;\n    mov.f32 %f0,%f5;\n";
    case 31:return "    sin.approx.f32 %f0,%f0;\n";
    default:throw std::invalid_argument("not CUDA pointwise");
    }
}
inline std::string interpreter_ptx(){
    std::ostringstream s;s<<preamble<<R"PTX(
    mov.u32 %r8,0;
NEXT:
    setp.ge.u32 %p4,%r8,%r1;
    @%p4 bra STORE;
    mul.wide.u32 %rd8,%r8,8;
    add.u64 %rd9,%rd3,%rd8;
    ld.global.u32 %r9,[%rd9];
    ld.global.b32 %f2,[%rd9+4];
)PTX";
    for(uint32_t o=0;o<32;++o)if(o<11||(o>=14&&o<=18)||o==28||o==29||o==31)s<<"    setp.eq.u32 %p5,%r9,"<<o<<";\n    @%p5 bra OP"<<o<<";\n";
    s<<"    trap;\n";
    for(uint32_t o=0;o<32;++o)if(o<11||(o>=14&&o<=18)||o==28||o==29||o==31)s<<"OP"<<o<<":\n"<<body(o)<<"    bra ADVANCE;\n";
    s<<"ADVANCE:\n    add.u32 %r8,%r8,1;\n    bra NEXT;\nSTORE:\n"<<footer;
    s<<R"PTX(
.visible .entry sum_ordered(.param .u64 dst,.param .u64 src,.param .u32 n){
    .reg .pred %p;
    .reg .b32 %r<3>;
    .reg .b64 %rd<5>;
    .reg .f32 %f<2>;
    ld.param.u64 %rd0,[dst];
    ld.param.u64 %rd1,[src];
    ld.param.u32 %r0,[n];
    mov.u32 %r1,0;
    mov.f32 %f0,0f00000000;
SUM_LOOP:
    setp.ge.u32 %p,%r1,%r0;
    @%p bra SUM_DONE;
    mul.wide.u32 %rd2,%r1,4;
    add.u64 %rd3,%rd1,%rd2;
    ld.global.f32 %f1,[%rd3];
    add.rn.f32 %f0,%f0,%f1;
    add.u32 %r1,%r1,1;
    bra SUM_LOOP;
SUM_DONE:
    st.global.f32 [%rd0],%f0;
    ret;
}
)PTX";
    s<<R"PTX(
.visible .entry sum_tree(.param .u64 dst,.param .u64 src,.param .u32 n){
    .reg .pred %p<3>;
    .reg .b32 %r<12>;
    .reg .b64 %d<12>;
    .reg .f32 %f<3>;
    .shared .align 4 .b8 scratch[1024];
    ld.param.u64 %d0,[dst];
    ld.param.u64 %d1,[src];
    ld.param.u32 %r0,[n];
    mov.u32 %r1,%tid.x;
    mov.u32 %r2,%ctaid.x;
    mov.u32 %r3,%nctaid.x;
    mad.lo.u32 %r4,%r2,256,%r1;
    mul.lo.u32 %r5,%r3,256;
    mov.f32 %f0,0f00000000;
TREE_LOOP:
    setp.ge.u32 %p0,%r4,%r0;
    @%p0 bra TREE_STORE;
    mul.wide.u32 %d2,%r4,4;
    add.u64 %d3,%d1,%d2;
    ld.global.f32 %f1,[%d3];
    add.rn.f32 %f0,%f0,%f1;
    add.u32 %r4,%r4,%r5;
    bra TREE_LOOP;
TREE_STORE:
    mov.u64 %d4,scratch;
    mul.wide.u32 %d5,%r1,4;
    add.u64 %d6,%d4,%d5;
    st.shared.f32 [%d6],%f0;
    bar.sync 0;
    mov.u32 %r6,128;
TREE_REDUCE:
    setp.ge.u32 %p1,%r1,%r6;
    @%p1 bra TREE_SYNC;
    add.u32 %r7,%r1,%r6;
    mul.wide.u32 %d7,%r7,4;
    add.u64 %d8,%d4,%d7;
    ld.shared.f32 %f0,[%d6];
    ld.shared.f32 %f1,[%d8];
    add.rn.f32 %f0,%f0,%f1;
    st.shared.f32 [%d6],%f0;
TREE_SYNC:
    bar.sync 0;
    shr.u32 %r6,%r6,1;
    setp.ne.u32 %p2,%r6,0;
    @%p2 bra TREE_REDUCE;
    setp.ne.u32 %p0,%r1,0;
    @%p0 bra TREE_END;
    ld.shared.f32 %f0,[%d6];
    mul.wide.u32 %d9,%r2,4;
    add.u64 %d10,%d0,%d9;
    st.global.f32 [%d10],%f0;
TREE_END:
    ret;
}
)PTX";return s.str();
}
inline std::string compiled_ptx(const std::vector<encoded>& code,size_t first,size_t count){
    std::ostringstream s;s<<preamble;
    for(size_t k=first;k<first+count;++k){
        const auto i=code.at(k);
        if(i.code==1||i.code==6)
            s<<"    mov.b32 %f2,0x"<<std::hex<<std::setw(8)<<std::setfill('0')<<i.bits<<std::dec<<";\n";
        s<<body(i.code);
    }
    s<<footer;return s.str();
}
}
