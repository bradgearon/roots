#pragma once
#include "tensor-transformer-ptx.h"
namespace roots::memory::compute::tensor::cuda_detail {
inline std::string embedding_gather_ptx(int type,dtype dt){
    std::ostringstream s;
    s<<R"PTX(
.version 7.0
.target sm_53
.address_size 64
.visible .entry gather_rows(.param .u64 row,.param .u64 descriptors){
.reg .pred %p<5>;
.reg .b32 %r<32>;
.reg .b64 %rd<16>;
.reg .b16 %h<2>;
.reg .f32 %f<12>;
ld.param.u64 %rd1,[row];
ld.param.u64 %rd8,[descriptors];
mov.u32 %r0,%ctaid.y;
mul.wide.u32 %rd9,%r0,24;
add.u64 %rd8,%rd8,%rd9;
ld.global.u64 %rd0,[%rd8];
ld.global.u32 %r1,[%rd8+8];
ld.global.u32 %r2,[%rd8+12];
ld.global.f32 %f7,[%rd8+16];
mov.u32 %r3,%ctaid.x;
mov.u32 %r4,%tid.x;
mad.lo.u32 %r3,%r3,256,%r4;
setp.ge.u32 %p0,%r3,%r2;
@%p0 bra DONE;
add.u32 %r4,%r1,%r3;
mul.wide.u32 %rd10,%r3,4;
add.u64 %rd10,%rd0,%rd10;
)PTX";
    if(is_quantized(dt)){
        auto fmt=format_of(dt);
        s<<"shr.u32 %r5,%r4,"<<(fmt.values==32?5:8)<<";\n"
         <<"and.b32 %r8,%r4,"<<fmt.values-1<<";\n"
         <<"mul.wide.u32 %rd4,%r5,"<<fmt.bytes<<";\nadd.u64 %rd4,%rd1,%rd4;\n"<<packed_decoder(dt);
    }else if(type==0)s<<"mul.wide.u32 %rd4,%r4,4;\nadd.u64 %rd4,%rd1,%rd4;\nld.global.f32 %f2,[%rd4];\n";
    else if(type==1||type==30){
        s<<"mul.wide.u32 %rd4,%r4,2;\nadd.u64 %rd4,%rd1,%rd4;\nld.global.b16 %h0,[%rd4];\n";
        if(type==1)s<<"cvt.f32.f16 %f2,%h0;\n";
        else s<<"cvt.u32.u16 %r5,%h0;\nshl.b32 %r5,%r5,16;\nmov.b32 %f2,%r5;\n";
    }else throw std::invalid_argument("embedding format");
    s<<R"PTX(
mul.rn.f32 %f2,%f2,%f7;
st.global.f32 [%rd10],%f2;
DONE:
ret;
}
)PTX";return s.str();
}
// Greedy argmax, one block per logit slice then one final block. Retains
// first token on ties and propagates a flag for every nonfinite input.
inline constexpr const char* greedy_ptx=R"PTX(
.version 7.0
.target sm_53
.address_size 64
.visible .entry greedy_parts(.param .u64 desc,.param .u64 results){
.reg .pred %p<10>;
.reg .b32 %r<16>;
.reg .b64 %d<12>;
.reg .f32 %f<8>;
.shared .align 4 .b8 sm[3072];
ld.param.u64 %d0,[desc];
ld.param.u64 %d1,[results];
mov.u32 %r0,%ctaid.x;
mov.u32 %r1,%tid.x;
mul.wide.u32 %d2,%r0,16;
add.u64 %d0,%d0,%d2;
add.u64 %d1,%d1,%d2;
ld.global.u64 %d3,[%d0];
ld.global.u32 %r2,[%d0+8];
ld.global.u32 %r3,[%d0+12];
mov.f32 %f0,0fff800000;
mov.u32 %r4,0xffffffff;
mov.u32 %r5,0;
mov.u32 %r6,%r1;
LOOP:
setp.ge.u32 %p0,%r6,%r2;
@%p0 bra STORE;
mul.wide.u32 %d4,%r6,4;
add.u64 %d4,%d3,%d4;
ld.global.f32 %f1,[%d4];
testp.finite.f32 %p1,%f1;
@!%p1 mov.u32 %r5,1;
@!%p1 bra NEXT;
add.u32 %r7,%r3,%r6;
setp.gt.f32 %p2,%f1,%f0;
setp.eq.f32 %p3,%f1,%f0;
setp.lt.u32 %p4,%r7,%r4;
and.pred %p3,%p3,%p4;
or.pred %p2,%p2,%p3;
@%p2 mov.f32 %f0,%f1;
@%p2 mov.u32 %r4,%r7;
NEXT:
add.u32 %r6,%r6,256;
bra LOOP;
STORE:
mov.u64 %d5,sm;
mul.wide.u32 %d6,%r1,12;
add.u64 %d6,%d5,%d6;
st.shared.f32 [%d6],%f0;
st.shared.u32 [%d6+4],%r4;
st.shared.u32 [%d6+8],%r5;
bar.sync 0;
mov.u32 %r8,128;
RED:
setp.ge.u32 %p0,%r1,%r8;
@%p0 bra SYNC;
add.u32 %r9,%r1,%r8;
mul.wide.u32 %d7,%r9,12;
add.u64 %d7,%d5,%d7;
ld.shared.f32 %f1,[%d7];
ld.shared.u32 %r7,[%d7+4];
ld.shared.u32 %r10,[%d7+8];
or.b32 %r5,%r5,%r10;
setp.gt.f32 %p2,%f1,%f0;
setp.eq.f32 %p3,%f1,%f0;
setp.lt.u32 %p4,%r7,%r4;
and.pred %p3,%p3,%p4;
or.pred %p2,%p2,%p3;
@%p2 mov.f32 %f0,%f1;
@%p2 mov.u32 %r4,%r7;
st.shared.f32 [%d6],%f0;
st.shared.u32 [%d6+4],%r4;
st.shared.u32 [%d6+8],%r5;
SYNC:
bar.sync 0;
shr.u32 %r8,%r8,1;
setp.ne.u32 %p0,%r8,0;
@%p0 bra RED;
setp.ne.u32 %p0,%r1,0;
@%p0 bra DONE;
st.global.f32 [%d1],%f0;
st.global.u32 [%d1+4],%r4;
st.global.u32 [%d1+8],%r5;
DONE:
ret;
}
.visible .entry greedy_finish(.param .u64 parts,.param .u64 result,.param .u32 count){
.reg .pred %p<6>;
.reg .b32 %r<8>;
.reg .b64 %d<6>;
.reg .f32 %f<4>;
ld.param.u64 %d0,[parts];
ld.param.u64 %d1,[result];
ld.param.u32 %r0,[count];
mov.u32 %r1,0;
mov.u32 %r2,0xffffffff;
mov.u32 %r3,0;
mov.f32 %f0,0fff800000;
LOOP:
setp.ge.u32 %p0,%r1,%r0;
@%p0 bra STORE;
mul.wide.u32 %d2,%r1,16;
add.u64 %d2,%d0,%d2;
ld.global.f32 %f1,[%d2];
ld.global.u32 %r4,[%d2+4];
ld.global.u32 %r5,[%d2+8];
or.b32 %r3,%r3,%r5;
setp.gt.f32 %p1,%f1,%f0;
setp.eq.f32 %p2,%f1,%f0;
setp.lt.u32 %p3,%r4,%r2;
and.pred %p2,%p2,%p3;
or.pred %p1,%p1,%p2;
@%p1 mov.f32 %f0,%f1;
@%p1 mov.u32 %r2,%r4;
add.u32 %r1,%r1,1;
bra LOOP;
STORE:
st.global.f32 [%d1],%f0;
st.global.u32 [%d1+4],%r2;
st.global.u32 [%d1+8],%r3;
mov.u32 %r6,0;
st.global.u32 [%d1+12],%r6;
ret;
}
)PTX";
// One resident F32 logits row -> exact F32 token index (<=65536).
// Reject nonfinite input with -1; stable ties select lowest token ID.
inline std::string argmax_token_ptx(){
    std::string s=greedy_ptx;
    auto end=s.find(".visible .entry greedy_finish");
    if(end==std::string::npos)throw std::logic_error("greedy template");
    s.resize(end);
    auto replace=[&](const std::string& a,const std::string& b){
        auto i=s.find(a);if(i==std::string::npos)throw std::logic_error("argmax template");
        s.replace(i,a.size(),b);
    };
    replace(".visible .entry greedy_parts(.param .u64 desc,.param .u64 results)",".visible .entry argmax_token(.param .u64 dst,.param .u64 src,.param .u32 count)");
    replace(R"PTX(ld.param.u64 %d0,[desc];
ld.param.u64 %d1,[results];
mov.u32 %r0,%ctaid.x;
mov.u32 %r1,%tid.x;
mul.wide.u32 %d2,%r0,16;
add.u64 %d0,%d0,%d2;
add.u64 %d1,%d1,%d2;
ld.global.u64 %d3,[%d0];
ld.global.u32 %r2,[%d0+8];
ld.global.u32 %r3,[%d0+12];)PTX",R"PTX(ld.param.u64 %d1,[dst];
ld.param.u64 %d3,[src];
ld.param.u32 %r2,[count];
mov.u32 %r1,%tid.x;
mov.u32 %r3,0;)PTX");
    replace(R"PTX(st.global.f32 [%d1],%f0;
st.global.u32 [%d1+4],%r4;
st.global.u32 [%d1+8],%r5;)PTX",R"PTX(cvt.rn.f32.u32 %f2,%r4;
setp.ne.u32 %p6,%r5,0;
@%p6 mov.f32 %f2,0fbf800000;
st.global.f32 [%d1],%f2;)PTX");
    return s;
}

inline constexpr const char* token_gather_ptx=R"PTX(
.version 7.0
.target sm_53
.address_size 64
.visible .entry token_gather(.param .u64 dst,.param .u64 table,.param .u64 token,.param .u32 rows,.param .u32 width){
.reg .pred %p<5>;
.reg .b32 %r<10>;
.reg .b64 %d<10>;
.reg .f32 %f<3>;
ld.param.u64 %d0,[dst];
ld.param.u64 %d1,[table];
ld.param.u64 %d2,[token];
ld.param.u32 %r0,[rows];
ld.param.u32 %r1,[width];
mov.u32 %r2,%ctaid.x;
mov.u32 %r3,%tid.x;
mad.lo.u32 %r4,%r2,256,%r3;
setp.ge.u32 %p0,%r4,%r1;
@%p0 bra DONE;
ld.global.f32 %f0,[%d2];
testp.finite.f32 %p1,%f0;
@!%p1 bra INVALID;
setp.lt.f32 %p1,%f0,0f00000000;
@%p1 bra INVALID;
cvt.rn.f32.u32 %f1,%r0;
setp.ge.f32 %p1,%f0,%f1;
@%p1 bra INVALID;
cvt.rzi.u32.f32 %r5,%f0;
cvt.rn.f32.u32 %f1,%r5;
setp.ne.f32 %p1,%f0,%f1;
@%p1 bra INVALID;
mad.lo.u32 %r6,%r5,%r1,%r4;
mul.wide.u32 %d3,%r6,4;
add.u64 %d3,%d1,%d3;
ld.global.f32 %f2,[%d3];
bra STORE;
INVALID:
mov.b32 %f2,0x7fc00000;
STORE:
mul.wide.u32 %d4,%r4,4;
add.u64 %d4,%d0,%d4;
st.global.f32 [%d4],%f2;
DONE:
ret;
}
)PTX";

inline constexpr const char* window_pack_ptx=R"PTX(
.version 7.0
.target sm_53
.address_size 64
.visible .entry window_pack(.param .u64 dst,.param .u64 src,.param .u32 count,.param .u32 width,.param .u32 stride){
.reg .pred %p<2>;
.reg .b32 %r<10>;
.reg .b64 %d<8>;
ld.param.u64 %d0,[dst];
ld.param.u64 %d1,[src];
ld.param.u32 %r0,[count];
ld.param.u32 %r1,[width];
ld.param.u32 %r2,[stride];
mov.u32 %r3,%ctaid.x;
mov.u32 %r4,%tid.x;
mad.lo.u32 %r5,%r3,256,%r4;
setp.ge.u32 %p0,%r5,%r0;
@%p0 bra DONE;
div.u32 %r6,%r5,%r1;
rem.u32 %r7,%r5,%r1;
mad.lo.u32 %r8,%r6,%r2,%r7;
mul.wide.u32 %d2,%r8,4;
add.u64 %d2,%d1,%d2;
ld.global.b32 %r9,[%d2];
mul.wide.u32 %d3,%r5,4;
add.u64 %d3,%d0,%d3;
st.global.b32 [%d3],%r9;
DONE:
ret;
}
)PTX";

inline constexpr const char* f16_weight_ptx=R"PTX(
.version 7.0
.target sm_53
.address_size 64
.visible .entry f16_weight(.param .u64 dst,.param .u64 src,.param .u64 rhs,
.param .u32 m,.param .u32 n,.param .u32 k,.param .u32 transposed,.param .u32 first){
.reg .pred %p<4>;
.reg .b32 %r<16>;
.reg .b64 %d<12>;
.reg .b16 %h<2>;
.reg .f32 %f<4>;
.shared .align 4 .b8 scratch[512];
ld.param.u64 %d0,[dst];
ld.param.u64 %d1,[src];
ld.param.u64 %d2,[rhs];
ld.param.u32 %r0,[n];
ld.param.u32 %r1,[k];
ld.param.u32 %r3,[first];
mov.u32 %r12,%ctaid.x;
add.u32 %r3,%r3,%r12;
mov.u32 %r4,%tid.x;
div.u32 %r5,%r3,%r0;
rem.u32 %r6,%r3,%r0;
mov.u32 %r7,%r4;
mov.f32 %f0,0f00000000;
DOT:
setp.ge.u32 %p0,%r7,%r1;
@%p0 bra PARTIAL;
mad.lo.u32 %r8,%r5,%r1,%r7;
mad.lo.u32 %r9,%r6,%r1,%r7;
mul.wide.u32 %d3,%r8,4;
add.u64 %d3,%d1,%d3;
mul.wide.u32 %d4,%r9,2;
add.u64 %d4,%d2,%d4;
ld.global.f32 %f1,[%d3];
ld.global.b16 %h0,[%d4];
cvt.f32.f16 %f2,%h0;
fma.rn.f32 %f0,%f1,%f2,%f0;
add.u32 %r7,%r7,128;
bra DOT;
PARTIAL:
mov.u64 %d5,scratch;
mul.wide.u32 %d6,%r4,4;
add.u64 %d6,%d5,%d6;
st.shared.f32 [%d6],%f0;
bar.sync 0;
mov.u32 %r10,64;
TREE:
setp.ge.u32 %p1,%r4,%r10;
@%p1 bra SYNC;
add.u32 %r11,%r4,%r10;
mul.wide.u32 %d7,%r11,4;
add.u64 %d7,%d5,%d7;
ld.shared.f32 %f0,[%d6];
ld.shared.f32 %f1,[%d7];
add.rn.f32 %f0,%f0,%f1;
st.shared.f32 [%d6],%f0;
SYNC:
bar.sync 0;
shr.u32 %r10,%r10,1;
setp.ne.u32 %p2,%r10,0;
@%p2 bra TREE;
setp.ne.u32 %p0,%r4,0;
@%p0 bra DONE;
ld.shared.f32 %f0,[%d6];
mul.wide.u32 %d8,%r3,4;
add.u64 %d8,%d0,%d8;
st.global.f32 [%d8],%f0;
DONE:
ret;
}
)PTX";

inline constexpr const char* audio_layout_ptx=R"PTX(
.version 7.0
.target sm_53
.address_size 64
.visible .entry transpose_f32(.param .u64 dst,.param .u64 src,.param .u32 rows,.param .u32 cols){
.reg .pred %p<2>;
.reg .b32 %r<12>;
.reg .b64 %d<8>;
ld.param.u64 %d0,[dst];
ld.param.u64 %d1,[src];
ld.param.u32 %r0,[rows];
ld.param.u32 %r1,[cols];
mov.u32 %r2,%ctaid.x;
mov.u32 %r3,%tid.x;
mad.lo.u32 %r4,%r2,256,%r3;
mul.lo.u32 %r5,%r0,%r1;
setp.ge.u32 %p0,%r4,%r5;
@%p0 bra DONE;
div.u32 %r6,%r4,%r1;
rem.u32 %r7,%r4,%r1;
mad.lo.u32 %r8,%r7,%r0,%r6;
mul.wide.u32 %d2,%r4,4;
add.u64 %d2,%d1,%d2;
mul.wide.u32 %d3,%r8,4;
add.u64 %d3,%d0,%d3;
ld.global.b32 %r9,[%d2];
st.global.b32 [%d3],%r9;
DONE:
ret;
}
.visible .entry channel_store(.param .u64 dst,.param .u64 src,.param .u32 count,.param .u32 cols,.param .u32 stride,.param .u32 offset){
.reg .pred %p<2>;
.reg .b32 %r<14>;
.reg .b64 %d<8>;
ld.param.u64 %d0,[dst];
ld.param.u64 %d1,[src];
ld.param.u32 %r0,[count];
ld.param.u32 %r1,[cols];
ld.param.u32 %r2,[stride];
ld.param.u32 %r3,[offset];
mov.u32 %r4,%ctaid.x;
mov.u32 %r5,%tid.x;
mad.lo.u32 %r6,%r4,256,%r5;
setp.ge.u32 %p0,%r6,%r0;
@%p0 bra DONE;
div.u32 %r7,%r6,%r1;
rem.u32 %r8,%r6,%r1;
mad.lo.u32 %r9,%r7,%r2,%r8;
add.u32 %r9,%r9,%r3;
mul.wide.u32 %d2,%r6,4;
add.u64 %d2,%d1,%d2;
mul.wide.u32 %d3,%r9,4;
add.u64 %d3,%d0,%d3;
ld.global.b32 %r10,[%d2];
st.global.b32 [%d3],%r10;
DONE:
ret;
}
)PTX";

}
