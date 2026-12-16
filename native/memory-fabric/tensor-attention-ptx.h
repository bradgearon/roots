#pragma once
#include "tensor-assembly.h"
namespace roots::memory::compute::tensor::cuda_detail {
// One query head, causal history already selected by the owner. Four warps
// cooperatively evaluate scores, one lane normalizes, all lanes accumulate V.
// Preserve raw scores and normalized probabilities as observable outputs.
inline constexpr const char* short_attention_ptx=R"PTX(
.version 7.0
.target sm_70
.address_size 64
.visible .entry short_attention(
.param .u64 q,.param .u64 k,.param .u64 v,.param .u64 score,
.param .u64 prob,.param .u64 dst,.param .u32 length,.param .u32 width){
.reg .pred %p<8>;
.reg .b32 %r<16>;
.reg .b64 %d<20>;
.reg .f32 %f<12>;
.shared .align 4 .b8 scores[128];
ld.param.u64 %d0,[q];
ld.param.u64 %d1,[k];
ld.param.u64 %d2,[v];
ld.param.u64 %d3,[score];
ld.param.u64 %d4,[prob];
ld.param.u64 %d5,[dst];
ld.param.u32 %r0,[length];
ld.param.u32 %r1,[width];
mov.u32 %r2,%tid.x;
and.b32 %r3,%r2,31;
shr.u32 %r4,%r2,5;
mov.u64 %d6,scores;
SCORE:
setp.ge.u32 %p0,%r4,%r0;
@%p0 bra SCORE_DONE;
mov.u32 %r5,%r3;
mov.f32 %f0,0f00000000;
DOT:
setp.ge.u32 %p1,%r5,%r1;
@%p1 bra REDUCE;
mul.wide.u32 %d7,%r5,4;
add.u64 %d8,%d0,%d7;
mad.lo.u32 %r6,%r4,%r1,%r5;
mul.wide.u32 %d9,%r6,4;
add.u64 %d10,%d1,%d9;
ld.global.f32 %f1,[%d8];
ld.global.f32 %f2,[%d10];
fma.rn.f32 %f0,%f1,%f2,%f0;
add.u32 %r5,%r5,32;
bra DOT;
REDUCE:
shfl.sync.bfly.b32 %f1,%f0,16,31,0xffffffff;
add.rn.f32 %f0,%f0,%f1;
shfl.sync.bfly.b32 %f1,%f0,8,31,0xffffffff;
add.rn.f32 %f0,%f0,%f1;
shfl.sync.bfly.b32 %f1,%f0,4,31,0xffffffff;
add.rn.f32 %f0,%f0,%f1;
shfl.sync.bfly.b32 %f1,%f0,2,31,0xffffffff;
add.rn.f32 %f0,%f0,%f1;
shfl.sync.bfly.b32 %f1,%f0,1,31,0xffffffff;
add.rn.f32 %f0,%f0,%f1;
setp.ne.u32 %p2,%r3,0;
@%p2 bra NEXT_SCORE;
mul.wide.u32 %d11,%r4,4;
add.u64 %d12,%d6,%d11;
add.u64 %d13,%d3,%d11;
st.shared.f32 [%d12],%f0;
st.global.f32 [%d13],%f0;
NEXT_SCORE:
add.u32 %r4,%r4,4;
bra SCORE;
SCORE_DONE:
bar.sync 0;
setp.ne.u32 %p3,%r2,0;
@%p3 bra NORMALIZED;
mov.u32 %r7,0;
mov.f32 %f3,0fff800000;
MAX_LOOP:
mul.wide.u32 %d11,%r7,4;
add.u64 %d12,%d6,%d11;
ld.shared.f32 %f4,[%d12];
max.f32 %f3,%f3,%f4;
add.u32 %r7,%r7,1;
setp.lt.u32 %p4,%r7,%r0;
@%p4 bra MAX_LOOP;
mov.u32 %r7,0;
mov.f32 %f5,0f00000000;
EXP_LOOP:
mul.wide.u32 %d11,%r7,4;
add.u64 %d12,%d6,%d11;
ld.shared.f32 %f4,[%d12];
sub.rn.f32 %f4,%f4,%f3;
mul.rn.f32 %f4,%f4,0f3fb8aa3b;
ex2.approx.f32 %f4,%f4;
st.shared.f32 [%d12],%f4;
add.rn.f32 %f5,%f5,%f4;
add.u32 %r7,%r7,1;
setp.lt.u32 %p4,%r7,%r0;
@%p4 bra EXP_LOOP;
mov.u32 %r7,0;
PROB_LOOP:
mul.wide.u32 %d11,%r7,4;
add.u64 %d12,%d6,%d11;
add.u64 %d13,%d4,%d11;
ld.shared.f32 %f4,[%d12];
div.rn.f32 %f4,%f4,%f5;
st.shared.f32 [%d12],%f4;
st.global.f32 [%d13],%f4;
add.u32 %r7,%r7,1;
setp.lt.u32 %p4,%r7,%r0;
@%p4 bra PROB_LOOP;
NORMALIZED:
bar.sync 0;
mov.u32 %r8,%r2;
COL:
setp.ge.u32 %p5,%r8,%r1;
@%p5 bra DONE;
mov.u32 %r7,0;
mov.f32 %f6,0f00000000;
VALUE_LOOP:
mul.wide.u32 %d11,%r7,4;
add.u64 %d12,%d6,%d11;
ld.shared.f32 %f4,[%d12];
mad.lo.u32 %r9,%r7,%r1,%r8;
mul.wide.u32 %d14,%r9,4;
add.u64 %d15,%d2,%d14;
ld.global.f32 %f7,[%d15];
fma.rn.f32 %f6,%f4,%f7,%f6;
add.u32 %r7,%r7,1;
setp.lt.u32 %p4,%r7,%r0;
@%p4 bra VALUE_LOOP;
mul.wide.u32 %d16,%r8,4;
add.u64 %d17,%d5,%d16;
st.global.f32 [%d17],%f6;
add.u32 %r8,%r8,128;
bra COL;
DONE:
ret;
}
)PTX";
inline std::string multi_attention_ptx(){
    // Parameters are fixed and copied by the CUDA graph node. No mutable
    // descriptor storage or additional host payload transfer on replay.
    std::string s=short_attention_ptx;
    std::string params=".visible .entry multi_attention(";
    for(unsigned h=0;h<8;++h)for(unsigned k=0;k<6;++k)
        params+=".param .u64 h"+std::to_string(h)+"_"+std::to_string(k)+",";
    params+=".param .u32 length,.param .u32 width){";
    auto start=s.find(".visible .entry short_attention("),end=s.find("){",start);
    s.replace(start,end+2-start,params);
    std::string select="mov.u32 %r10,%ctaid.x;\n";
    for(unsigned h=0;h<7;++h)select+="setp.eq.u32 %p6,%r10,"+std::to_string(h)+";\n@%p6 bra HEAD_"+std::to_string(h)+";\n";
    select+="bra HEAD_7;\n";
    for(unsigned h=0;h<8;++h){
        select+="HEAD_"+std::to_string(h)+":\n";
        for(unsigned k=0;k<6;++k)select+="ld.param.u64 %d"+std::to_string(k)+",[h"+std::to_string(h)+"_"+std::to_string(k)+"];\n";
        select+="bra HEAD_READY;\n";
    }
    select+="HEAD_READY:\n";
    start=s.find("ld.param.u64 %d0,[q];");end=s.find("ld.param.u32 %r0,[length];",start);
    s.replace(start,end-start,select);return s;
}
// Model-owned causal masks are exactly 0 or -1e30. For finite model
// activations, masked scores round to the sentinel and probabilities
// underflow to zero. Skip their QK/V traffic. Preserve observable masked
// score and probability arrays. One CTA per query head (up to eight).
inline std::string masked_attention_ptx(){
    std::string s=short_attention_ptx;
    auto replace=[&](const std::string& a,const std::string& b){
        auto at=s.find(a);if(at==std::string::npos)throw std::logic_error("masked attention template");s.replace(at,a.size(),b);
    };
    std::string params=".visible .entry masked_attention(";
    for(unsigned h=0;h<8;++h)for(unsigned k=0;k<7;++k)
        params+=".param .u64 h"+std::to_string(h)+"_"+std::to_string(k)+",";
    params+=".param .u32 length,.param .u32 width){";
    auto start=s.find(".visible .entry short_attention("),end=s.find("){",start);
    s.replace(start,end+2-start,params);
    std::string select="mov.u32 %r10,%ctaid.x;\n";
    for(unsigned h=0;h<7;++h)select+="setp.eq.u32 %p6,%r10,"+std::to_string(h)+";\n@%p6 bra HEAD_"+std::to_string(h)+";\n";
    select+="bra HEAD_7;\n";
    for(unsigned h=0;h<8;++h){
        select+="HEAD_"+std::to_string(h)+":\n";
        for(unsigned k=0;k<7;++k)select+="ld.param.u64 %d"+std::to_string(k==6?18:k)+",[h"+std::to_string(h)+"_"+std::to_string(k)+"];\n";
        select+="bra HEAD_READY;\n";
    }
    select+="HEAD_READY:\n";
    start=s.find("ld.param.u64 %d0,[q];");end=s.find("ld.param.u32 %r0,[length];",start);
    s.replace(start,end-start,select);
    replace("scores[128]","scores[256]");
    replace("mov.u32 %r5,%r3;\nmov.f32 %f0,0f00000000;",R"PTX(mul.wide.u32 %d19,%r4,4;
add.u64 %d19,%d18,%d19;
ld.global.f32 %f8,[%d19];
setp.eq.f32 %p7,%f8,0ff149f2ca;
@%p7 bra MASKED;
mov.u32 %r5,%r3;
mov.f32 %f0,0f00000000;)PTX");
    // Exact -1e30 sentinel (validated by the model runner). Other
    // finite additive-mask values still follow the ordinary arithmetic.
    replace("setp.ne.u32 %p2,%r3,0;\n@%p2 bra NEXT_SCORE;",R"PTX(add.rn.f32 %f0,%f0,%f8;
bra STORE_SCORE;
MASKED:
mov.f32 %f0,%f8;
STORE_SCORE:
setp.ne.u32 %p2,%r3,0;
@%p2 bra NEXT_SCORE;)PTX");
    replace("mad.lo.u32 %r9,%r7,%r1,%r8;",R"PTX(setp.eq.f32 %p7,%f4,0f00000000;
@%p7 bra VALUE_NEXT;
mad.lo.u32 %r9,%r7,%r1,%r8;)PTX");
    replace("fma.rn.f32 %f6,%f4,%f7,%f6;\nadd.u32 %r7,%r7,1;","fma.rn.f32 %f6,%f4,%f7,%f6;\nVALUE_NEXT:\nadd.u32 %r7,%r7,1;");
    return s;
}
// Time-major self-attention: packed [Q plane,K plane,V plane], each
// [rows,width]. One CTA per (query row,head), no head packing or score
// materialization in global memory. Bounded exact softmax, not causal.
inline constexpr const char* window_attention_ptx=R"PTX(
.version 7.0
.target sm_70
.address_size 64
.visible .entry window_attention(
.param .u64 dst,.param .u64 src,.param .u32 rows,.param .u32 width,.param .u32 heads,.param .u32 kvrows,.param .u64 position){
.reg .pred %p<8>;
.reg .b32 %r<24>;
.reg .b64 %d<24>;
.reg .f32 %f<12>;
.shared .align 4 .b8 scores[8192];
ld.param.u64 %d0,[dst];
ld.param.u64 %d1,[src];
ld.param.u32 %r18,[rows];
ld.param.u32 %r0,[kvrows];
ld.param.u32 %r1,[width];
ld.param.u32 %r2,[heads];
mov.u32 %r3,%ctaid.x;
div.u32 %r4,%r3,%r2;
rem.u32 %r5,%r3,%r2;
div.u32 %r6,%r1,%r2;
mul.lo.u32 %r7,%r5,%r6;
mov.u32 %r8,%tid.x;
and.b32 %r9,%r8,31;
shr.u32 %r10,%r8,5;
mul.lo.u32 %r11,%r18,%r1;
mul.wide.u32 %d2,%r11,4;
add.u64 %d3,%d1,%d2;
mul.lo.u32 %r11,%r0,%r1;
mul.wide.u32 %d2,%r11,4;
add.u64 %d4,%d3,%d2;
mad.lo.u32 %r12,%r4,%r1,%r7;
mul.wide.u32 %d5,%r12,4;
add.u64 %d6,%d1,%d5;
add.u64 %d7,%d0,%d5;
ld.param.u64 %d19,[position];
setp.eq.u64 %p6,%d19,0;
@%p6 bra POSITION_OK;
ld.global.f32 %f10,[%d19];
testp.finite.f32 %p6,%f10;
@!%p6 bra POSITION_BAD;
setp.lt.f32 %p6,%f10,0f00000000;
@%p6 bra POSITION_BAD;
cvt.rn.f32.u32 %f11,%r0;
setp.ge.f32 %p6,%f10,%f11;
@%p6 bra POSITION_BAD;
cvt.rzi.u32.f32 %r19,%f10;
cvt.rn.f32.u32 %f11,%r19;
setp.ne.f32 %p6,%f10,%f11;
@%p6 bra POSITION_BAD;
add.u32 %r0,%r19,1;
POSITION_OK:
mov.u64 %d8,scores;
cvt.rn.f32.u32 %f9,%r6;
rsqrt.approx.f32 %f9,%f9;
SCORE:
setp.ge.u32 %p0,%r10,%r0;
@%p0 bra SCORE_DONE;
mov.u32 %r13,%r9;
mov.f32 %f0,0f00000000;
DOT:
setp.ge.u32 %p1,%r13,%r6;
@%p1 bra REDUCE;
mul.wide.u32 %d9,%r13,4;
add.u64 %d10,%d6,%d9;
mad.lo.u32 %r14,%r10,%r1,%r7;
add.u32 %r14,%r14,%r13;
mul.wide.u32 %d11,%r14,4;
add.u64 %d12,%d3,%d11;
ld.global.f32 %f1,[%d10];
ld.global.f32 %f2,[%d12];
fma.rn.f32 %f0,%f1,%f2,%f0;
add.u32 %r13,%r13,32;
bra DOT;
REDUCE:
shfl.sync.bfly.b32 %f1,%f0,16,31,0xffffffff;
add.rn.f32 %f0,%f0,%f1;
shfl.sync.bfly.b32 %f1,%f0,8,31,0xffffffff;
add.rn.f32 %f0,%f0,%f1;
shfl.sync.bfly.b32 %f1,%f0,4,31,0xffffffff;
add.rn.f32 %f0,%f0,%f1;
shfl.sync.bfly.b32 %f1,%f0,2,31,0xffffffff;
add.rn.f32 %f0,%f0,%f1;
shfl.sync.bfly.b32 %f1,%f0,1,31,0xffffffff;
add.rn.f32 %f0,%f0,%f1;
setp.ne.u32 %p2,%r9,0;
@%p2 bra NEXT_SCORE;
mul.rn.f32 %f0,%f0,%f9;
mul.wide.u32 %d13,%r10,4;
add.u64 %d14,%d8,%d13;
st.shared.f32 [%d14],%f0;
NEXT_SCORE:
add.u32 %r10,%r10,4;
bra SCORE;
SCORE_DONE:
bar.sync 0;
setp.ne.u32 %p3,%r8,0;
@%p3 bra NORMALIZED;
mov.u32 %r15,0;
mov.f32 %f3,0fff800000;
MAX_LOOP:
mul.wide.u32 %d13,%r15,4;
add.u64 %d14,%d8,%d13;
ld.shared.f32 %f4,[%d14];
max.f32 %f3,%f3,%f4;
add.u32 %r15,%r15,1;
setp.lt.u32 %p4,%r15,%r0;
@%p4 bra MAX_LOOP;
mov.u32 %r15,0;
mov.f32 %f5,0f00000000;
EXP_LOOP:
mul.wide.u32 %d13,%r15,4;
add.u64 %d14,%d8,%d13;
ld.shared.f32 %f4,[%d14];
sub.rn.f32 %f4,%f4,%f3;
mul.rn.f32 %f4,%f4,0f3fb8aa3b;
ex2.approx.f32 %f4,%f4;
st.shared.f32 [%d14],%f4;
add.rn.f32 %f5,%f5,%f4;
add.u32 %r15,%r15,1;
setp.lt.u32 %p4,%r15,%r0;
@%p4 bra EXP_LOOP;
mov.u32 %r15,0;
PROB_LOOP:
mul.wide.u32 %d13,%r15,4;
add.u64 %d14,%d8,%d13;
ld.shared.f32 %f4,[%d14];
div.rn.f32 %f4,%f4,%f5;
st.shared.f32 [%d14],%f4;
add.u32 %r15,%r15,1;
setp.lt.u32 %p4,%r15,%r0;
@%p4 bra PROB_LOOP;
NORMALIZED:
bar.sync 0;
mov.u32 %r16,%r8;
COL:
setp.ge.u32 %p5,%r16,%r6;
@%p5 bra DONE;
mov.u32 %r15,0;
mov.f32 %f6,0f00000000;
VALUE_LOOP:
mul.wide.u32 %d13,%r15,4;
add.u64 %d14,%d8,%d13;
ld.shared.f32 %f4,[%d14];
mad.lo.u32 %r17,%r15,%r1,%r7;
add.u32 %r17,%r17,%r16;
mul.wide.u32 %d15,%r17,4;
add.u64 %d16,%d4,%d15;
ld.global.f32 %f7,[%d16];
fma.rn.f32 %f6,%f4,%f7,%f6;
add.u32 %r15,%r15,1;
setp.lt.u32 %p4,%r15,%r0;
@%p4 bra VALUE_LOOP;
mul.wide.u32 %d17,%r16,4;
add.u64 %d18,%d7,%d17;
st.global.f32 [%d18],%f6;
add.u32 %r16,%r16,128;
bra COL;
DONE:
ret;
POSITION_BAD:
mov.u32 %r16,%r8;
mov.b32 %f6,0x7fc00000;
BAD_COL:
setp.ge.u32 %p5,%r16,%r6;
@%p5 bra DONE;
mul.wide.u32 %d17,%r16,4;
add.u64 %d18,%d7,%d17;
st.global.f32 [%d18],%f6;
add.u32 %r16,%r16,128;
bra BAD_COL;
}
)PTX";

}
