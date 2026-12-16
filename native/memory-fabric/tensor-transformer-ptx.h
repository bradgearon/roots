#pragma once
#include "tensor-assembly.h"
#include "tensor-cuda-ptx.h"
#include <sstream>
namespace roots::memory::compute::tensor::cuda_detail {
// The decoder is inlined into dequant and projection. r8 = index within
// block, rd4 = address of 144-byte block; f2 = decoded f32 value.
inline constexpr const char* q4_decode=R"PTX(
    shr.u32 %r9,%r8,5;
    add.u64 %rd5,%rd4,4;
    setp.lt.u32 %p1,%r9,4;
    @%p1 bra LOW_SCALE;
    add.u32 %r10,%r9,4;
    cvt.u64.u32 %rd6,%r10;
    add.u64 %rd6,%rd5,%rd6;
    ld.global.u8 %r11,[%rd6];
    sub.u32 %r10,%r9,4;
    cvt.u64.u32 %rd6,%r10;
    add.u64 %rd6,%rd5,%rd6;
    ld.global.u8 %r12,[%rd6];
    cvt.u64.u32 %rd6,%r9;
    add.u64 %rd6,%rd5,%rd6;
    ld.global.u8 %r13,[%rd6];
    and.b32 %r14,%r11,15;
    shr.u32 %r12,%r12,6;
    shl.b32 %r12,%r12,4;
    or.b32 %r14,%r14,%r12;
    shr.u32 %r15,%r11,4;
    shr.u32 %r13,%r13,6;
    shl.b32 %r13,%r13,4;
    or.b32 %r15,%r15,%r13;
    bra SCALE_DONE;
LOW_SCALE:
    cvt.u64.u32 %rd6,%r9;
    add.u64 %rd6,%rd5,%rd6;
    ld.global.u8 %r14,[%rd6];
    ld.global.u8 %r15,[%rd6+4];
    and.b32 %r14,%r14,63;
    and.b32 %r15,%r15,63;
SCALE_DONE:
    shr.u32 %r16,%r8,6;
    shl.b32 %r16,%r16,5;
    and.b32 %r17,%r8,31;
    add.u32 %r16,%r16,%r17;
    cvt.u64.u32 %rd6,%r16;
    add.u64 %rd6,%rd4,%rd6;
    ld.global.u8 %r18,[%rd6+16];
    and.b32 %r17,%r8,32;
    setp.ne.u32 %p2,%r17,0;
    @%p2 shr.u32 %r18,%r18,4;
    and.b32 %r18,%r18,15;
    ld.global.b16 %h0,[%rd4];
    ld.global.b16 %h1,[%rd4+2];
    cvt.f32.f16 %f2,%h0;
    cvt.f32.f16 %f3,%h1;
    cvt.rn.f32.u32 %f4,%r14;
    cvt.rn.f32.u32 %f5,%r15;
    cvt.rn.f32.u32 %f6,%r18;
    mul.rn.f32 %f2,%f2,%f4;
    mul.rn.f32 %f3,%f3,%f5;
    mul.rn.f32 %f2,%f2,%f6;
    sub.rn.f32 %f2,%f2,%f3;
)PTX";

inline constexpr const char* q2_decode=R"PTX(
    shr.u32 %r9,%r8,4;
    cvt.u64.u32 %rd5,%r9;
    add.u64 %rd5,%rd4,%rd5;
    ld.global.u8 %r10,[%rd5];
    and.b32 %r14,%r10,15;
    shr.u32 %r15,%r10,4;
    shr.u32 %r11,%r8,7;
    shl.b32 %r11,%r11,5;
    and.b32 %r12,%r8,31;
    add.u32 %r11,%r11,%r12;
    cvt.u64.u32 %rd6,%r11;
    add.u64 %rd6,%rd4,%rd6;
    ld.global.u8 %r18,[%rd6+16];
    shr.u32 %r13,%r8,5;
    and.b32 %r13,%r13,3;
    shl.b32 %r13,%r13,1;
    shr.u32 %r18,%r18,%r13;
    and.b32 %r18,%r18,3;
    ld.global.b16 %h0,[%rd4+80];
    ld.global.b16 %h1,[%rd4+82];
    cvt.f32.f16 %f2,%h0;
    cvt.f32.f16 %f3,%h1;
    cvt.rn.f32.u32 %f4,%r14;
    cvt.rn.f32.u32 %f5,%r15;
    cvt.rn.f32.u32 %f6,%r18;
    mul.rn.f32 %f2,%f2,%f4;
    mul.rn.f32 %f3,%f3,%f5;
    mul.rn.f32 %f2,%f2,%f6;
    sub.rn.f32 %f2,%f2,%f3;
)PTX";
inline constexpr const char* q3_decode=R"PTX(
    shr.u32 %r9,%r8,4;
    and.b32 %r10,%r9,7;
    cvt.u64.u32 %rd5,%r10;
    add.u64 %rd5,%rd4,%rd5;
    ld.global.u8 %r14,[%rd5+96];
    shr.u32 %r11,%r9,3;
    shl.b32 %r11,%r11,2;
    shr.u32 %r14,%r14,%r11;
    and.b32 %r14,%r14,15;
    and.b32 %r10,%r9,3;
    cvt.u64.u32 %rd5,%r10;
    add.u64 %rd5,%rd4,%rd5;
    ld.global.u8 %r15,[%rd5+104];
    shr.u32 %r11,%r9,2;
    shl.b32 %r11,%r11,1;
    shr.u32 %r15,%r15,%r11;
    and.b32 %r15,%r15,3;
    shl.b32 %r15,%r15,4;
    or.b32 %r14,%r14,%r15;
    sub.s32 %r14,%r14,32;
    shr.u32 %r11,%r8,7;
    shl.b32 %r11,%r11,5;
    and.b32 %r12,%r8,31;
    add.u32 %r11,%r11,%r12;
    cvt.u64.u32 %rd6,%r11;
    add.u64 %rd6,%rd4,%rd6;
    ld.global.u8 %r18,[%rd6+32];
    shr.u32 %r13,%r8,5;
    and.b32 %r11,%r13,3;
    shl.b32 %r11,%r11,1;
    shr.u32 %r18,%r18,%r11;
    and.b32 %r18,%r18,3;
    cvt.u64.u32 %rd6,%r12;
    add.u64 %rd6,%rd4,%rd6;
    ld.global.u8 %r15,[%rd6];
    shr.u32 %r15,%r15,%r13;
    and.b32 %r15,%r15,1;
    setp.eq.u32 %p1,%r15,0;
    @%p1 sub.s32 %r18,%r18,4;
    ld.global.b16 %h0,[%rd4+108];
    cvt.f32.f16 %f2,%h0;
    cvt.rn.f32.s32 %f4,%r14;
    cvt.rn.f32.s32 %f6,%r18;
    mul.rn.f32 %f2,%f2,%f4;
    mul.rn.f32 %f2,%f2,%f6;
)PTX";
inline constexpr const char* q6_decode=R"PTX(
    shr.u32 %r9,%r8,7;
    shr.u32 %r10,%r8,5;
    and.b32 %r10,%r10,3;
    and.b32 %r11,%r8,31;
    shl.b32 %r12,%r9,6;
    and.b32 %r13,%r10,1;
    shl.b32 %r13,%r13,5;
    add.u32 %r12,%r12,%r13;
    add.u32 %r12,%r12,%r11;
    cvt.u64.u32 %rd5,%r12;
    add.u64 %rd5,%rd4,%rd5;
    ld.global.u8 %r18,[%rd5];
    shr.u32 %r13,%r10,1;
    shl.b32 %r13,%r13,2;
    shr.u32 %r18,%r18,%r13;
    and.b32 %r18,%r18,15;
    mad.lo.u32 %r12,%r9,32,%r11;
    cvt.u64.u32 %rd6,%r12;
    add.u64 %rd6,%rd4,%rd6;
    ld.global.u8 %r15,[%rd6+128];
    shl.b32 %r13,%r10,1;
    shr.u32 %r15,%r15,%r13;
    and.b32 %r15,%r15,3;
    shl.b32 %r15,%r15,4;
    or.b32 %r18,%r18,%r15;
    sub.s32 %r18,%r18,32;
    shr.u32 %r12,%r8,4;
    cvt.u64.u32 %rd6,%r12;
    add.u64 %rd6,%rd4,%rd6;
    ld.global.s8 %r14,[%rd6+192];
    ld.global.b16 %h0,[%rd4+208];
    cvt.f32.f16 %f2,%h0;
    cvt.rn.f32.s32 %f4,%r14;
    cvt.rn.f32.s32 %f6,%r18;
    mul.rn.f32 %f2,%f2,%f4;
    mul.rn.f32 %f2,%f2,%f6;
)PTX";
inline constexpr const char* q8_decode=R"PTX(
    cvt.u64.u32 %rd5,%r8;
    add.u64 %rd5,%rd4,%rd5;
    ld.global.s8 %r18,[%rd5+2];
    ld.global.b16 %h0,[%rd4];
    cvt.f32.f16 %f2,%h0;
    cvt.rn.f32.s32 %f6,%r18;
    mul.rn.f32 %f2,%f2,%f6;
)PTX";
inline void replace_quant_template(std::string& text,const std::string& from,const std::string& to){
    auto at=text.find(from);
    if(at==std::string::npos)throw std::logic_error("quantized PTX template marker missing");
    text.replace(at,from.size(),to);
}
inline std::string legacy_packed_decoder(dtype type){
    bool five=type==dtype::q5_0||type==dtype::q5_1,affine=type==dtype::q4_1||type==dtype::q5_1;
    unsigned prefix=affine?4:2,qs=prefix+(five?4:0);
    std::ostringstream s;
    s<<R"PTX(
    and.b32 %r9,%r8,15;
    cvt.u64.u32 %rd5,%r9;
    add.u64 %rd5,%rd4,%rd5;
)PTX";
    s<<"    ld.global.u8 %r18,[%rd5+"<<qs<<"];\n";
    s<<R"PTX(
    shr.u32 %r10,%r8,4;
    shl.b32 %r10,%r10,2;
    shr.u32 %r18,%r18,%r10;
    and.b32 %r18,%r18,15;
)PTX";
    if(five){
        s<<R"PTX(
    shr.u32 %r11,%r8,3;
    cvt.u64.u32 %rd6,%r11;
    add.u64 %rd6,%rd4,%rd6;
)PTX";
        s<<"    ld.global.u8 %r12,[%rd6+"<<prefix<<"];\n";
        s<<R"PTX(
    and.b32 %r13,%r8,7;
    shr.u32 %r12,%r12,%r13;
    and.b32 %r12,%r12,1;
    shl.b32 %r12,%r12,4;
    or.b32 %r18,%r18,%r12;
)PTX";
    }
    if(!affine)s<<"    sub.s32 %r18,%r18,"<<(five?16:8)<<";\n";
    s<<R"PTX(
    ld.global.b16 %h0,[%rd4];
    cvt.f32.f16 %f2,%h0;
    cvt.rn.f32.s32 %f6,%r18;
    mul.rn.f32 %f2,%f2,%f6;
)PTX";
    if(affine)s<<R"PTX(
    ld.global.b16 %h1,[%rd4+2];
    cvt.f32.f16 %f3,%h1;
    add.rn.f32 %f2,%f2,%f3;
)PTX";
    return s.str();
}
inline std::string packed_decoder(dtype type){
    switch(type){
    case dtype::q2_k:return q2_decode;
    case dtype::q3_k:return q3_decode;
    case dtype::q4_k:return q4_decode;
    case dtype::q5_k:{
        std::string s=q4_decode;
        replace_quant_template(s,"[%rd6+16]","[%rd6+48]");
        replace_quant_template(s,"    ld.global.b16 %h0,[%rd4];",R"PTX(
    cvt.u64.u32 %rd6,%r8;
    and.b64 %rd6,%rd6,31;
    add.u64 %rd6,%rd4,%rd6;
    ld.global.u8 %r16,[%rd6+16];
    shr.u32 %r16,%r16,%r9;
    and.b32 %r16,%r16,1;
    shl.b32 %r16,%r16,4;
    or.b32 %r18,%r18,%r16;
    ld.global.b16 %h0,[%rd4];)PTX");
        return s;
    }
    case dtype::q6_k:return q6_decode;
    case dtype::q8_0:return q8_decode;
    case dtype::q4_0:case dtype::q4_1:case dtype::q5_0:case dtype::q5_1:return legacy_packed_decoder(type);
    default:throw std::invalid_argument("unsupported packed PTX format");
    }
}
 // Two equal-geometry packed projections share one activation load per lane.
 // Each output retains the original 128-thread reduction order; weights may
 // use different trusted block formats. No intermediate or host payload copy.
inline std::string grouped_projection_ptx(dtype left,dtype right,bool swiglu=false,bool warp_reduce=false,bool compact_decode=false,bool pair_values=false){
    if(pair_values&&(left!=dtype::q6_k||right!=dtype::q6_k||compact_decode))throw std::invalid_argument("paired Q6 decoder requires two Q6_K projections without compact decode");
    auto a=format_of(left),b=format_of(right);
    auto decoder=[compact_decode](dtype type,const std::string& suffix){
        auto d=packed_decoder(type);
        if(compact_decode&&type==dtype::q6_k){
            // ql = (lane & 63) + ((lane & 128) >> 1)
            // qh = (lane & 31) + ((lane & 128) >> 2)
            // Bit-field extracts replace the shift-and-mask sequences.
            d=R"PTX(
    and.b32 %r9,%r8,128;
    shr.u32 %r12,%r9,1;
    and.b32 %r11,%r8,63;
    add.u32 %r12,%r12,%r11;
    cvt.u64.u32 %rd5,%r12;
    add.u64 %rd5,%rd4,%rd5;
    ld.global.u8 %r18,[%rd5];
    and.b32 %r13,%r8,64;
    shr.u32 %r13,%r13,4;
    bfe.u32 %r18,%r18,%r13,4;
    shr.u32 %r12,%r9,2;
    and.b32 %r11,%r8,31;
    add.u32 %r12,%r12,%r11;
    cvt.u64.u32 %rd6,%r12;
    add.u64 %rd6,%rd4,%rd6;
    ld.global.u8 %r15,[%rd6+128];
    and.b32 %r13,%r8,96;
    shr.u32 %r13,%r13,4;
    bfe.u32 %r15,%r15,%r13,2;
    shl.b32 %r15,%r15,4;
    or.b32 %r18,%r18,%r15;
    sub.s32 %r18,%r18,32;
    shr.u32 %r12,%r8,4;
    cvt.u64.u32 %rd6,%r12;
    add.u64 %rd6,%rd4,%rd6;
    ld.global.s8 %r14,[%rd6+192];
    ld.global.b16 %h0,[%rd4+208];
    cvt.f32.f16 %f2,%h0;
    cvt.rn.f32.s32 %f4,%r14;
    cvt.rn.f32.s32 %f6,%r18;
    mul.rn.f32 %f2,%f2,%f4;
    mul.rn.f32 %f2,%f2,%f6;
)PTX";
        }
        for(const std::string label:{"LOW_SCALE","SCALE_DONE"}){
            size_t at=0;
            while((at=d.find(label,at))!=std::string::npos){
                d.replace(at,label.size(),label+suffix);at+=label.size()+suffix.size();
            }
        }
        return d;
    };
    std::ostringstream s;
    s<<R"PTX(
.version 7.0
.target sm_53
.address_size 64
.visible .entry grouped_project(.param .u64 dst,.param .u64 src,.param .u64 weights,
    .param .u64 dst2,.param .u64 weights2,.param .u32 n,.param .u32 k){
    .reg .pred %p<5>;
    .reg .b32 %r<32>;
    .reg .b64 %rd<16>;
    .reg .b16 %h<2>;
    .reg .f32 %f<12>;
    .shared .align 4 .b8 scratch[1024];
    ld.param.u64 %rd0,[dst];
    ld.param.u64 %rd1,[src];
    ld.param.u64 %rd2,[weights];
    ld.param.u64 %rd12,[weights2];
    ld.param.u64 %rd13,[dst2];
    ld.param.u32 %r1,[n];
    ld.param.u32 %r2,[k];
    mov.u32 %r3,%ctaid.x;
    mov.u32 %r4,%tid.x;
    div.u32 %r5,%r3,%r1;
    rem.u32 %r6,%r3,%r1;
    mov.u32 %r7,%r4;
    mov.f32 %f0,0f00000000;
    mov.f32 %f7,0f00000000;
    mul.lo.u32 %r19,%r5,%r2;
GLOOP:
    setp.ge.u32 %p0,%r7,%r2;
    @%p0 bra GSTORE;
    add.u32 %r21,%r19,%r7;
    mul.wide.u32 %rd7,%r21,4;
    add.u64 %rd7,%rd1,%rd7;
    ld.global.f32 %f1,[%rd7];
)PTX";
    auto projection=[&](dtype type,decltype(a) fmt,const char* weights,const char* acc,const char* suffix){
        unsigned shift=fmt.values==32?5:8;
        s<<"    shr.u32 %r20,%r2,"<<shift<<";\n"
         <<"    mul.lo.u32 %r20,%r20,%r6;\n"
         <<"    shr.u32 %r21,%r7,"<<shift<<";\n"
         <<"    add.u32 %r21,%r21,%r20;\n"
         <<"    and.b32 %r8,%r7,"<<fmt.values-1<<";\n"
         <<"    mul.wide.u32 %rd3,%r21,"<<fmt.bytes<<";\n"
         <<"    add.u64 %rd4,"<<weights<<",%rd3;\n"
         ;
        if(pair_values){
            // A lane owns indices i and i+64 in one 256-value block.
            // Both share ql, qh and the FP16 block scale; subscales differ.
            s<<R"PTX(
    and.b32 %r9,%r8,128;
    shr.u32 %r12,%r9,1;
    and.b32 %r11,%r8,63;
    add.u32 %r12,%r12,%r11;
    cvt.u64.u32 %rd5,%r12;
    add.u64 %rd5,%rd4,%rd5;
    ld.global.u8 %r16,[%rd5];
    shr.u32 %r12,%r9,2;
    and.b32 %r11,%r8,31;
    add.u32 %r12,%r12,%r11;
    cvt.u64.u32 %rd6,%r12;
    add.u64 %rd6,%rd4,%rd6;
    ld.global.u8 %r17,[%rd6+128];
    and.b32 %r13,%r8,32;
    shr.u32 %r13,%r13,4;
    shr.u32 %r17,%r17,%r13;
    shr.u32 %r12,%r8,4;
    cvt.u64.u32 %rd6,%r12;
    add.u64 %rd6,%rd4,%rd6;
    ld.global.s8 %r14,[%rd6+192];
    ld.global.b16 %h0,[%rd4+208];
    cvt.f32.f16 %f9,%h0;
    and.b32 %r18,%r16,15;
    and.b32 %r15,%r17,3;
    shl.b32 %r15,%r15,4;
    or.b32 %r18,%r18,%r15;
    sub.s32 %r18,%r18,32;
    cvt.rn.f32.s32 %f4,%r14;
    cvt.rn.f32.s32 %f6,%r18;
    mul.rn.f32 %f2,%f9,%f4;
    mul.rn.f32 %f2,%f2,%f6;
)PTX"
             <<"    fma.rn.f32 "<<acc<<",%f1,%f2,"<<acc<<";\n"
             <<R"PTX(
    ld.global.s8 %r14,[%rd6+196];
    shr.u32 %r18,%r16,4;
    shr.u32 %r15,%r17,4;
    and.b32 %r15,%r15,3;
    shl.b32 %r15,%r15,4;
    or.b32 %r18,%r18,%r15;
    sub.s32 %r18,%r18,32;
    cvt.rn.f32.s32 %f4,%r14;
    cvt.rn.f32.s32 %f6,%r18;
    mul.rn.f32 %f2,%f9,%f4;
    mul.rn.f32 %f2,%f2,%f6;
)PTX"
             <<"    fma.rn.f32 "<<acc<<",%f8,%f2,"<<acc<<";\n";
        }else s<<decoder(type,suffix)
              <<"    fma.rn.f32 "<<acc<<",%f1,%f2,"<<acc<<";\n";
    };
    projection(left,a,"%rd2","%f0","_A");
    projection(right,b,"%rd12","%f7","_B");
    s<<R"PTX(
    add.u32 %r7,%r7,128;
    bra GLOOP;
GSTORE:
    mov.u64 %rd8,scratch;
    mul.wide.u32 %rd9,%r4,4;
    add.u64 %rd9,%rd8,%rd9;
    st.shared.f32 [%rd9],%f0;
    st.shared.f32 [%rd9+512],%f7;
    bar.sync 0;
    mov.u32 %r22,64;
GREDUCE:
    setp.ge.u32 %p3,%r4,%r22;
    @%p3 bra GSYNC;
    add.u32 %r23,%r4,%r22;
    mul.wide.u32 %rd10,%r23,4;
    add.u64 %rd10,%rd8,%rd10;
    ld.shared.f32 %f0,[%rd9];
    ld.shared.f32 %f1,[%rd10];
    add.rn.f32 %f0,%f0,%f1;
    st.shared.f32 [%rd9],%f0;
    ld.shared.f32 %f7,[%rd9+512];
    ld.shared.f32 %f1,[%rd10+512];
    add.rn.f32 %f7,%f7,%f1;
    st.shared.f32 [%rd9+512],%f7;
GSYNC:
    bar.sync 0;
    shr.u32 %r22,%r22,1;
    setp.ne.u32 %p4,%r22,0;
    @%p4 bra GREDUCE;
    setp.ne.u32 %p3,%r4,0;
    @%p3 bra GDONE;
    ld.shared.f32 %f0,[%rd9];
    ld.shared.f32 %f7,[%rd9+512];
    mul.wide.u32 %rd11,%r3,4;
    add.u64 %rd14,%rd0,%rd11;
    add.u64 %rd15,%rd13,%rd11;
    st.global.f32 [%rd14],%f0;
    st.global.f32 [%rd15],%f7;
GDONE:
    ret;
}
)PTX";
    auto source=s.str();
    if(pair_values){
        replace_quant_template(source,"    mov.u32 %r7,%r4;",R"PTX(
    and.b32 %r7,%r4,63;
    and.b32 %r28,%r4,64;
    shl.b32 %r28,%r28,1;
    or.b32 %r7,%r7,%r28;)PTX");
        replace_quant_template(source,"    ld.global.f32 %f1,[%rd7];",R"PTX(
    ld.global.f32 %f1,[%rd7];
    ld.global.f32 %f8,[%rd7+256];)PTX");
        replace_quant_template(source,"    add.u32 %r7,%r7,128;","    add.u32 %r7,%r7,256;");
    }
    if(compact_decode){
        // Two private loop-invariant row offsets, untouched by all decoders.
        std::ostringstream hoist;
        hoist<<"    shr.u32 %r26,%r2,"<<(a.values==32?5:8)<<";\n"
             <<"    mul.lo.u32 %r26,%r26,%r6;\n"
             <<"    shr.u32 %r27,%r2,"<<(b.values==32?5:8)<<";\n"
             <<"    mul.lo.u32 %r27,%r27,%r6;\nGLOOP:";
        replace_quant_template(source,"GLOOP:",hoist.str());
        for(unsigned i=0;i<2;++i){
            const unsigned shift=(i==0?a.values:b.values)==32?5:8;
            std::ostringstream before,after;
            before<<"    shr.u32 %r20,%r2,"<<shift<<";\n"
                  <<"    mul.lo.u32 %r20,%r20,%r6;\n"
                  <<"    shr.u32 %r21,%r7,"<<shift<<";\n"
                  <<"    add.u32 %r21,%r21,%r20;";
            after<<"    shr.u32 %r21,%r7,"<<shift<<";\n"
                 <<"    add.u32 %r21,%r21,%r"<<26+i<<";";
            auto at=source.find(before.str());
            if(at==std::string::npos)throw std::logic_error("grouped row offset pattern missing");
            source.replace(at,before.str().size(),after.str());
        }
    }
    if(warp_reduce){
        replace_quant_template(source,R"PTX(    mov.u32 %r22,64;
GREDUCE:
    setp.ge.u32 %p3,%r4,%r22;
    @%p3 bra GSYNC;
    add.u32 %r23,%r4,%r22;
    mul.wide.u32 %rd10,%r23,4;
    add.u64 %rd10,%rd8,%rd10;
    ld.shared.f32 %f0,[%rd9];
    ld.shared.f32 %f1,[%rd10];
    add.rn.f32 %f0,%f0,%f1;
    st.shared.f32 [%rd9],%f0;
    ld.shared.f32 %f7,[%rd9+512];
    ld.shared.f32 %f1,[%rd10+512];
    add.rn.f32 %f7,%f7,%f1;
    st.shared.f32 [%rd9+512],%f7;
GSYNC:
    bar.sync 0;
    shr.u32 %r22,%r22,1;
    setp.ne.u32 %p4,%r22,0;
    @%p4 bra GREDUCE;
    setp.ne.u32 %p3,%r4,0;
    @%p3 bra GDONE;
    ld.shared.f32 %f0,[%rd9];
    ld.shared.f32 %f7,[%rd9+512];
)PTX",R"PTX(    // Cross-warp offsets 64 and 32 preserve the original reduction tree.
    // Only warp zero remains for the five warp-local reduction stages.
    setp.ge.u32 %p3,%r4,64;
    @%p3 bra GWARP_SYNC;
    ld.shared.f32 %f1,[%rd9+256];
    add.rn.f32 %f0,%f0,%f1;
    st.shared.f32 [%rd9],%f0;
    ld.shared.f32 %f1,[%rd9+768];
    add.rn.f32 %f7,%f7,%f1;
    st.shared.f32 [%rd9+512],%f7;
GWARP_SYNC:
    bar.sync 0;
    setp.ge.u32 %p3,%r4,32;
    @%p3 bra GDONE;
    ld.shared.f32 %f1,[%rd9+128];
    add.rn.f32 %f0,%f0,%f1;
    ld.shared.f32 %f1,[%rd9+640];
    add.rn.f32 %f7,%f7,%f1;
    mov.b32 %r24,%f0;
    shfl.sync.bfly.b32 %r25,%r24,16,31,0xffffffff;
    mov.b32 %f1,%r25;
    add.rn.f32 %f0,%f0,%f1;
    mov.b32 %r24,%f7;
    shfl.sync.bfly.b32 %r25,%r24,16,31,0xffffffff;
    mov.b32 %f1,%r25;
    add.rn.f32 %f7,%f7,%f1;
    mov.b32 %r24,%f0;
    shfl.sync.bfly.b32 %r25,%r24,8,31,0xffffffff;
    mov.b32 %f1,%r25;
    add.rn.f32 %f0,%f0,%f1;
    mov.b32 %r24,%f7;
    shfl.sync.bfly.b32 %r25,%r24,8,31,0xffffffff;
    mov.b32 %f1,%r25;
    add.rn.f32 %f7,%f7,%f1;
    mov.b32 %r24,%f0;
    shfl.sync.bfly.b32 %r25,%r24,4,31,0xffffffff;
    mov.b32 %f1,%r25;
    add.rn.f32 %f0,%f0,%f1;
    mov.b32 %r24,%f7;
    shfl.sync.bfly.b32 %r25,%r24,4,31,0xffffffff;
    mov.b32 %f1,%r25;
    add.rn.f32 %f7,%f7,%f1;
    mov.b32 %r24,%f0;
    shfl.sync.bfly.b32 %r25,%r24,2,31,0xffffffff;
    mov.b32 %f1,%r25;
    add.rn.f32 %f0,%f0,%f1;
    mov.b32 %r24,%f7;
    shfl.sync.bfly.b32 %r25,%r24,2,31,0xffffffff;
    mov.b32 %f1,%r25;
    add.rn.f32 %f7,%f7,%f1;
    mov.b32 %r24,%f0;
    shfl.sync.bfly.b32 %r25,%r24,1,31,0xffffffff;
    mov.b32 %f1,%r25;
    add.rn.f32 %f0,%f0,%f1;
    mov.b32 %r24,%f7;
    shfl.sync.bfly.b32 %r25,%r24,1,31,0xffffffff;
    mov.b32 %f1,%r25;
    add.rn.f32 %f7,%f7,%f1;
    setp.ne.u32 %p3,%r4,0;
    @%p3 bra GDONE;
)PTX");
    }
    if(swiglu){
        // Preserve the up output and the final in-place gate value.
        replace_quant_template(source,"    st.global.f32 [%rd14],%f0;",R"PTX(
    neg.f32 %f3,%f0;
    mul.rn.f32 %f3,%f3,0f3fb8aa3b;
    ex2.approx.f32 %f3,%f3;
    add.rn.f32 %f3,%f3,0f3f800000;
    div.rn.f32 %f0,%f0,%f3;
    mul.rn.f32 %f0,%f0,%f7;
    st.global.f32 [%rd14],%f0;)PTX");
    }
    return source;
}

inline std::string grouped_gelu_ptx(dtype a,dtype b,bool warp=false,bool compact=false,bool pair=false){
    auto source=grouped_projection_ptx(a,b,false,warp,compact,pair);
    // Same rounding/approximation as the ordinary GELU pointwise kernel.
    replace_quant_template(source,"    st.global.f32 [%rd14],%f0;",std::string(body(28))+
        "    mul.rn.f32 %f0,%f0,%f7;\n    st.global.f32 [%rd14],%f0;");
    return source;
}
inline std::string transformer_ptx(dtype type=dtype::q4_k){
    const auto format=format_of(type);
    const auto decode=packed_decoder(type);

    std::ostringstream s;
    s<<R"PTX(
.version 7.0
.target sm_53
.address_size 64
.visible .entry dequant_q4(.param .u64 dst,.param .u64 src,.param .u32 n){
    .reg .pred %p<4>;
    .reg .b32 %r<24>;
    .reg .b64 %rd<12>;
    .reg .b16 %h<2>;
    .reg .f32 %f<8>;
    ld.param.u64 %rd0,[dst];
    ld.param.u64 %rd1,[src];
    ld.param.u32 %r0,[n];
    mov.u32 %r1,%ctaid.x;
    mov.u32 %r2,%tid.x;
    mad.lo.u32 %r3,%r1,256,%r2;
    setp.ge.u32 %p0,%r3,%r0;
    @%p0 bra DONE;
    shr.u32 %r4,%r3,8;
    and.b32 %r8,%r3,255;
    mul.wide.u32 %rd3,%r4,144;
    add.u64 %rd4,%rd1,%rd3;
)PTX"<<decode<<R"PTX(
    mul.wide.u32 %rd3,%r3,4;
    add.u64 %rd3,%rd0,%rd3;
    st.global.f32 [%rd3],%f2;
DONE:
    ret;
}
.visible .entry project_q4(.param .u64 dst,.param .u64 src,.param .u64 weights,
    .param .u32 m,.param .u32 n,.param .u32 k){
    .reg .pred %p<5>;
    .reg .b32 %r<32>;
    .reg .b64 %rd<16>;
    .reg .b16 %h<2>;
    .reg .f32 %f<12>;
    .shared .align 4 .b8 scratch[512];
    ld.param.u64 %rd0,[dst];
    ld.param.u64 %rd1,[src];
    ld.param.u64 %rd2,[weights];
    ld.param.u32 %r0,[m];
    ld.param.u32 %r1,[n];
    ld.param.u32 %r2,[k];
    mov.u32 %r3,%ctaid.x;
    mov.u32 %r4,%tid.x;
    div.u32 %r5,%r3,%r1;
    rem.u32 %r6,%r3,%r1;
    mov.u32 %r7,%r4;
    mov.f32 %f0,0f00000000;
    mul.lo.u32 %r19,%r5,%r2;
    shr.u32 %r20,%r2,8;
    mul.lo.u32 %r20,%r20,%r6;
QLOOP:
    setp.ge.u32 %p0,%r7,%r2;
    @%p0 bra QSTORE;
    shr.u32 %r21,%r7,8;
    add.u32 %r21,%r21,%r20;
    and.b32 %r8,%r7,255;
    mul.wide.u32 %rd3,%r21,144;
    add.u64 %rd4,%rd2,%rd3;
)PTX"<<decode<<R"PTX(
    add.u32 %r21,%r19,%r7;
    mul.wide.u32 %rd7,%r21,4;
    add.u64 %rd7,%rd1,%rd7;
    ld.global.f32 %f1,[%rd7];
    fma.rn.f32 %f0,%f1,%f2,%f0;
    add.u32 %r7,%r7,128;
    bra QLOOP;
QSTORE:
    mov.u64 %rd8,scratch;
    mul.wide.u32 %rd9,%r4,4;
    add.u64 %rd9,%rd8,%rd9;
    st.shared.f32 [%rd9],%f0;
    bar.sync 0;
    mov.u32 %r22,64;
QREDUCE:
    setp.ge.u32 %p3,%r4,%r22;
    @%p3 bra QSYNC;
    add.u32 %r23,%r4,%r22;
    mul.wide.u32 %rd10,%r23,4;
    add.u64 %rd10,%rd8,%rd10;
    ld.shared.f32 %f0,[%rd9];
    ld.shared.f32 %f1,[%rd10];
    add.rn.f32 %f0,%f0,%f1;
    st.shared.f32 [%rd9],%f0;
QSYNC:
    bar.sync 0;
    shr.u32 %r22,%r22,1;
    setp.ne.u32 %p4,%r22,0;
    @%p4 bra QREDUCE;
    setp.ne.u32 %p3,%r4,0;
    @%p3 bra QDONE;
    ld.shared.f32 %f0,[%rd9];
    mul.wide.u32 %rd11,%r3,4;
    add.u64 %rd11,%rd0,%rd11;
    st.global.f32 [%rd11],%f0;
QDONE:
    ret;
}
.visible .entry rope_pairs(.param .u64 dst,.param .u64 src,.param .u64 table,.param .u32 pairs){
    .reg .pred %p;
    .reg .b32 %r<5>;
    .reg .b64 %d<8>;
    .reg .f32 %f<8>;
    ld.param.u64 %d0,[dst];
    ld.param.u64 %d1,[src];
    ld.param.u64 %d2,[table];
    ld.param.u32 %r0,[pairs];
    mov.u32 %r1,%ctaid.x;
    mov.u32 %r2,%tid.x;
    mad.lo.u32 %r3,%r1,256,%r2;
    setp.ge.u32 %p,%r3,%r0;
    @%p bra RDONE;
    mul.wide.u32 %d3,%r3,8;
    add.u64 %d4,%d1,%d3;
    add.u64 %d5,%d2,%d3;
    add.u64 %d6,%d0,%d3;
    ld.global.f32 %f0,[%d4];
    ld.global.f32 %f1,[%d4+4];
    ld.global.f32 %f2,[%d5];
    ld.global.f32 %f3,[%d5+4];
    mul.rn.f32 %f4,%f0,%f2;
    mul.rn.f32 %f5,%f1,%f3;
    sub.rn.f32 %f4,%f4,%f5;
    mul.rn.f32 %f6,%f0,%f3;
    mul.rn.f32 %f7,%f1,%f2;
    add.rn.f32 %f6,%f6,%f7;
    st.global.f32 [%d6],%f4;
    st.global.f32 [%d6+4],%f6;
RDONE:
    ret;
}
.visible .entry rope_split_pairs(.param .u64 dst,.param .u64 src,.param .u64 table,.param .u32 pairs,.param .u32 width){
    .reg .pred %p;
    .reg .b32 %r<10>;
    .reg .b64 %d<12>;
    .reg .f32 %f<8>;
    ld.param.u64 %d0,[dst];
    ld.param.u64 %d1,[src];
    ld.param.u64 %d2,[table];
    ld.param.u32 %r0,[pairs];
    mov.u32 %r1,%ctaid.x;
    mov.u32 %r2,%tid.x;
    mad.lo.u32 %r3,%r1,256,%r2;
    setp.ge.u32 %p,%r3,%r0;
    @%p bra RDONE;
    mul.wide.u32 %d3,%r3,8;
    add.u64 %d5,%d2,%d3;
    ld.param.u32 %r4,[width];
    shr.u32 %r5,%r4,1;
    div.u32 %r6,%r3,%r5;
    rem.u32 %r7,%r3,%r5;
    mad.lo.u32 %r8,%r6,%r4,%r7;
    mul.wide.u32 %d8,%r8,4;
    mul.wide.u32 %d9,%r5,4;
    add.u64 %d4,%d1,%d8;
    add.u64 %d6,%d0,%d8;
    add.u64 %d10,%d4,%d9;
    add.u64 %d11,%d6,%d9;
    ld.global.f32 %f0,[%d4];
    ld.global.f32 %f1,[%d10];
    ld.global.f32 %f2,[%d5];
    ld.global.f32 %f3,[%d5+4];
    mul.rn.f32 %f4,%f0,%f2;
    mul.rn.f32 %f5,%f1,%f3;
    sub.rn.f32 %f4,%f4,%f5;
    mul.rn.f32 %f6,%f0,%f3;
    mul.rn.f32 %f7,%f1,%f2;
    add.rn.f32 %f6,%f6,%f7;
    st.global.f32 [%d6],%f4;
    st.global.f32 [%d11],%f6;
RDONE:
    ret;
}
)PTX";
    s<<R"PTX(
.visible .entry project_f32(.param .u64 dst,.param .u64 src,.param .u64 rhs,
    .param .u32 m,.param .u32 n,.param .u32 k,.param .u32 transposed,.param .u32 first){
    .reg .pred %p<4>;
    .reg .b32 %r<16>;
    .reg .b64 %d<12>;
    .reg .f32 %f<4>;
    .shared .align 4 .b8 scratch[512];
    ld.param.u64 %d0,[dst];
    ld.param.u64 %d1,[src];
    ld.param.u64 %d2,[rhs];
    ld.param.u32 %r0,[n];
    ld.param.u32 %r1,[k];
    ld.param.u32 %r2,[transposed];
    ld.param.u32 %r3,[first];
    mov.u32 %r12,%ctaid.x;
    add.u32 %r3,%r3,%r12;
    mov.u32 %r4,%tid.x;
    div.u32 %r5,%r3,%r0;
    rem.u32 %r6,%r3,%r0;
    mov.u32 %r7,%r4;
    mov.f32 %f0,0f00000000;
    setp.ne.u32 %p3,%r2,0;
DOT:
    setp.ge.u32 %p0,%r7,%r1;
    @%p0 bra PARTIAL;
    mad.lo.u32 %r8,%r5,%r1,%r7;
    mad.lo.u32 %r9,%r7,%r0,%r6;
    @%p3 mad.lo.u32 %r9,%r6,%r1,%r7;
    mul.wide.u32 %d3,%r8,4;
    add.u64 %d3,%d1,%d3;
    mul.wide.u32 %d4,%r9,4;
    add.u64 %d4,%d2,%d4;
    ld.global.f32 %f1,[%d3];
    ld.global.f32 %f2,[%d4];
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
    // One thread per row is the initial deterministic reference GPU kernel.
    // Its row-wide reductions are intentionally not yet optimized.
    for(bool soft:{false,true}){
        s<<".visible .entry "<<(soft?"softmax_rows":"rmsnorm_rows")<<R"PTX((.param .u64 dst,.param .u64 src,.param .u64 weight,
    .param .u32 rows,.param .u32 width,.param .f32 epsilon){
    .reg .pred %p<4>;
    .reg .b32 %r<10>;
    .reg .b64 %d<10>;
    .reg .f32 %f<10>;
    ld.param.u64 %d0,[dst];
    ld.param.u64 %d1,[src];
    ld.param.u64 %d2,[weight];
    ld.param.u32 %r0,[rows];
    ld.param.u32 %r1,[width];
    ld.param.f32 %f9,[epsilon];
    mov.u32 %r2,%ctaid.x;
    mov.u32 %r3,%tid.x;
    mad.lo.u32 %r4,%r2,128,%r3;
    setp.ge.u32 %p0,%r4,%r0;
    @%p0 bra END;
    mul.lo.u32 %r5,%r4,%r1;
    mul.wide.u32 %d3,%r5,4;
    add.u64 %d4,%d1,%d3;
    add.u64 %d5,%d0,%d3;
    mov.u32 %r6,0;
)PTX";
        if(soft)s<<R"PTX(
    mov.f32 %f0,0fff800000;
MAXLOOP:
    mul.wide.u32 %d6,%r6,4;
    add.u64 %d7,%d4,%d6;
    ld.global.f32 %f1,[%d7];
    setp.gt.f32 %p1,%f1,%f0;
    @%p1 mov.f32 %f0,%f1;
    add.u32 %r6,%r6,1;
    setp.lt.u32 %p1,%r6,%r1;
    @%p1 bra MAXLOOP;
    mov.u32 %r6,0;
)PTX";
        s<<R"PTX(
    mov.f32 %f2,0f00000000;
ACCLOOP:
    mul.wide.u32 %d6,%r6,4;
    add.u64 %d7,%d4,%d6;
    ld.global.f32 %f1,[%d7];
)PTX";
        if(soft)s<<R"PTX(
    sub.rn.f32 %f1,%f1,%f0;
    mul.rn.f32 %f1,%f1,0f3fb8aa3b;
    ex2.approx.f32 %f1,%f1;
)PTX";
        else s<<"    mul.rn.f32 %f1,%f1,%f1;\n";
        s<<R"PTX(
    add.rn.f32 %f2,%f2,%f1;
    add.u32 %r6,%r6,1;
    setp.lt.u32 %p1,%r6,%r1;
    @%p1 bra ACCLOOP;
)PTX";
        if(!soft)s<<R"PTX(
    cvt.rn.f32.u32 %f3,%r1;
    div.rn.f32 %f2,%f2,%f3;
    add.rn.f32 %f2,%f2,%f9;
    sqrt.rn.f32 %f2,%f2;
    div.rn.f32 %f2,0f3f800000,%f2;
)PTX";
        s<<R"PTX(
    mov.u32 %r6,0;
OUTLOOP:
    mul.wide.u32 %d6,%r6,4;
    add.u64 %d7,%d4,%d6;
    ld.global.f32 %f1,[%d7];
)PTX";
        if(soft)s<<R"PTX(
    sub.rn.f32 %f1,%f1,%f0;
    mul.rn.f32 %f1,%f1,0f3fb8aa3b;
    ex2.approx.f32 %f1,%f1;
    div.rn.f32 %f1,%f1,%f2;
)PTX";
        else s<<R"PTX(
    mul.rn.f32 %f1,%f1,%f2;
    setp.eq.u64 %p2,%d2,0;
    @%p2 bra STORE;
    add.u64 %d8,%d2,%d6;
    ld.global.f32 %f4,[%d8];
    mul.rn.f32 %f1,%f1,%f4;
STORE:
)PTX";
        s<<R"PTX(
    add.u64 %d7,%d5,%d6;
    st.global.f32 [%d7],%f1;
    add.u32 %r6,%r6,1;
    setp.lt.u32 %p1,%r6,%r1;
    @%p1 bra OUTLOOP;
END:
    ret;
}
)PTX";
    }
    auto source=s.str();
    // Specialize only the trusted block address arithmetic; no user PTX.
    replace_quant_template(source,"mul.wide.u32 %rd3,%r4,144;","mul.wide.u32 %rd3,%r4,"+std::to_string(format.bytes)+";");
    replace_quant_template(source,"mul.wide.u32 %rd3,%r21,144;","mul.wide.u32 %rd3,%r21,"+std::to_string(format.bytes)+";");
    if(format.values==32){
        replace_quant_template(source,"shr.u32 %r4,%r3,8;","shr.u32 %r4,%r3,5;");
        replace_quant_template(source,"and.b32 %r8,%r3,255;","and.b32 %r8,%r3,31;");
        replace_quant_template(source,"shr.u32 %r20,%r2,8;","shr.u32 %r20,%r2,5;");
        replace_quant_template(source,"shr.u32 %r21,%r7,8;","shr.u32 %r21,%r7,5;");
        replace_quant_template(source,"and.b32 %r8,%r7,255;","and.b32 %r8,%r7,31;");
    }
    return source;
}
// Keep the projection output observable; the residual consumes the same
// rounded dot product directly, without rereading it from global memory.
inline std::string projection_residual_ptx(dtype type){
    auto source=transformer_ptx(type);
    auto begin=source.find(".visible .entry project_q4(");
    auto end=source.find(".visible .entry rope_pairs(",begin);
    if(begin==std::string::npos||end==std::string::npos)throw std::logic_error("projection PTX entry missing");
    auto entry=source.substr(begin,end-begin);
    replace_quant_template(entry,".entry project_q4(",".entry project_residual(");
    replace_quant_template(entry,".param .u32 k){",".param .u32 k,.param .u64 residual,.param .u64 output){");
    replace_quant_template(entry,"    st.global.f32 [%rd11],%f0;",R"PTX(
    st.global.f32 [%rd11],%f0;
    ld.param.u64 %rd12,[residual];
    ld.param.u64 %rd13,[output];
    mul.wide.u32 %rd14,%r3,4;
    add.u64 %rd12,%rd12,%rd14;
    add.u64 %rd13,%rd13,%rd14;
    ld.global.f32 %f1,[%rd12];
    add.rn.f32 %f0,%f1,%f0;
    st.global.f32 [%rd13],%f0;)PTX");
    return "\n.version 7.0\n.target sm_53\n.address_size 64\n"+entry;
}
}
