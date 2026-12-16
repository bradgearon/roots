#pragma once
#include "tensor-transformer-ptx.h"
namespace roots::memory::compute::tensor::cuda_detail {
// Reuse one decoded weight across a tile of activation rows, no global
// decompression. The one-row specialization preserves the generic fallback.
inline std::string tiled_projection_ptx(dtype type,unsigned tile){
    if(tile!=1&&tile!=4&&tile!=8&&tile!=16)throw std::invalid_argument("packed projection tile");
    auto fmt=format_of(type);
    std::ostringstream s;
    s<<".version 7.0\n.target "<<(tile>4?"sm_70":"sm_53")<<"\n.address_size 64\n";
    s<<R"PTX(
.visible .entry project_tiled(.param .u64 dst,.param .u64 src,.param .u64 weights,
    .param .u32 m,.param .u32 n,.param .u32 k,.param .u32 first){
    .reg .pred %p<8>;
    .reg .b32 %r<32>;
    .reg .b64 %rd<20>;
    .reg .b16 %h<2>;
    .reg .f32 %f<24>;
)PTX";
    s<<"    .shared .align 4 .b8 scratch["<<tile*512<<"];\n";
    s<<R"PTX(
    ld.param.u64 %rd0,[dst];
    ld.param.u64 %rd1,[src];
    ld.param.u64 %rd2,[weights];
    ld.param.u32 %r0,[m];
    ld.param.u32 %r1,[n];
    ld.param.u32 %r2,[k];
    ld.param.u32 %r3,[first];
    mov.u32 %r4,%ctaid.x;
    add.u32 %r3,%r3,%r4;
    mov.u32 %r4,%tid.x;
    div.u32 %r5,%r3,%r1;
    rem.u32 %r6,%r3,%r1;
)PTX";
    s<<"    mul.lo.u32 %r5,%r5,"<<tile<<";\n";
    for(unsigned i=0;i<tile;++i)s<<"    mov.f32 %f"<<8+i<<",0f00000000;\n";
    s<<"    shr.u32 %r20,%r2,"<<(fmt.values==32?5:8)<<";\n";
    s<<R"PTX(
    mul.lo.u32 %r20,%r20,%r6;
    mov.u32 %r7,%r4;
DOT_LOOP:
    setp.ge.u32 %p0,%r7,%r2;
    @%p0 bra DOT_STORE;
)PTX";
    s<<"    shr.u32 %r21,%r7,"<<(fmt.values==32?5:8)<<";\n";
    s<<"    and.b32 %r8,%r7,"<<fmt.values-1<<";\n";
    s<<"    add.u32 %r21,%r21,%r20;\n    mul.wide.u32 %rd3,%r21,"<<fmt.bytes<<";\n    add.u64 %rd4,%rd2,%rd3;\n";
    s<<packed_decoder(type);
    for(unsigned i=0;i<tile;++i){
        s<<"    add.u32 %r19,%r5,"<<i<<";\n    setp.ge.u32 %p3,%r19,%r0;\n    @%p3 bra SKIP_"<<i<<";\n";
        s<<R"PTX(
    mad.lo.u32 %r21,%r19,%r2,%r7;
    mul.wide.u32 %rd7,%r21,4;
    add.u64 %rd7,%rd1,%rd7;
    ld.global.f32 %f1,[%rd7];
)PTX";
        s<<"    fma.rn.f32 %f"<<8+i<<",%f1,%f2,%f"<<8+i<<";\nSKIP_"<<i<<":\n";
    }
    s<<R"PTX(
    add.u32 %r7,%r7,128;
    bra DOT_LOOP;
DOT_STORE:
    mov.u64 %rd8,scratch;
    mul.wide.u32 %rd9,%r4,4;
    add.u64 %rd9,%rd8,%rd9;
)PTX";
    if(tile<=4)for(unsigned i=0;i<tile;++i)s<<"    st.shared.f32 [%rd9+"<<i*512<<"],%f"<<8+i<<";\n";
    if(tile<=4){
    s<<R"PTX(
    bar.sync 0;
    mov.u32 %r22,64;
DOT_REDUCE:
    setp.ge.u32 %p3,%r4,%r22;
    @%p3 bra DOT_SYNC;
    add.u32 %r23,%r4,%r22;
    mul.wide.u32 %rd10,%r23,4;
    add.u64 %rd10,%rd8,%rd10;
)PTX";
    for(unsigned i=0;i<tile;++i)s<<"    ld.shared.f32 %f0,[%rd9+"<<i*512<<"];\n    ld.shared.f32 %f1,[%rd10+"<<i*512<<"];\n    add.rn.f32 %f0,%f0,%f1;\n    st.shared.f32 [%rd9+"<<i*512<<"],%f0;\n";
    s<<R"PTX(
DOT_SYNC:
    bar.sync 0;
    shr.u32 %r22,%r22,1;
    setp.ne.u32 %p4,%r22,0;
    @%p4 bra DOT_REDUCE;
    setp.ne.u32 %p3,%r4,0;
    @%p3 bra DOT_DONE;
)PTX";

    }else{
        // Reduce four warps using shuffles, then combine their lane-0
        // partials. All 128 lanes participate; no divergent shuffle masks.
        s<<"    and.b32 %r24,%r4,31;\n    shr.u32 %r25,%r4,5;\n    setp.eq.u32 %p5,%r24,0;\n";
        s<<"    mul.wide.u32 %rd12,%r25,4;\n    add.u64 %rd12,%rd8,%rd12;\n";
        for(unsigned i=0;i<tile;++i){
            for(unsigned delta:{16u,8u,4u,2u,1u})
                s<<"    shfl.sync.bfly.b32 %f0,%f"<<8+i<<","<<delta<<",31,0xffffffff;\n    add.rn.f32 %f"<<8+i<<",%f"<<8+i<<",%f0;\n";
            s<<"    @%p5 st.shared.f32 [%rd12+"<<i*512<<"],%f"<<8+i<<";\n";
        }
        s<<"    bar.sync 0;\n    setp.ne.u32 %p3,%r4,0;\n    @%p3 bra DOT_DONE;\n";
        for(unsigned i=0;i<tile;++i){
            s<<"    ld.shared.f32 %f0,[%rd8+"<<i*512<<"];\n    ld.shared.f32 %f1,[%rd8+"<<i*512+4<<"];\n    ld.shared.f32 %f2,[%rd8+"<<i*512+8<<"];\n    ld.shared.f32 %f3,[%rd8+"<<i*512+12<<"];\n    add.rn.f32 %f0,%f0,%f1;\n    add.rn.f32 %f2,%f2,%f3;\n    add.rn.f32 %f0,%f0,%f2;\n    st.shared.f32 [%rd8+"<<i*512<<"],%f0;\n";
        }
    }
    for(unsigned i=0;i<tile;++i){
        s<<"    add.u32 %r19,%r5,"<<i<<";\n    setp.ge.u32 %p3,%r19,%r0;\n    @%p3 bra OUT_"<<i<<";\n";
        s<<"    mad.lo.u32 %r21,%r19,%r1,%r6;\n    mul.wide.u32 %rd11,%r21,4;\n    add.u64 %rd11,%rd0,%rd11;\n    ld.shared.f32 %f0,[%rd9+"<<i*512<<"];\n    st.global.f32 [%rd11],%f0;\nOUT_"<<i<<":\n";
    }
    s<<"DOT_DONE:\n    ret;\n}\n";return s.str();
}
// Explicit reduced-precision path: one warp per 16x16 output tile.
// A and packed B are converted to FP16 in a 1 KiB shared tile. FP32
// accumulation is kept in WMMA fragments. No global expanded weights.
inline std::string packed_wmma_ptx(dtype type){
    auto fmt=format_of(type);std::ostringstream s;
    s<<R"PTX(
.version 7.0
.target sm_70
.address_size 64
.visible .entry project_wmma(.param .u64 dst,.param .u64 src,.param .u64 weights,
    .param .u32 m,.param .u32 n,.param .u32 k,.param .u32 first){
    .reg .pred %p<8>;
    .reg .b32 %r<40>;
    .reg .b64 %rd<20>;
    .reg .b16 %h<3>;
    .reg .f32 %f<16>;
    .reg .b32 %a<8>;
    .reg .b32 %b<8>;
    .reg .f32 %acc<8>;
    .shared .align 32 .b8 tile_a[512];
    .shared .align 32 .b8 tile_b[512];
    ld.param.u64 %rd0,[dst];
    ld.param.u64 %rd1,[src];
    ld.param.u64 %rd2,[weights];
    ld.param.u32 %r0,[m];
    ld.param.u32 %r1,[n];
    ld.param.u32 %r2,[k];
    ld.param.u32 %r3,[first];
    mov.u32 %r4,%ctaid.x;
    add.u32 %r3,%r3,%r4;
    mov.u32 %r4,%tid.x;
    shr.u32 %r5,%r1,4;
    div.u32 %r6,%r3,%r5;
    rem.u32 %r7,%r3,%r5;
    shl.b32 %r6,%r6,4;
    shl.b32 %r7,%r7,4;
    mov.u32 %r19,0;
    mov.u64 %rd8,tile_a;
    mov.u64 %rd9,tile_b;
)PTX";
    for(unsigned i=0;i<8;++i)s<<"    mov.f32 %acc"<<i<<",0f00000000;\n";
    s<<R"PTX(
K_TILE:
    mov.u32 %r20,%r4;
LOAD_TILE:
    shr.u32 %r21,%r20,4;
    and.b32 %r22,%r20,15;
    add.u32 %r23,%r19,%r22;
    add.u32 %r24,%r6,%r21;
    mad.lo.u32 %r25,%r24,%r2,%r23;
    mul.wide.u32 %rd10,%r25,4;
    add.u64 %rd10,%rd1,%rd10;
    ld.global.f32 %f0,[%rd10];
    cvt.rn.f16.f32 %h2,%f0;
    mul.wide.u32 %rd11,%r20,2;
    add.u64 %rd12,%rd8,%rd11;
    st.shared.b16 [%rd12],%h2;
    add.u32 %r24,%r7,%r21;
    mad.lo.u32 %r25,%r24,%r2,%r23;
)PTX";
    s<<"    shr.u32 %r26,%r25,"<<(fmt.values==32?5:8)<<";\n    and.b32 %r8,%r25,"<<fmt.values-1<<";\n    mul.wide.u32 %rd3,%r26,"<<fmt.bytes<<";\n    add.u64 %rd4,%rd2,%rd3;\n";
    s<<packed_decoder(type);
    s<<R"PTX(
    cvt.rn.f16.f32 %h2,%f2;
    add.u64 %rd12,%rd9,%rd11;
    st.shared.b16 [%rd12],%h2;
    add.u32 %r20,%r20,32;
    setp.lt.u32 %p3,%r20,256;
    @%p3 bra LOAD_TILE;
    bar.sync 0;
    wmma.load.a.sync.aligned.row.m16n16k16.shared.f16 {%a0,%a1,%a2,%a3,%a4,%a5,%a6,%a7},[%rd8],16;
    wmma.load.b.sync.aligned.col.m16n16k16.shared.f16 {%b0,%b1,%b2,%b3,%b4,%b5,%b6,%b7},[%rd9],16;
    wmma.mma.sync.aligned.row.col.m16n16k16.f32.f32 {%acc0,%acc1,%acc2,%acc3,%acc4,%acc5,%acc6,%acc7},{%a0,%a1,%a2,%a3,%a4,%a5,%a6,%a7},{%b0,%b1,%b2,%b3,%b4,%b5,%b6,%b7},{%acc0,%acc1,%acc2,%acc3,%acc4,%acc5,%acc6,%acc7};
    bar.sync 0;
    add.u32 %r19,%r19,16;
    setp.lt.u32 %p3,%r19,%r2;
    @%p3 bra K_TILE;
    mad.lo.u32 %r25,%r6,%r1,%r7;
    mul.wide.u32 %rd13,%r25,4;
    add.u64 %rd13,%rd0,%rd13;
    wmma.store.d.sync.aligned.row.m16n16k16.global.f32 [%rd13],{%acc0,%acc1,%acc2,%acc3,%acc4,%acc5,%acc6,%acc7},%r1;
    ret;
}
)PTX";return s.str();
}
// Two warps compute adjacent token tiles and share a single decoded B tile.
// Each K step loads 32x16 A and 16x16 B cooperatively.
inline std::string shared_wmma_ptx(dtype type){
    auto fmt=format_of(type);std::ostringstream s;
    s<<R"PTX(
.version 7.0
.target sm_70
.address_size 64
.visible .entry project_wmma_shared(.param .u64 dst,.param .u64 src,.param .u64 weights,
    .param .u32 m,.param .u32 n,.param .u32 k,.param .u32 first){
    .reg .pred %p<8>;
    .reg .b32 %r<40>;
    .reg .b64 %rd<24>;
    .reg .b16 %h<3>;
    .reg .f32 %f<16>;
    .reg .b32 %a<8>;
    .reg .b32 %b<8>;
    .reg .f32 %acc<8>;
    .shared .align 32 .b8 tile_a[1024];
    .shared .align 32 .b8 tile_b[512];
    ld.param.u64 %rd0,[dst];
    ld.param.u64 %rd1,[src];
    ld.param.u64 %rd2,[weights];
    ld.param.u32 %r0,[m];
    ld.param.u32 %r1,[n];
    ld.param.u32 %r2,[k];
    ld.param.u32 %r3,[first];
    mov.u32 %r4,%ctaid.x;
    add.u32 %r3,%r3,%r4;
    mov.u32 %r4,%tid.x;
    shr.u32 %r5,%r1,4;
    div.u32 %r6,%r3,%r5;
    rem.u32 %r7,%r3,%r5;
    shl.b32 %r6,%r6,5;
    shl.b32 %r7,%r7,4;
    mov.u32 %r19,0;
    mov.u64 %rd8,tile_a;
    mov.u64 %rd9,tile_b;
    shr.u32 %r27,%r4,5;
    mul.wide.u32 %rd15,%r27,512;
    add.u64 %rd15,%rd8,%rd15;
)PTX";
    for(unsigned i=0;i<8;++i)s<<"    mov.f32 %acc"<<i<<",0f00000000;\n";
    s<<R"PTX(
K_TILE:
    mov.u32 %r20,%r4;
LOAD_A:
    shr.u32 %r21,%r20,4;
    and.b32 %r22,%r20,15;
    add.u32 %r23,%r19,%r22;
    add.u32 %r24,%r6,%r21;
    mad.lo.u32 %r25,%r24,%r2,%r23;
    mul.wide.u32 %rd10,%r25,4;
    add.u64 %rd10,%rd1,%rd10;
    ld.global.f32 %f0,[%rd10];
    cvt.rn.f16.f32 %h2,%f0;
    mul.wide.u32 %rd11,%r20,2;
    add.u64 %rd12,%rd8,%rd11;
    st.shared.b16 [%rd12],%h2;
    add.u32 %r20,%r20,64;
    setp.lt.u32 %p3,%r20,512;
    @%p3 bra LOAD_A;
    mov.u32 %r20,%r4;
LOAD_B:
    shr.u32 %r21,%r20,4;
    and.b32 %r22,%r20,15;
    add.u32 %r23,%r19,%r22;
    add.u32 %r24,%r7,%r21;
    mad.lo.u32 %r25,%r24,%r2,%r23;
    mul.wide.u32 %rd11,%r20,2;
)PTX";
    s<<"    shr.u32 %r26,%r25,"<<(fmt.values==32?5:8)<<";\n    and.b32 %r8,%r25,"<<fmt.values-1<<";\n    mul.wide.u32 %rd3,%r26,"<<fmt.bytes<<";\n    add.u64 %rd4,%rd2,%rd3;\n";
    s<<packed_decoder(type);
    s<<R"PTX(
    cvt.rn.f16.f32 %h2,%f2;
    add.u64 %rd12,%rd9,%rd11;
    st.shared.b16 [%rd12],%h2;
    add.u32 %r20,%r20,64;
    setp.lt.u32 %p3,%r20,256;
    @%p3 bra LOAD_B;
    bar.sync 0;
    wmma.load.a.sync.aligned.row.m16n16k16.shared.f16 {%a0,%a1,%a2,%a3,%a4,%a5,%a6,%a7},[%rd15],16;
    wmma.load.b.sync.aligned.col.m16n16k16.shared.f16 {%b0,%b1,%b2,%b3,%b4,%b5,%b6,%b7},[%rd9],16;
    wmma.mma.sync.aligned.row.col.m16n16k16.f32.f32 {%acc0,%acc1,%acc2,%acc3,%acc4,%acc5,%acc6,%acc7},{%a0,%a1,%a2,%a3,%a4,%a5,%a6,%a7},{%b0,%b1,%b2,%b3,%b4,%b5,%b6,%b7},{%acc0,%acc1,%acc2,%acc3,%acc4,%acc5,%acc6,%acc7};
    bar.sync 0;
    add.u32 %r19,%r19,16;
    setp.lt.u32 %p3,%r19,%r2;
    @%p3 bra K_TILE;
    mad.lo.u32 %r24,%r27,16,%r6;
    mad.lo.u32 %r25,%r24,%r1,%r7;
    mul.wide.u32 %rd13,%r25,4;
    add.u64 %rd13,%rd0,%rd13;
    wmma.store.d.sync.aligned.row.m16n16k16.global.f32 [%rd13],{%acc0,%acc1,%acc2,%acc3,%acc4,%acc5,%acc6,%acc7},%r1;
    ret;
}
)PTX";return s.str();
}
// A block per row, parallel max / sum reduction. All threads participate
// in barriers even for widths below the block size. In-place output waits
// until the final reduction has read all source elements.
inline std::string parallel_rows_ptx(){
    std::ostringstream s;s<<".version 7.0\n.target sm_53\n.address_size 64\n";
    for(bool soft:{false,true}){
        s<<".visible .entry "<<(soft?"softmax_parallel":"rmsnorm_parallel")<<R"PTX((.param .u64 dst,.param .u64 src,.param .u64 weight,
    .param .u32 rows,.param .u32 width,.param .f32 epsilon){
    .reg .pred %p<5>;
    .reg .b32 %r<12>;
    .reg .b64 %d<12>;
    .reg .f32 %f<12>;
    .shared .align 4 .b8 scratch[1024];
    ld.param.u64 %d0,[dst];
    ld.param.u64 %d1,[src];
    ld.param.u64 %d2,[weight];
    ld.param.u32 %r0,[rows];
    ld.param.u32 %r1,[width];
    ld.param.f32 %f9,[epsilon];
    mov.u32 %r2,%ctaid.x;
    mov.u32 %r3,%tid.x;
    mul.lo.u32 %r4,%r2,%r1;
    mul.wide.u32 %d3,%r4,4;
    add.u64 %d4,%d1,%d3;
    add.u64 %d5,%d0,%d3;
    mov.u64 %d8,scratch;
    mul.wide.u32 %d9,%r3,4;
    add.u64 %d9,%d8,%d9;
)PTX";
        auto scan=[&](const char* label,bool max){
            s<<"    mov.u32 %r5,%r3;\n    mov.f32 %f2,"<<(max?"0fff800000":"0f00000000")<<";\n"<<label<<"_SCAN:\n";
            s<<"    setp.ge.u32 %p0,%r5,%r1;\n    @%p0 bra "<<label<<"_PART;\n";
            s<<R"PTX(
    mul.wide.u32 %d6,%r5,4;
    add.u64 %d7,%d4,%d6;
    ld.global.f32 %f1,[%d7];
)PTX";
            if(max)s<<"    max.f32 %f2,%f2,%f1;\n";
            else if(soft)s<<"    sub.rn.f32 %f1,%f1,%f0;\n    mul.rn.f32 %f1,%f1,0f3fb8aa3b;\n    ex2.approx.f32 %f1,%f1;\n    add.rn.f32 %f2,%f2,%f1;\n";
            else s<<"    mul.rn.f32 %f1,%f1,%f1;\n    add.rn.f32 %f2,%f2,%f1;\n";
            s<<"    add.u32 %r5,%r5,256;\n    bra "<<label<<"_SCAN;\n"<<label<<"_PART:\n";
            s<<"    st.shared.f32 [%d9],%f2;\n    bar.sync 0;\n    mov.u32 %r6,128;\n"<<label<<"_TREE:\n";
            s<<"    setp.ge.u32 %p1,%r3,%r6;\n    @%p1 bra "<<label<<"_SYNC;\n";
            s<<R"PTX(
    add.u32 %r7,%r3,%r6;
    mul.wide.u32 %d10,%r7,4;
    add.u64 %d10,%d8,%d10;
    ld.shared.f32 %f2,[%d9];
    ld.shared.f32 %f3,[%d10];
)PTX";
            s<<"    "<<(max?"max.f32":"add.rn.f32")<<" %f2,%f2,%f3;\n    st.shared.f32 [%d9],%f2;\n"<<label<<"_SYNC:\n";
            s<<"    bar.sync 0;\n    shr.u32 %r6,%r6,1;\n    setp.ne.u32 %p2,%r6,0;\n    @%p2 bra "<<label<<"_TREE;\n";
            s<<"    ld.shared.f32 "<<(max?"%f0":"%f2")<<",[%d8];\n    bar.sync 0;\n";
        };
        if(soft)scan("MAX",true);
        scan("SUM",false);
        if(!soft)s<<R"PTX(
    cvt.rn.f32.u32 %f3,%r1;
    div.rn.f32 %f2,%f2,%f3;
    add.rn.f32 %f2,%f2,%f9;
    sqrt.rn.f32 %f2,%f2;
    div.rn.f32 %f2,0f3f800000,%f2;
)PTX";
        s<<R"PTX(
    mov.u32 %r5,%r3;
OUT_LOOP:
    setp.ge.u32 %p0,%r5,%r1;
    @%p0 bra OUT_DONE;
    mul.wide.u32 %d6,%r5,4;
    add.u64 %d7,%d4,%d6;
    ld.global.f32 %f1,[%d7];
)PTX";
        if(soft)s<<"    sub.rn.f32 %f1,%f1,%f0;\n    mul.rn.f32 %f1,%f1,0f3fb8aa3b;\n    ex2.approx.f32 %f1,%f1;\n    div.rn.f32 %f1,%f1,%f2;\n";
        else s<<"    mul.rn.f32 %f1,%f1,%f2;\n    setp.eq.u64 %p3,%d2,0;\n    @%p3 bra OUT_STORE;\n    add.u64 %d7,%d2,%d6;\n    ld.global.f32 %f3,[%d7];\n    mul.rn.f32 %f1,%f1,%f3;\nOUT_STORE:\n";
        s<<"    add.u64 %d7,%d5,%d6;\n    st.global.f32 [%d7],%f1;\n    add.u32 %r5,%r5,256;\n    bra OUT_LOOP;\nOUT_DONE:\n    ret;\n}\n";
    }
    return s.str();
}
}
