#pragma once
// CUDA driver JIT only. Row-major f16 A/B, f32 C, overwrite C.
// Four independent warps per block; one 16x16 output tile per warp.
namespace roots::memory::assembly {
inline constexpr char matrix_tensor_ptx[]=R"PTX(
.version 7.0
.target sm_70
.address_size 64
.visible .entry matrix_tensor(
    .param .u64 a,.param .u64 b,.param .u64 c,
    .param .u32 m,.param .u32 n,.param .u32 k) {
    .reg .pred %p<2>;
    .reg .b32 %r<20>;
    .reg .b64 %d<12>;
    .reg .b32 %a<8>;
    .reg .b32 %b<8>;
    .reg .f32 %f<8>;
    ld.param.u64 %d0,[a];
    ld.param.u64 %d1,[b];
    ld.param.u64 %d2,[c];
    ld.param.u32 %r0,[m];
    ld.param.u32 %r1,[n];
    ld.param.u32 %r2,[k];
    mov.u32 %r3,%ctaid.x;
    mov.u32 %r4,%tid.x;
    shr.u32 %r4,%r4,5;
    mad.lo.u32 %r5,%r3,4,%r4;
    shr.u32 %r6,%r1,4;
    shr.u32 %r7,%r0,4;
    mul.lo.u32 %r8,%r6,%r7;
    setp.ge.u32 %p0,%r5,%r8;
    @%p0 bra DONE;
    div.u32 %r9,%r5,%r6;
    rem.u32 %r10,%r5,%r6;
    shl.b32 %r9,%r9,4;
    shl.b32 %r10,%r10,4;
    mov.f32 %f0,0f00000000;
    mov.f32 %f1,0f00000000;
    mov.f32 %f2,0f00000000;
    mov.f32 %f3,0f00000000;
    mov.f32 %f4,0f00000000;
    mov.f32 %f5,0f00000000;
    mov.f32 %f6,0f00000000;
    mov.f32 %f7,0f00000000;
    mov.u32 %r11,0;
LOOP:
    mad.lo.u32 %r12,%r9,%r2,%r11;
    mad.lo.u32 %r13,%r11,%r1,%r10;
    mul.wide.u32 %d3,%r12,2;
    mul.wide.u32 %d4,%r13,2;
    add.u64 %d5,%d0,%d3;
    add.u64 %d6,%d1,%d4;
    wmma.load.a.sync.aligned.row.m16n16k16.global.f16 {%a0,%a1,%a2,%a3,%a4,%a5,%a6,%a7},[%d5],%r2;
    wmma.load.b.sync.aligned.row.m16n16k16.global.f16 {%b0,%b1,%b2,%b3,%b4,%b5,%b6,%b7},[%d6],%r1;
    wmma.mma.sync.aligned.row.row.m16n16k16.f32.f32 {%f0,%f1,%f2,%f3,%f4,%f5,%f6,%f7},{%a0,%a1,%a2,%a3,%a4,%a5,%a6,%a7},{%b0,%b1,%b2,%b3,%b4,%b5,%b6,%b7},{%f0,%f1,%f2,%f3,%f4,%f5,%f6,%f7};
    add.u32 %r11,%r11,16;
    setp.lt.u32 %p1,%r11,%r2;
    @%p1 bra LOOP;
    mad.lo.u32 %r14,%r9,%r1,%r10;
    mul.wide.u32 %d7,%r14,4;
    add.u64 %d8,%d2,%d7;
    wmma.store.d.sync.aligned.row.m16n16k16.global.f32 [%d8],{%f0,%f1,%f2,%f3,%f4,%f5,%f6,%f7},%r1;
DONE:
    ret;
}
)PTX";

// Deliberately simple correctness fallback for untiled shapes or unsupported WMMA.
// This stays on the same GPU and never stages the operand matrices on the CPU.
inline constexpr char matrix_scalar_ptx[]=R"PTX(
.version 7.0
.target sm_53
.address_size 64
.visible .entry matrix_scalar(
    .param .u64 a,.param .u64 b,.param .u64 c,
    .param .u32 m,.param .u32 n,.param .u32 k) {
    .reg .pred %p<2>;
    .reg .b32 %r<16>;
    .reg .b64 %d<12>;
    .reg .b16 %h<2>;
    .reg .f32 %f<3>;
    ld.param.u64 %d0,[a];
    ld.param.u64 %d1,[b];
    ld.param.u64 %d2,[c];
    ld.param.u32 %r0,[m];
    ld.param.u32 %r1,[n];
    ld.param.u32 %r2,[k];
    mov.u32 %r3,%ctaid.x;
    mov.u32 %r4,%ntid.x;
    mov.u32 %r5,%tid.x;
    mad.lo.u32 %r6,%r3,%r4,%r5;
    mul.lo.u32 %r7,%r0,%r1;
    setp.ge.u32 %p0,%r6,%r7;
    @%p0 bra DONE;
    div.u32 %r8,%r6,%r1;
    rem.u32 %r9,%r6,%r1;
    mov.u32 %r10,0;
    mov.f32 %f0,0f00000000;
LOOP:
    mad.lo.u32 %r11,%r8,%r2,%r10;
    mad.lo.u32 %r12,%r10,%r1,%r9;
    mul.wide.u32 %d3,%r11,2;
    mul.wide.u32 %d4,%r12,2;
    add.u64 %d5,%d0,%d3;
    add.u64 %d6,%d1,%d4;
    ld.global.b16 %h0,[%d5];
    ld.global.b16 %h1,[%d6];
    cvt.f32.f16 %f1,%h0;
    cvt.f32.f16 %f2,%h1;
    fma.rn.f32 %f0,%f1,%f2,%f0;
    add.u32 %r10,%r10,1;
    setp.lt.u32 %p1,%r10,%r2;
    @%p1 bra LOOP;
    mul.wide.u32 %d7,%r6,4;
    add.u64 %d8,%d2,%d7;
    st.global.f32 [%d8],%f0;
DONE:
    ret;
}
)PTX";
}
