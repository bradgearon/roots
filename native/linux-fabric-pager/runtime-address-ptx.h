#pragma once
// Trusted descriptor-table kernels. Each descriptor is a 16-byte pair
// (native device address, u32 element count, reserved zero).
namespace roots::memory::address_batch {
inline constexpr const char* ptx=R"PTX(
.version 7.0
.target sm_52
.address_size 64
.visible .entry affine_table(.param .u64 table,.param .u32 mul,.param .u32 addend){
    .reg .pred %p;
    .reg .b32 %r<10>;
    .reg .b64 %d<8>;
    ld.param.u64 %d0,[table];
    ld.param.u32 %r0,[mul];
    ld.param.u32 %r1,[addend];
    mov.u32 %r2,%ctaid.y;
    mul.wide.u32 %d1,%r2,16;
    add.u64 %d2,%d0,%d1;
    ld.global.u64 %d3,[%d2];
    ld.global.u32 %r3,[%d2+8];
    mov.u32 %r4,%ctaid.x;
    mov.u32 %r5,%tid.x;
    mov.u32 %r6,%nctaid.x;
    mad.lo.u32 %r7,%r4,256,%r5;
    mul.lo.u32 %r8,%r6,256;
AFFINE_LOOP:
    setp.ge.u32 %p,%r7,%r3;
    @%p bra AFFINE_DONE;
    mul.wide.u32 %d4,%r7,4;
    add.u64 %d5,%d3,%d4;
    ld.global.u32 %r9,[%d5];
    mad.lo.u32 %r9,%r9,%r0,%r1;
    st.global.u32 [%d5],%r9;
    add.u32 %r7,%r7,%r8;
    bra AFFINE_LOOP;
AFFINE_DONE:
    ret;
}
.visible .entry sum_table(.param .u64 table,.param .u64 output){
    .reg .pred %p<4>;
    .reg .b32 %r<12>;
    .reg .b64 %d<16>;
    .shared .align 8 .b8 scratch[2048];
    ld.param.u64 %d0,[table];
    ld.param.u64 %d1,[output];
    mov.u32 %r0,%ctaid.y;
    mul.wide.u32 %d2,%r0,16;
    add.u64 %d3,%d0,%d2;
    ld.global.u64 %d4,[%d3];
    ld.global.u32 %r1,[%d3+8];
    mov.u32 %r2,%ctaid.x;
    mov.u32 %r3,%tid.x;
    mov.u32 %r4,%nctaid.x;
    mad.lo.u32 %r5,%r2,256,%r3;
    mul.lo.u32 %r6,%r4,256;
    mov.u64 %d5,0;
SUM_LOOP:
    setp.ge.u32 %p0,%r5,%r1;
    @%p0 bra SUM_STORE;
    mul.wide.u32 %d6,%r5,4;
    add.u64 %d7,%d4,%d6;
    ld.global.u32 %r7,[%d7];
    cvt.u64.u32 %d8,%r7;
    add.u64 %d5,%d5,%d8;
    add.u32 %r5,%r5,%r6;
    bra SUM_LOOP;
SUM_STORE:
    mov.u64 %d9,scratch;
    mul.wide.u32 %d10,%r3,8;
    add.u64 %d11,%d9,%d10;
    st.shared.u64 [%d11],%d5;
    bar.sync 0;
    mov.u32 %r8,128;
SUM_REDUCE:
    setp.ge.u32 %p1,%r3,%r8;
    @%p1 bra SUM_BARRIER;
    mul.wide.u32 %d12,%r8,8;
    add.u64 %d13,%d11,%d12;
    ld.shared.u64 %d14,[%d13];
    ld.shared.u64 %d15,[%d11];
    add.u64 %d15,%d15,%d14;
    st.shared.u64 [%d11],%d15;
SUM_BARRIER:
    bar.sync 0;
    shr.u32 %r8,%r8,1;
    setp.ne.u32 %p2,%r8,0;
    @%p2 bra SUM_REDUCE;
    setp.ne.u32 %p3,%r3,0;
    @%p3 bra SUM_DONE;
    ld.shared.u64 %d14,[%d11];
    atom.global.add.u64 %d15,[%d1],%d14;
SUM_DONE:
    ret;
}
.visible .entry affine_register(.param .u64 table,.param .u64 operand,.param .u32 mode){
    .reg .pred %p,%multiply;
    .reg .b32 %r<10>;
    .reg .b64 %d<8>;
    ld.param.u64 %d0,[table];
    ld.param.u64 %d6,[operand];
    ld.param.u32 %r0,[mode];
    ld.global.u32 %r1,[%d6];
    setp.eq.u32 %multiply,%r0,2;
    selp.u32 %r0,%r1,1,%multiply;
    selp.u32 %r1,0,%r1,%multiply;
    mov.u32 %r2,%ctaid.y;
    mul.wide.u32 %d1,%r2,16;
    add.u64 %d2,%d0,%d1;
    ld.global.u64 %d3,[%d2];
    ld.global.u32 %r3,[%d2+8];
    mov.u32 %r4,%ctaid.x;
    mov.u32 %r5,%tid.x;
    mov.u32 %r6,%nctaid.x;
    mad.lo.u32 %r7,%r4,256,%r5;
    mul.lo.u32 %r8,%r6,256;
REG_AFFINE_LOOP:
    setp.ge.u32 %p,%r7,%r3;
    @%p bra REG_AFFINE_DONE;
    mul.wide.u32 %d4,%r7,4;
    add.u64 %d5,%d3,%d4;
    ld.global.u32 %r9,[%d5];
    mad.lo.u32 %r9,%r9,%r0,%r1;
    st.global.u32 [%d5],%r9;
    add.u32 %r7,%r7,%r8;
    bra REG_AFFINE_LOOP;
REG_AFFINE_DONE:
    ret;
}
.visible .entry add_register(.param .u64 dst,.param .u64 lhs,.param .u64 rhs){
    .reg .b64 %d<7>;
    ld.param.u64 %d0,[dst];
    ld.param.u64 %d1,[lhs];
    ld.param.u64 %d2,[rhs];
    ld.global.u64 %d3,[%d1];
    ld.global.u64 %d4,[%d2];
    add.u64 %d5,%d3,%d4;
    st.global.u64 [%d0],%d5;
    ret;
}
)PTX";
}
