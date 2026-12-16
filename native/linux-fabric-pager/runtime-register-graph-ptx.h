#pragma once
namespace roots::memory::register_graph {
// 32-byte descriptor: pointer, words, op, mul, add/expected, slot, reserved.
// op 0 affine, 1 fill, 2 reduce, 3 affine+reduce, 4 add-reg, 5 mul-reg, 6 add-u64.
inline constexpr const char* ptx=R"PTX(
.version 7.0
.target sm_52
.address_size 64
.visible .entry graph_stage(.param .u64 table,.param .u64 results){
    .reg .pred %p<13>;
    .reg .b32 %r<20>;
    .reg .b64 %d<20>;
    .shared .align 8 .b8 scratch[2048];
    ld.param.u64 %d0,[table];
    ld.param.u64 %d1,[results];
    mov.u32 %r0,%ctaid.y;
    mul.wide.u32 %d2,%r0,32;
    add.u64 %d3,%d0,%d2;
    ld.global.u64 %d4,[%d3];
    ld.global.u32 %r1,[%d3+8];
    ld.global.u32 %r2,[%d3+12];
    ld.global.u32 %r3,[%d3+16];
    ld.global.u32 %r4,[%d3+20];
    ld.global.u32 %r5,[%d3+24];
    mov.u32 %r6,%ctaid.x;
    mov.u32 %r7,%tid.x;
    mov.u32 %r8,%nctaid.x;
    mad.lo.u32 %r9,%r6,256,%r7;
    mul.lo.u32 %r10,%r8,256;
    mov.u64 %d5,0;
    setp.eq.u32 %p8,%r2,6;
    @%p8 bra REG_ADD;
    setp.eq.u32 %p0,%r2,1;
    setp.ne.u32 %p1,%r2,2;
    setp.eq.u32 %p12,%r2,3;
    setp.eq.u32 %p9,%r2,4;
    setp.eq.u32 %p10,%r2,5;
    or.pred %p11,%p9,%p10;
    @!%p11 bra ITEM;
    mul.wide.u32 %d18,%r5,8;
    add.u64 %d19,%d1,%d18;
    ld.global.u32 %r13,[%d19];
    selp.u32 %r3,%r13,1,%p10;
    selp.u32 %r4,0,%r13,%p10;
ITEM:
    setp.ge.u32 %p3,%r9,%r1;
    @%p3 bra ITEMS_DONE;
    mul.wide.u32 %d6,%r9,4;
    add.u64 %d7,%d4,%d6;
    @%p0 bra FILL;
    ld.global.u32 %r11,[%d7];
    @!%p1 bra ACCUMULATE;
    mad.lo.u32 %r11,%r11,%r3,%r4;
    st.global.u32 [%d7],%r11;
    @%p12 bra ACCUMULATE;
    bra NEXT;
FILL:
    st.global.u32 [%d7],%r4;
    bra NEXT;
ACCUMULATE:
    cvt.u64.u32 %d8,%r11;
    add.u64 %d5,%d5,%d8;
NEXT:
    add.u32 %r9,%r9,%r10;
    bra ITEM;
ITEMS_DONE:
    @%p12 bra REDUCE_BEGIN;
    @%p1 bra FINISH;
REDUCE_BEGIN:
    mov.u64 %d9,scratch;
    mul.wide.u32 %d10,%r7,8;
    add.u64 %d11,%d9,%d10;
    st.shared.u64 [%d11],%d5;
    bar.sync 0;
    mov.u32 %r12,128;
REDUCE:
    setp.ge.u32 %p5,%r7,%r12;
    @%p5 bra BARRIER;
    mul.wide.u32 %d12,%r12,8;
    add.u64 %d13,%d11,%d12;
    ld.shared.u64 %d14,[%d13];
    ld.shared.u64 %d15,[%d11];
    add.u64 %d15,%d15,%d14;
    st.shared.u64 [%d11],%d15;
BARRIER:
    bar.sync 0;
    shr.u32 %r12,%r12,1;
    setp.ne.u32 %p6,%r12,0;
    @%p6 bra REDUCE;
    setp.ne.u32 %p7,%r7,0;
    @%p7 bra FINISH;
    ld.shared.u64 %d14,[%d11];
    mul.wide.u32 %d16,%r5,8;
    add.u64 %d17,%d1,%d16;
    atom.global.add.u64 %d15,[%d17],%d14;
    bra FINISH;
REG_ADD:
    or.b32 %r14,%r6,%r7;
    setp.ne.u32 %p8,%r14,0;
    @%p8 bra FINISH;
    mul.wide.u32 %d6,%r3,8;
    mul.wide.u32 %d7,%r4,8;
    mul.wide.u32 %d8,%r5,8;
    add.u64 %d6,%d1,%d6;
    add.u64 %d7,%d1,%d7;
    add.u64 %d8,%d1,%d8;
    ld.global.u64 %d9,[%d6];
    ld.global.u64 %d10,[%d7];
    add.u64 %d11,%d9,%d10;
    st.global.u64 [%d8],%d11;
FINISH:
    ret;
}
)PTX";
}
