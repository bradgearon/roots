#pragma once
namespace roots::memory::mixed_batch {
// 32-byte descriptor: pointer, words, op, mul, add/expected, slot, reserved.
// op 0 affine, 1 fill, 2 sum, 3 count mismatches.
inline constexpr const char* ptx=R"PTX(
.version 7.0
.target sm_52
.address_size 64
.visible .entry mixed_table(.param .u64 table,.param .u64 results){
    .reg .pred %p<8>;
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
    setp.eq.u32 %p0,%r2,1;
    setp.lt.u32 %p1,%r2,2;
    setp.eq.u32 %p2,%r2,3;
ITEM:
    setp.ge.u32 %p3,%r9,%r1;
    @%p3 bra ITEMS_DONE;
    mul.wide.u32 %d6,%r9,4;
    add.u64 %d7,%d4,%d6;
    @%p0 bra FILL;
    ld.global.u32 %r11,[%d7];
    @!%p1 bra READ;
    mad.lo.u32 %r11,%r11,%r3,%r4;
    st.global.u32 [%d7],%r11;
    bra NEXT;
FILL:
    st.global.u32 [%d7],%r4;
    bra NEXT;
READ:
    @!%p2 bra ACCUMULATE;
    setp.ne.u32 %p4,%r11,%r4;
    selp.u32 %r11,1,0,%p4;
ACCUMULATE:
    cvt.u64.u32 %d8,%r11;
    add.u64 %d5,%d5,%d8;
NEXT:
    add.u32 %r9,%r9,%r10;
    bra ITEM;
ITEMS_DONE:
    @%p1 bra FINISH;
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
FINISH:
    ret;
}
)PTX";
}
