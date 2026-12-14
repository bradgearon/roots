#pragma once
namespace roots::memory::gl_preview {
inline constexpr char kernels[]=R"PTX(
.version 7.0
.target sm_52
.address_size 64
.visible .entry test_card(.param .u64 dst,.param .u32 w,.param .u32 h,.param .u32 frame,.param .u32 palette,.param .u32 bgra) {
 .reg .pred %p<4>;
 .reg .b32 %r<24>;
 .reg .b64 %d<4>;
 ld.param.u64 %d0,[dst];
 ld.param.u32 %r0,[w];
 ld.param.u32 %r1,[h];
 ld.param.u32 %r2,[frame];
 ld.param.u32 %r3,[palette];
 ld.param.u32 %r4,[bgra];
 mov.u32 %r5,%ctaid.x;
 mov.u32 %r6,%ntid.x;
 mov.u32 %r7,%tid.x;
 mad.lo.u32 %r8,%r5,%r6,%r7;
 mul.lo.u32 %r9,%r0,%r1;
 setp.ge.u32 %p0,%r8,%r9;
 @%p0 bra DONE;
 rem.u32 %r10,%r8,%r0;
 div.u32 %r11,%r8,%r0;
 mad.lo.u32 %r12,%r2,7,%r10;
 rem.u32 %r12,%r12,%r0;
 mul.lo.u32 %r13,%r12,255;
 div.u32 %r13,%r13,%r0;
 mad.lo.u32 %r14,%r3,71,%r13;
 and.b32 %r14,%r14,255;
 mul.lo.u32 %r15,%r11,255;
 div.u32 %r15,%r15,%r1;
 mad.lo.u32 %r15,%r3,53,%r15;
 and.b32 %r15,%r15,255;
 sub.u32 %r16,255,%r13;
 mad.lo.u32 %r16,%r3,97,%r16;
 and.b32 %r16,%r16,255;
 setp.lt.u32 %p1,%r12,24;
 @%p1 mov.u32 %r14,255;
 @%p1 mov.u32 %r15,255;
 @%p1 mov.u32 %r16,255;
 shl.b32 %r15,%r15,8;
 shl.b32 %r16,%r16,16;
 or.b32 %r17,%r14,%r15;
 or.b32 %r17,%r17,%r16;
 or.b32 %r17,%r17,0xff000000;
 setp.ne.u32 %p2,%r4,0;
 @%p2 prmt.b32 %r17,%r17,0,0x3012;
 mul.wide.u32 %d1,%r8,4;
 add.u64 %d2,%d0,%d1;
 st.global.u32 [%d2],%r17;
DONE:
 ret;
}
.visible .entry swap_rb(.param .u64 src,.param .u64 dst,.param .u32 n) {
 .reg .pred %p;
 .reg .b32 %r<6>;
 .reg .b64 %d<5>;
 ld.param.u64 %d0,[src];
 ld.param.u64 %d1,[dst];
 ld.param.u32 %r0,[n];
 mov.u32 %r1,%ctaid.x;
 mov.u32 %r2,%ntid.x;
 mov.u32 %r3,%tid.x;
 mad.lo.u32 %r4,%r1,%r2,%r3;
 setp.ge.u32 %p,%r4,%r0;
 @%p bra DONE;
 mul.wide.u32 %d2,%r4,4;
 add.u64 %d3,%d0,%d2;
 add.u64 %d4,%d1,%d2;
 ld.global.u32 %r5,[%d3];
 prmt.b32 %r5,%r5,0,0x3012;
 st.global.u32 [%d4],%r5;
DONE:
 ret;
}
)PTX";
}
