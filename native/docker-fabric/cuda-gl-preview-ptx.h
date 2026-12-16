#pragma once
namespace roots::memory::gl_preview {
inline constexpr char kernels[]=R"PTX(
.version 7.0
.target sm_52
.address_size 64
.visible .entry test_card(.param .u64 dst,.param .u32 w,.param .u32 h,.param .u32 frame,.param .u32 palette,.param .u32 bgra,.param .u32 pitch) {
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
 ld.param.u32 %r18,[pitch];
 mad.lo.u32 %r19,%r10,4,0;
 mad.lo.u32 %r19,%r11,%r18,%r19;
 cvt.u64.u32 %d1,%r19;
 add.u64 %d2,%d0,%d1;
 st.global.u32 [%d2],%r17;
DONE:
 ret;
}
.visible .entry swap_rb(.param .u64 src,.param .u64 dst,.param .u32 n,.param .u32 w,.param .u32 pitch) {
 .reg .pred %p;
 .reg .b32 %r<12>;
 .reg .b64 %d<6>;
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
 ld.param.u32 %r6,[w];
 ld.param.u32 %r7,[pitch];
 rem.u32 %r8,%r4,%r6;
 div.u32 %r9,%r4,%r6;
 mul.lo.u32 %r8,%r8,4;
 mad.lo.u32 %r10,%r9,%r7,%r8;
 cvt.u64.u32 %d5,%r10;
 add.u64 %d3,%d0,%d5;
 add.u64 %d4,%d1,%d2;
 ld.global.u32 %r5,[%d3];
 prmt.b32 %r5,%r5,0,0x3012;
 st.global.u32 [%d4],%r5;
DONE:
 ret;
}

.visible .entry nv12_card(.param .u64 dst,.param .u64 uv,.param .u32 w,.param .u32 h,.param .u32 frame,.param .u32 ypitch,.param .u32 uvpitch) {
 .reg .pred %p<3>;
 .reg .b32 %r<24>;
 .reg .b64 %d<6>;
 ld.param.u64 %d0,[dst];
 ld.param.u32 %r0,[w];
 ld.param.u32 %r1,[h];
 ld.param.u32 %r2,[frame];
 mov.u32 %r3,%ctaid.x;
 mov.u32 %r4,%ntid.x;
 mov.u32 %r5,%tid.x;
 mad.lo.u32 %r6,%r3,%r4,%r5;
 mul.lo.u32 %r7,%r0,%r1;
 setp.ge.u32 %p0,%r6,%r7;
 @%p0 bra DONE;
 rem.u32 %r8,%r6,%r0;
 mad.lo.u32 %r8,%r2,7,%r8;
 rem.u32 %r8,%r8,%r0;
 mul.lo.u32 %r9,%r8,200;
 div.u32 %r9,%r9,%r0;
 add.u32 %r9,%r9,16;
 setp.lt.u32 %p1,%r8,24;
 @%p1 mov.u32 %r9,235;
 ld.param.u32 %r19,[ypitch];
 rem.u32 %r20,%r6,%r0;
 div.u32 %r21,%r6,%r0;
 mad.lo.u32 %r22,%r21,%r19,%r20;
 cvt.u64.u32 %d1,%r22;
 add.u64 %d2,%d0,%d1;
 st.global.u8 [%d2],%r9;
 shr.u32 %r10,%r7,2;
 setp.ge.u32 %p2,%r6,%r10;
 @%p2 bra DONE;
 shr.u32 %r11,%r0,1;
 rem.u32 %r12,%r6,%r11;
 div.u32 %r13,%r6,%r11;
 shr.u32 %r14,%r1,1;
 mul.lo.u32 %r15,%r12,112;
 div.u32 %r15,%r15,%r11;
 add.u32 %r15,%r15,72;
 mul.lo.u32 %r16,%r13,112;
 div.u32 %r16,%r16,%r14;
 add.u32 %r16,%r16,72;
 shl.b32 %r16,%r16,8;
 or.b32 %r17,%r15,%r16;
 ld.param.u32 %r23,[uvpitch];
 mul.lo.u32 %r18,%r12,2;
 mad.lo.u32 %r18,%r13,%r23,%r18;
 cvt.u64.u32 %d3,%r18;
 ld.param.u64 %d5,[uv];
 add.u64 %d4,%d5,%d3;
 st.global.u16 [%d4],%r17;
DONE:
 ret;
}
.visible .entry nv12_rgba(.param .u64 src,.param .u64 uv,.param .u64 dst,.param .u32 w,.param .u32 h,.param .u32 ypitch,.param .u32 uvpitch) {
 .reg .pred %p;
 .reg .b32 %r<28>;
 .reg .b64 %d<9>;
 ld.param.u64 %d0,[src];
 ld.param.u64 %d1,[dst];
 ld.param.u32 %r0,[w];
 ld.param.u32 %r1,[h];
 mov.u32 %r2,%ctaid.x;
 mov.u32 %r3,%ntid.x;
 mov.u32 %r4,%tid.x;
 mad.lo.u32 %r5,%r2,%r3,%r4;
 mul.lo.u32 %r6,%r0,%r1;
 setp.ge.u32 %p,%r5,%r6;
 @%p bra DONE;
 rem.u32 %r8,%r5,%r0;
 div.u32 %r9,%r5,%r0;
 ld.param.u32 %r18,[ypitch];
 mad.lo.u32 %r19,%r9,%r18,%r8;
 cvt.u64.u32 %d2,%r19;
 add.u64 %d3,%d0,%d2;
 ld.global.u8 %r7,[%d3];
 and.b32 %r8,%r8,0xfffffffe;
 shr.u32 %r9,%r9,1;
 ld.param.u32 %r20,[uvpitch];
 mad.lo.u32 %r10,%r9,%r20,%r8;
 cvt.u64.u32 %d4,%r10;
 ld.param.u64 %d8,[uv];
 add.u64 %d5,%d8,%d4;
 ld.global.u8 %r11,[%d5];
 ld.global.u8 %r12,[%d5+1];
 sub.s32 %r7,%r7,16;
 max.s32 %r7,%r7,0;
 sub.s32 %r11,%r11,128;
 sub.s32 %r12,%r12,128;
 mad.lo.s32 %r13,%r7,298,128;
 mad.lo.s32 %r14,%r12,409,%r13;
 mad.lo.s32 %r15,%r11,-100,%r13;
 mad.lo.s32 %r15,%r12,-208,%r15;
 mad.lo.s32 %r16,%r11,516,%r13;
 shr.s32 %r14,%r14,8;
 shr.s32 %r15,%r15,8;
 shr.s32 %r16,%r16,8;
 max.s32 %r14,%r14,0;
 max.s32 %r15,%r15,0;
 max.s32 %r16,%r16,0;
 min.s32 %r14,%r14,255;
 min.s32 %r15,%r15,255;
 min.s32 %r16,%r16,255;
 shl.b32 %r15,%r15,8;
 shl.b32 %r16,%r16,16;
 or.b32 %r17,%r14,%r15;
 or.b32 %r17,%r17,%r16;
 or.b32 %r17,%r17,0xff000000;
 mul.wide.u32 %d6,%r5,4;
 add.u64 %d7,%d1,%d6;
 st.global.u32 [%d7],%r17;
DONE:
 ret;
}
)PTX";
}
