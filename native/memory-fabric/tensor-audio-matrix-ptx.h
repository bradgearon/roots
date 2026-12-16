#pragma once
namespace roots::memory::compute::tensor::cuda_detail {
// FP32 shared-memory matrix multiplication, no quantization or reduced
// precision. 16x16 output tiles, one output per thread. B's padded shared
// layout supports both ordinary and transposed contiguous checkpoint weights.
inline constexpr const char* audio_f32_tile_ptx=R"PTX(
.version 7.0
.target sm_53
.address_size 64
.visible .entry audio_f32_tile(.param .u64 dst,.param .u64 src,.param .u64 rhs,
.param .u32 m,.param .u32 n,.param .u32 k,.param .u32 transposed,.param .u32 first){
.reg .pred %p<12>;
.reg .b32 %r<32>;
.reg .b64 %d<20>;
.reg .f32 %f<5>;
.shared .align 4 .b8 atile[1024];
.shared .align 4 .b8 btile[1088];
ld.param.u64 %d0,[dst];
ld.param.u64 %d1,[src];
ld.param.u64 %d2,[rhs];
ld.param.u32 %r0,[m];
ld.param.u32 %r1,[n];
ld.param.u32 %r2,[k];
ld.param.u32 %r3,[transposed];
ld.param.u32 %r4,[first];
mov.u32 %r5,%ctaid.x;
add.u32 %r5,%r5,%r4;
add.u32 %r6,%r1,15;
shr.u32 %r6,%r6,4;
div.u32 %r7,%r5,%r6;
rem.u32 %r8,%r5,%r6;
shl.b32 %r7,%r7,4;
shl.b32 %r8,%r8,4;
mov.u32 %r9,%tid.x;
and.b32 %r10,%r9,15;
shr.u32 %r11,%r9,4;
add.u32 %r12,%r7,%r11;
add.u32 %r13,%r8,%r10;
setp.lt.u32 %p0,%r12,%r0;
setp.lt.u32 %p1,%r13,%r1;
setp.ne.u32 %p2,%r3,0;
mov.u64 %d3,atile;
mov.u64 %d4,btile;
mul.wide.u32 %d5,%r9,4;
add.u64 %d5,%d3,%d5;
mad.lo.u32 %r14,%r11,17,%r10;
@%p2 mad.lo.u32 %r14,%r10,17,%r11;
mul.wide.u32 %d6,%r14,4;
add.u64 %d6,%d4,%d6;
mul.wide.u32 %d10,%r11,64;
add.u64 %d10,%d3,%d10;
mul.wide.u32 %d11,%r10,4;
add.u64 %d11,%d4,%d11;
mov.u32 %r15,0;
mov.f32 %f0,0f00000000;
TILE:
add.u32 %r16,%r15,%r10;
setp.lt.u32 %p3,%r16,%r2;
and.pred %p4,%p0,%p3;
mov.f32 %f1,0f00000000;
mad.lo.u32 %r17,%r12,%r2,%r16;
mul.wide.u32 %d7,%r17,4;
add.u64 %d7,%d1,%d7;
@%p4 ld.global.f32 %f1,[%d7];
st.shared.f32 [%d5],%f1;
add.u32 %r18,%r15,%r11;
mov.u32 %r19,%r13;
@%p2 add.u32 %r18,%r15,%r10;
@%p2 add.u32 %r19,%r8,%r11;
setp.lt.u32 %p5,%r18,%r2;
setp.lt.u32 %p6,%r19,%r1;
and.pred %p7,%p5,%p6;
mad.lo.u32 %r20,%r18,%r1,%r19;
@%p2 mad.lo.u32 %r20,%r19,%r2,%r18;
mul.wide.u32 %d8,%r20,4;
add.u64 %d8,%d2,%d8;
mov.f32 %f2,0f00000000;
@%p7 ld.global.f32 %f2,[%d8];
st.shared.f32 [%d6],%f2;
bar.sync 0;
ld.shared.f32 %f1,[%d10+0];
ld.shared.f32 %f2,[%d11+0];
fma.rn.f32 %f0,%f1,%f2,%f0;
ld.shared.f32 %f1,[%d10+4];
ld.shared.f32 %f2,[%d11+68];
fma.rn.f32 %f0,%f1,%f2,%f0;
ld.shared.f32 %f1,[%d10+8];
ld.shared.f32 %f2,[%d11+136];
fma.rn.f32 %f0,%f1,%f2,%f0;
ld.shared.f32 %f1,[%d10+12];
ld.shared.f32 %f2,[%d11+204];
fma.rn.f32 %f0,%f1,%f2,%f0;
ld.shared.f32 %f1,[%d10+16];
ld.shared.f32 %f2,[%d11+272];
fma.rn.f32 %f0,%f1,%f2,%f0;
ld.shared.f32 %f1,[%d10+20];
ld.shared.f32 %f2,[%d11+340];
fma.rn.f32 %f0,%f1,%f2,%f0;
ld.shared.f32 %f1,[%d10+24];
ld.shared.f32 %f2,[%d11+408];
fma.rn.f32 %f0,%f1,%f2,%f0;
ld.shared.f32 %f1,[%d10+28];
ld.shared.f32 %f2,[%d11+476];
fma.rn.f32 %f0,%f1,%f2,%f0;
ld.shared.f32 %f1,[%d10+32];
ld.shared.f32 %f2,[%d11+544];
fma.rn.f32 %f0,%f1,%f2,%f0;
ld.shared.f32 %f1,[%d10+36];
ld.shared.f32 %f2,[%d11+612];
fma.rn.f32 %f0,%f1,%f2,%f0;
ld.shared.f32 %f1,[%d10+40];
ld.shared.f32 %f2,[%d11+680];
fma.rn.f32 %f0,%f1,%f2,%f0;
ld.shared.f32 %f1,[%d10+44];
ld.shared.f32 %f2,[%d11+748];
fma.rn.f32 %f0,%f1,%f2,%f0;
ld.shared.f32 %f1,[%d10+48];
ld.shared.f32 %f2,[%d11+816];
fma.rn.f32 %f0,%f1,%f2,%f0;
ld.shared.f32 %f1,[%d10+52];
ld.shared.f32 %f2,[%d11+884];
fma.rn.f32 %f0,%f1,%f2,%f0;
ld.shared.f32 %f1,[%d10+56];
ld.shared.f32 %f2,[%d11+952];
fma.rn.f32 %f0,%f1,%f2,%f0;
ld.shared.f32 %f1,[%d10+60];
ld.shared.f32 %f2,[%d11+1020];
fma.rn.f32 %f0,%f1,%f2,%f0;
bar.sync 0;
add.u32 %r15,%r15,16;
setp.lt.u32 %p8,%r15,%r2;
@%p8 bra TILE;
and.pred %p9,%p0,%p1;
@!%p9 bra DONE;
mad.lo.u32 %r21,%r12,%r1,%r13;
mul.wide.u32 %d9,%r21,4;
add.u64 %d9,%d0,%d9;
st.global.f32 [%d9],%f0;
DONE:
ret;
}
)PTX";
}
