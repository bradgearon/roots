#pragma once
namespace roots::memory::compute::tensor::cuda_detail {
// 2048 logits, fixed top-50. Stable descending score / ascending token ID.
// Parameters: two little-endian doubles (uniform, temperature).
// GPU exp2 uses f32 approximation, followed by f64 accumulation.
// This is an explicit experimental sampling policy, not bitwise CPU exp.
inline constexpr const char* predictor_sample_ptx=R"PTX(
.version 7.0
.target sm_53
.address_size 64
.visible .entry predictor_sample(.param .u64 dst,.param .u64 logits,.param .u64 params){
.reg .pred %p<16>;
.reg .b32 %r<32>;
.reg .b64 %d<16>;
.reg .f32 %f<12>;
.reg .f64 %g<12>;
.shared .align 4 .b8 values[8192];
.shared .align 4 .b8 ids[8192];
.shared .align 4 .u32 bad;
.shared .align 8 .b8 weights[400];
ld.param.u64 %d0,[dst];
ld.param.u64 %d1,[logits];
ld.param.u64 %d2,[params];
mov.u32 %r0,%tid.x;
mov.u64 %d3,values;
mov.u64 %d4,ids;
mov.u64 %d5,bad;
setp.eq.u32 %p0,%r0,0;
@%p0 st.shared.u32 [%d5],0;
bar.sync 0;
mov.u32 %r1,%r0;
INIT:
setp.ge.u32 %p1,%r1,2048;
@%p1 bra INIT_DONE;
mul.wide.u32 %d6,%r1,4;
add.u64 %d7,%d1,%d6;
ld.global.f32 %f0,[%d7];
testp.finite.f32 %p2,%f0;
@%p2 bra INIT_STORE;
atom.shared.or.b32 %r15,[%d5],1;
mov.f32 %f0,0fff800000;
INIT_STORE:
add.u64 %d7,%d3,%d6;
st.shared.f32 [%d7],%f0;
add.u64 %d7,%d4,%d6;
st.shared.u32 [%d7],%r1;
add.u32 %r1,%r1,256;
bra INIT;
INIT_DONE:
bar.sync 0;
// Bitonic compare/exchange. Each pair has exactly one writer.
// The final order is descending score, then ascending token ID.
mov.u32 %r2,2;
OUTER:
shr.u32 %r3,%r2,1;
INNER:
mov.u32 %r1,%r0;
PAIR:
setp.ge.u32 %p1,%r1,2048;
@%p1 bra PAIR_DONE;
xor.b32 %r4,%r1,%r3;
setp.le.u32 %p2,%r4,%r1;
@%p2 bra PAIR_NEXT;
mul.wide.u32 %d6,%r1,4;
mul.wide.u32 %d7,%r4,4;
add.u64 %d8,%d3,%d6;
add.u64 %d9,%d3,%d7;
add.u64 %d10,%d4,%d6;
add.u64 %d11,%d4,%d7;
ld.shared.f32 %f0,[%d8];
ld.shared.f32 %f1,[%d9];
ld.shared.u32 %r5,[%d10];
ld.shared.u32 %r6,[%d11];
setp.lt.f32 %p3,%f0,%f1;
setp.eq.f32 %p4,%f0,%f1;
setp.gt.u32 %p5,%r5,%r6;
and.pred %p4,%p4,%p5;
or.pred %p3,%p3,%p4;
and.b32 %r7,%r1,%r2;
setp.ne.u32 %p6,%r7,0;
xor.pred %p3,%p3,%p6;
@!%p3 bra PAIR_NEXT;
st.shared.f32 [%d8],%f1;
st.shared.f32 [%d9],%f0;
st.shared.u32 [%d10],%r6;
st.shared.u32 [%d11],%r5;
PAIR_NEXT:
add.u32 %r1,%r1,256;
bra PAIR;
PAIR_DONE:
bar.sync 0;
shr.u32 %r3,%r3,1;
setp.ne.u32 %p1,%r3,0;
@%p1 bra INNER;
shl.b32 %r2,%r2,1;
setp.le.u32 %p1,%r2,2048;
@%p1 bra OUTER;
@!%p0 bra DONE;
ld.shared.u32 %r8,[%d5];
setp.ne.u32 %p1,%r8,0;
@%p1 bra INVALID;
ld.global.f64 %g0,[%d2];
ld.global.f64 %g1,[%d2+8];
testp.finite.f64 %p1,%g0;
testp.finite.f64 %p2,%g1;
and.pred %p1,%p1,%p2;
@!%p1 bra INVALID;
setp.lt.f64 %p1,%g0,0d0000000000000000;
setp.ge.f64 %p2,%g0,0d3ff0000000000000;
or.pred %p1,%p1,%p2;
@%p1 bra INVALID;
setp.lt.f64 %p1,%g1,0d0000000000000000;
setp.gt.f64 %p2,%g1,0d4024000000000000;
or.pred %p1,%p1,%p2;
@%p1 bra INVALID;
setp.eq.f64 %p1,%g1,0d0000000000000000;
@%p1 bra GREEDY;
ld.shared.f32 %f2,[%d3];
cvt.f64.f32 %g2,%f2;
mov.f64 %g3,0d0000000000000000;
mov.u64 %d12,weights;
mov.u32 %r9,0;
WEIGHT:
mul.wide.u32 %d6,%r9,4;
add.u64 %d7,%d3,%d6;
ld.shared.f32 %f0,[%d7];
cvt.f64.f32 %g4,%f0;
sub.rn.f64 %g4,%g4,%g2;
div.rn.f64 %g4,%g4,%g1;
cvt.rn.f32.f64 %f3,%g4;
mul.rn.f32 %f3,%f3,0f3fb8aa3b;
ex2.approx.ftz.f32 %f4,%f3;
cvt.f64.f32 %g5,%f4;
mul.wide.u32 %d6,%r9,8;
add.u64 %d7,%d12,%d6;
st.shared.f64 [%d7],%g5;
add.rn.f64 %g3,%g3,%g5;
add.u32 %r9,%r9,1;
setp.lt.u32 %p1,%r9,50;
@%p1 bra WEIGHT;
mul.rn.f64 %g6,%g0,%g3;
mov.u32 %r9,0;
PICK:
mul.wide.u32 %d6,%r9,8;
add.u64 %d7,%d12,%d6;
ld.shared.f64 %g5,[%d7];
sub.rn.f64 %g6,%g6,%g5;
setp.lt.f64 %p1,%g6,0d0000000000000000;
@%p1 bra SELECT;
setp.eq.u32 %p1,%r9,49;
@%p1 bra SELECT;
add.u32 %r9,%r9,1;
bra PICK;
GREEDY:
mov.u32 %r9,0;
SELECT:
mul.wide.u32 %d6,%r9,4;
add.u64 %d7,%d4,%d6;
ld.shared.u32 %r10,[%d7];
cvt.rn.f32.u32 %f5,%r10;
st.global.f32 [%d0],%f5;
bra DONE;
INVALID:
mov.f32 %f5,0fbf800000;
st.global.f32 [%d0],%f5;
DONE:
ret;
}
)PTX";
}
