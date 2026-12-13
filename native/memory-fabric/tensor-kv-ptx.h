#pragma once
namespace roots::memory::compute::tensor::cuda_detail {
// Trusted owner supplies an exact, bounded integer position as FP32.
// Invalid dynamic input cannot write outside the cache. The CPU reference
// rejects it; the GPU performs no write. The session validates positions.
inline constexpr const char* kv_store_ptx=R"PTX(
.version 7.0
.target sm_53
.address_size 64
.visible .entry kv_store(.param .u64 cache,.param .u64 row,.param .u64 position,.param .u32 rows,.param .u32 width){
.reg .pred %p<4>;
.reg .b32 %r<8>;
.reg .b64 %d<8>;
.reg .f32 %f<4>;
ld.param.u64 %d0,[cache];
ld.param.u64 %d1,[row];
ld.param.u64 %d2,[position];
ld.param.u32 %r0,[rows];
ld.param.u32 %r1,[width];
ld.global.f32 %f0,[%d2];
testp.finite.f32 %p0,%f0;
@!%p0 bra DONE;
setp.lt.f32 %p0,%f0,0f00000000;
@%p0 bra DONE;
cvt.rn.f32.u32 %f1,%r0;
setp.ge.f32 %p0,%f0,%f1;
@%p0 bra DONE;
cvt.rzi.u32.f32 %r2,%f0;
cvt.rn.f32.u32 %f1,%r2;
setp.ne.f32 %p0,%f0,%f1;
@%p0 bra DONE;
mov.u32 %r3,%ctaid.x;
mov.u32 %r4,%tid.x;
mad.lo.u32 %r3,%r3,256,%r4;
setp.ge.u32 %p1,%r3,%r1;
@%p1 bra DONE;
mad.lo.u32 %r5,%r2,%r1,%r3;
mul.wide.u32 %d3,%r3,4;
mul.wide.u32 %d4,%r5,4;
add.u64 %d5,%d1,%d3;
add.u64 %d6,%d0,%d4;
ld.global.b32 %r6,[%d5];
st.global.b32 [%d6],%r6;
DONE:
ret;
}
)PTX";
}
