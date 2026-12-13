#pragma once
namespace roots::memory::compute::tensor::cuda_detail {
// Copy exact immutable position tables into the fixed graph input views.
// Grid Y selects a descriptor, grid X selects a word range. Position is
// a kernel parameter, not a separate positional tensor payload transfer.
inline constexpr const char* position_gather_ptx=R"PTX(
.version 7.0
.target sm_53
.address_size 64
.visible .entry position_gather(.param .u64 table,.param .u64 descriptors,.param .u32 pos){
.reg .pred %p<2>;
.reg .b32 %r<8>;
.reg .b64 %d<10>;
ld.param.u64 %d0,[table];
ld.param.u64 %d1,[descriptors];
ld.param.u32 %r0,[pos];
mov.u32 %r1,%ctaid.y;
mul.wide.u32 %d2,%r1,24;
add.u64 %d1,%d1,%d2;
ld.global.u64 %d3,[%d1];
ld.global.u64 %d4,[%d1+8];
ld.global.u32 %r2,[%d1+16];
mov.u32 %r3,%ctaid.x;
mov.u32 %r4,%tid.x;
mad.lo.u32 %r3,%r3,256,%r4;
setp.ge.u32 %p0,%r3,%r2;
@%p0 bra DONE;
mul.wide.u32 %d5,%r0,%r2;
cvt.u64.u32 %d6,%r3;
add.u64 %d5,%d5,%d6;
shl.b64 %d5,%d5,2;
add.u64 %d0,%d0,%d4;
add.u64 %d0,%d0,%d5;
shl.b64 %d6,%d6,2;
add.u64 %d3,%d3,%d6;
ld.global.b32 %r5,[%d0];
st.global.b32 [%d3],%r5;
DONE:
ret;
}
)PTX";
}
