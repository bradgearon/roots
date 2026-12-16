#pragma once
#include "tensor-optimized-ptx.h"
namespace roots::memory::compute::tensor::cuda_detail {
inline std::string rms_epilogue_ptx(bool rope){
    auto s=parallel_rows_ptx();
    s.resize(s.find(".visible .entry softmax_parallel"));
    auto replace=[&](const std::string& a,const std::string& b){
        auto at=s.find(a);if(at==std::string::npos)throw std::logic_error("RMS epilogue template");s.replace(at,a.size(),b);
    };
    replace("rmsnorm_parallel",rope?"rms_rope":"rms_residual");
    replace(".param .f32 epsilon){",rope?".param .f32 epsilon,.param .u64 table){":
        ".param .f32 epsilon,.param .u64 residual,.param .u64 output,.param .f32 scale){");
    replace(".reg .b64 %d<12>;",".reg .b64 %d<18>;");
    replace(".reg .f32 %f<12>;",".reg .f32 %f<16>;");
    replace("    mov.u32 %r2,%ctaid.x;",rope?
        "    ld.param.u64 %d12,[table];\n    mov.u32 %r2,%ctaid.x;":
        "    ld.param.u64 %d12,[residual];\n    ld.param.u64 %d13,[output];\n    ld.param.f32 %f10,[scale];\n    mov.u32 %r2,%ctaid.x;");
    if(!rope){
        replace("    st.global.f32 [%d7],%f1;",R"PTX(    st.global.f32 [%d7],%f1;
    add.u64 %d14,%d12,%d3;
    add.u64 %d14,%d14,%d6;
    ld.global.f32 %f4,[%d14];
    add.rn.f32 %f4,%f4,%f1;
    mul.rn.f32 %f4,%f4,%f10;
    add.u64 %d15,%d13,%d3;
    add.u64 %d15,%d15,%d6;
    st.global.f32 [%d15],%f4;)PTX");
    }else{
        auto at=s.find("    mov.u32 %r5,%r3;\nOUT_LOOP:");
        if(at==std::string::npos)throw std::logic_error("RMS rotary template");
        s.resize(at);
        s+=R"PTX(
    shr.u32 %r8,%r1,1;
    mov.u32 %r5,%r3;
PAIR:
    setp.ge.u32 %p0,%r5,%r8;
    @%p0 bra OUT_DONE;
    add.u32 %r9,%r5,%r8;
    mul.wide.u32 %d6,%r5,4;
    mul.wide.u32 %d10,%r9,4;
    add.u64 %d7,%d4,%d6;
    add.u64 %d11,%d4,%d10;
    ld.global.f32 %f4,[%d7];
    ld.global.f32 %f5,[%d11];
    mul.rn.f32 %f4,%f4,%f2;
    mul.rn.f32 %f5,%f5,%f2;
    setp.eq.u64 %p3,%d2,0;
    @%p3 bra ROT;
    add.u64 %d7,%d2,%d6;
    add.u64 %d11,%d2,%d10;
    ld.global.f32 %f6,[%d7];
    ld.global.f32 %f7,[%d11];
    mul.rn.f32 %f4,%f4,%f6;
    mul.rn.f32 %f5,%f5,%f7;
ROT:
    mul.wide.u32 %d14,%r5,8;
    add.u64 %d15,%d12,%d3;
    add.u64 %d15,%d15,%d14;
    ld.global.f32 %f6,[%d15];
    ld.global.f32 %f7,[%d15+4];
    mul.rn.f32 %f8,%f4,%f6;
    mul.rn.f32 %f9,%f5,%f7;
    sub.rn.f32 %f8,%f8,%f9;
    mul.rn.f32 %f9,%f4,%f7;
    mul.rn.f32 %f11,%f5,%f6;
    add.rn.f32 %f9,%f9,%f11;
    add.u64 %d7,%d5,%d6;
    add.u64 %d11,%d5,%d10;
    st.global.f32 [%d7],%f8;
    st.global.f32 [%d11],%f9;
    add.u32 %r5,%r5,256;
    bra PAIR;
OUT_DONE:
    ret;
}
)PTX";
    }
    return s;
}
}
