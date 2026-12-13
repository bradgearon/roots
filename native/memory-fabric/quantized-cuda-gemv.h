#pragma once
#include "quantized-gemv.h"
#include "native-cuda-provider.h"

namespace roots::memory::quantized {
inline constexpr char q4_ptx[]=R"PTX(.version 7.0
.target sm_53
.address_size 64
.visible .entry q4_gemv(.param .u64 weights,.param .u64 input,.param .u64 output,.param .u32 cols){
    .reg .pred %p<8>;
    .reg .b32 %r<40>;
    .reg .b64 %d<20>;
    .reg .b16 %h<2>;
    .reg .f32 %f<12>;
    .shared .align 4 .b8 scratch[1024];
    ld.param.u64 %d0,[weights];
    ld.param.u64 %d1,[input];
    ld.param.u64 %d2,[output];
    ld.param.u32 %r0,[cols];
    mov.u32 %r1,%ctaid.x;
    mov.u32 %r2,%tid.x;
    shr.u32 %r3,%r0,8;
    mul.lo.u32 %r4,%r1,%r3;
    mul.wide.u32 %d3,%r4,144;
    add.u64 %d3,%d0,%d3;
    mov.u32 %r5,0;
    mov.f32 %f0,0f00000000;
LOOP:
    mul.wide.u32 %d4,%r5,144;
    add.u64 %d5,%d3,%d4;
    // g = lane/32; l = lane%32. Decode six-bit scales and minima.
    shr.u32 %r6,%r2,5;
    and.b32 %r7,%r2,31;
    cvt.u64.u32 %d6,%r6;
    add.u64 %d6,%d5,%d6;
    ld.global.u8 %r8,[%d6+4];
    ld.global.u8 %r9,[%d6+8];
    setp.lt.u32 %p4,%r6,4;
    @%p4 bra LOW;
    ld.global.u8 %r10,[%d6];
    and.b32 %r11,%r9,15;
    shr.u32 %r10,%r10,6;
    shl.b32 %r10,%r10,4;
    or.b32 %r11,%r11,%r10;
    shr.u32 %r12,%r9,4;
    shr.u32 %r8,%r8,6;
    shl.b32 %r8,%r8,4;
    or.b32 %r12,%r12,%r8;
    bra SCALES;
LOW:
    and.b32 %r11,%r8,63;
    and.b32 %r12,%r9,63;
SCALES:
    shr.u32 %r13,%r6,1;
    mad.lo.u32 %r13,%r13,32,%r7;
    cvt.u64.u32 %d7,%r13;
    add.u64 %d7,%d5,%d7;
    ld.global.u8 %r14,[%d7+16];
    and.b32 %r15,%r6,1;
    shl.b32 %r15,%r15,2;
    shr.u32 %r14,%r14,%r15;
    and.b32 %r14,%r14,15;
    ld.global.b16 %h0,[%d5];
    ld.global.b16 %h1,[%d5+2];
    cvt.f32.f16 %f1,%h0;
    cvt.f32.f16 %f2,%h1;
    cvt.rn.f32.u32 %f3,%r11;
    mul.rn.f32 %f1,%f1,%f3;
    cvt.rn.f32.u32 %f3,%r14;
    mul.rn.f32 %f1,%f1,%f3;
    cvt.rn.f32.u32 %f4,%r12;
    mul.rn.f32 %f2,%f2,%f4;
    sub.rn.f32 %f5,%f1,%f2;
    mad.lo.u32 %r20,%r5,256,%r2;
    mul.wide.u32 %d10,%r20,4;
    add.u64 %d11,%d1,%d10;
    ld.global.f32 %f6,[%d11];
    fma.rn.f32 %f0,%f5,%f6,%f0;
    add.u32 %r5,%r5,1;
    setp.lt.u32 %p0,%r5,%r3;
    @%p0 bra LOOP;
    mov.u64 %d12,scratch;
    mul.wide.u32 %d13,%r2,4;
    add.u64 %d14,%d12,%d13;
    st.shared.f32 [%d14],%f0;
    bar.sync 0;
    mov.u32 %r21,128;
REDUCE:
    setp.ge.u32 %p1,%r2,%r21;
    @%p1 bra BARRIER;
    add.u32 %r22,%r2,%r21;
    mul.wide.u32 %d15,%r22,4;
    add.u64 %d16,%d12,%d15;
    ld.shared.f32 %f7,[%d14];
    ld.shared.f32 %f8,[%d16];
    add.rn.f32 %f7,%f7,%f8;
    st.shared.f32 [%d14],%f7;
BARRIER:
    bar.sync 0;
    shr.u32 %r21,%r21,1;
    setp.ne.u32 %p2,%r21,0;
    @%p2 bra REDUCE;
    setp.ne.u32 %p3,%r2,0;
    @%p3 bra DONE;
    ld.shared.f32 %f9,[%d14];
    mul.wide.u32 %d17,%r1,4;
    add.u64 %d18,%d2,%d17;
    st.global.f32 [%d18],%f9;
DONE:
    ret;
})PTX";
inline constexpr char q6_ptx[]=R"PTX(.version 7.0
.target sm_53
.address_size 64
.visible .entry q6_gemv(.param .u64 weights,.param .u64 input,.param .u64 output,.param .u32 cols){
    .reg .pred %p<8>;
    .reg .b32 %r<40>;
    .reg .b64 %d<20>;
    .reg .b16 %h<2>;
    .reg .f32 %f<12>;
    .shared .align 4 .b8 scratch[1024];
    ld.param.u64 %d0,[weights];
    ld.param.u64 %d1,[input];
    ld.param.u64 %d2,[output];
    ld.param.u32 %r0,[cols];
    mov.u32 %r1,%ctaid.x;
    mov.u32 %r2,%tid.x;
    shr.u32 %r3,%r0,8;
    mul.lo.u32 %r4,%r1,%r3;
    mul.wide.u32 %d3,%r4,210;
    add.u64 %d3,%d0,%d3;
    mov.u32 %r5,0;
    mov.f32 %f0,0f00000000;
LOOP:
    mul.wide.u32 %d4,%r5,210;
    add.u64 %d5,%d3,%d4;
    // Half-block, 32-value group and lane within the group.
    shr.u32 %r6,%r2,7;
    shr.u32 %r7,%r2,5;
    and.b32 %r7,%r7,3;
    and.b32 %r8,%r2,31;
    shl.b32 %r9,%r6,6;
    and.b32 %r10,%r7,1;
    shl.b32 %r10,%r10,5;
    add.u32 %r9,%r9,%r10;
    add.u32 %r9,%r9,%r8;
    cvt.u64.u32 %d6,%r9;
    add.u64 %d6,%d5,%d6;
    ld.global.u8 %r11,[%d6];
    shr.u32 %r12,%r7,1;
    shl.b32 %r12,%r12,2;
    shr.u32 %r11,%r11,%r12;
    and.b32 %r11,%r11,15;
    mad.lo.u32 %r13,%r6,32,%r8;
    cvt.u64.u32 %d7,%r13;
    add.u64 %d7,%d5,%d7;
    ld.global.u8 %r14,[%d7+128];
    shl.b32 %r15,%r7,1;
    shr.u32 %r14,%r14,%r15;
    and.b32 %r14,%r14,3;
    shl.b32 %r14,%r14,4;
    or.b32 %r11,%r11,%r14;
    sub.s32 %r11,%r11,32;
    shr.u32 %r16,%r2,4;
    cvt.u64.u32 %d8,%r16;
    add.u64 %d8,%d5,%d8;
    ld.global.s8 %r17,[%d8+192];
    ld.global.b16 %h0,[%d5+208];
    cvt.f32.f16 %f1,%h0;
    cvt.rn.f32.s32 %f2,%r17;
    cvt.rn.f32.s32 %f3,%r11;
    mul.rn.f32 %f4,%f1,%f2;
    mul.rn.f32 %f5,%f4,%f3;
    mad.lo.u32 %r20,%r5,256,%r2;
    mul.wide.u32 %d10,%r20,4;
    add.u64 %d11,%d1,%d10;
    ld.global.f32 %f6,[%d11];
    fma.rn.f32 %f0,%f5,%f6,%f0;
    add.u32 %r5,%r5,1;
    setp.lt.u32 %p0,%r5,%r3;
    @%p0 bra LOOP;
    mov.u64 %d12,scratch;
    mul.wide.u32 %d13,%r2,4;
    add.u64 %d14,%d12,%d13;
    st.shared.f32 [%d14],%f0;
    bar.sync 0;
    mov.u32 %r21,128;
REDUCE:
    setp.ge.u32 %p1,%r2,%r21;
    @%p1 bra BARRIER;
    add.u32 %r22,%r2,%r21;
    mul.wide.u32 %d15,%r22,4;
    add.u64 %d16,%d12,%d15;
    ld.shared.f32 %f7,[%d14];
    ld.shared.f32 %f8,[%d16];
    add.rn.f32 %f7,%f7,%f8;
    st.shared.f32 [%d14],%f7;
BARRIER:
    bar.sync 0;
    shr.u32 %r21,%r21,1;
    setp.ne.u32 %p2,%r21,0;
    @%p2 bra REDUCE;
    setp.ne.u32 %p3,%r2,0;
    @%p3 bra DONE;
    ld.shared.f32 %f9,[%d14];
    mul.wide.u32 %d17,%r1,4;
    add.u64 %d18,%d2,%d17;
    st.global.f32 [%d18],%f9;
DONE:
    ret;
})PTX";

// Preserve the 256-lane accumulation order, replacing the final five
// shared-memory reduction steps with a warp shuffle.
inline std::string warp_gemv_ptx(format type){
    std::string s=type==format::q4_k?q4_ptx:q6_ptx;
    auto target=s.find(".target sm_53");s.replace(target,13,".target sm_70");
    auto start=s.find("    mov.u32 %r21,128;"),end=s.find("    mul.wide.u32 %d17,%r1,4;",start);
    if(start==std::string::npos||end==std::string::npos)throw std::logic_error("warp GEMV template");
    std::string tail=R"PTX(
    mov.u32 %r21,128;
CROSS_WARP:
    setp.ge.u32 %p1,%r2,%r21;
    @%p1 bra CROSS_SYNC;
    add.u32 %r22,%r2,%r21;
    mul.wide.u32 %d15,%r22,4;
    add.u64 %d16,%d12,%d15;
    ld.shared.f32 %f7,[%d14];
    ld.shared.f32 %f8,[%d16];
    add.rn.f32 %f7,%f7,%f8;
    st.shared.f32 [%d14],%f7;
CROSS_SYNC:
    bar.sync 0;
    shr.u32 %r21,%r21,1;
    setp.ge.u32 %p2,%r21,32;
    @%p2 bra CROSS_WARP;
    setp.ge.u32 %p3,%r2,32;
    @%p3 bra DONE;
    ld.shared.f32 %f9,[%d14];
)PTX";
    for(unsigned shift:{16u,8u,4u,2u,1u})
        tail+="    mov.b32 %r23,%f9;\n    shfl.sync.bfly.b32 %r24,%r23,"+std::to_string(shift)+",31,0xffffffff;\n    mov.b32 %f8,%r24;\n    add.rn.f32 %f9,%f9,%f8;\n";
    tail+="    setp.ne.u32 %p3,%r2,0;\n    @%p3 bra DONE;\n";
    s.replace(start,end-start,tail);return s;
}
// Q6_K block stride is 210 bytes (2-aligned); each lane decodes two
// adjacent values with naturally aligned u16 loads from the low/high
// planes and a v2.f32 activation load. One independent warp per output
// row; no cross-warp synchronization or shared-memory reduction.
inline constexpr const char* q6_vector_rows_ptx=R"PTX(
.version 7.0
.target sm_70
.address_size 64
.visible .entry q6_vector_rows(.param .u64 weights,.param .u64 input,.param .u64 output,.param .u32 cols,.param .u32 rows){
.reg .pred %p<4>;
.reg .b32 %r<40>;
.reg .b64 %d<16>;
.reg .b16 %h<2>;
.reg .f32 %f<16>;
ld.param.u64 %d0,[weights];
ld.param.u64 %d1,[input];
ld.param.u64 %d2,[output];
ld.param.u32 %r0,[cols];
ld.param.u32 %r1,[rows];
mov.u32 %r2,%tid.x;
mov.u32 %r3,%ctaid.x;
mov.u32 %r4,%ntid.x;
shr.u32 %r4,%r4,5;
shr.u32 %r5,%r2,5;
mad.lo.u32 %r3,%r3,%r4,%r5;
setp.ge.u32 %p0,%r3,%r1;
@%p0 bra DONE;
and.b32 %r2,%r2,31;
shr.u32 %r4,%r0,8;
mul.wide.u32 %d3,%r3,%r4;
mul.lo.u64 %d3,%d3,210;
add.u64 %d3,%d0,%d3;
mov.u32 %r5,0;
mov.f32 %f0,0f00000000;
BLOCK:
mul.wide.u32 %d4,%r5,210;
add.u64 %d5,%d3,%d4;
ld.global.b16 %h0,[%d5+208];
cvt.f32.f16 %f1,%h0;
shl.b32 %r6,%r2,1;
PAIR:
shr.u32 %r7,%r6,7;
shr.u32 %r8,%r6,5;
and.b32 %r8,%r8,3;
and.b32 %r9,%r6,31;
shl.b32 %r10,%r7,6;
and.b32 %r11,%r8,1;
shl.b32 %r11,%r11,5;
add.u32 %r10,%r10,%r11;
add.u32 %r10,%r10,%r9;
cvt.u64.u32 %d6,%r10;
add.u64 %d6,%d5,%d6;
ld.global.u16 %r12,[%d6];
mad.lo.u32 %r13,%r7,32,%r9;
cvt.u64.u32 %d7,%r13;
add.u64 %d7,%d5,%d7;
ld.global.u16 %r14,[%d7+128];
shr.u32 %r15,%r8,1;
shl.b32 %r15,%r15,2;
shl.b32 %r16,%r8,1;
shr.u32 %r17,%r6,4;
cvt.u64.u32 %d8,%r17;
add.u64 %d8,%d5,%d8;
ld.global.s8 %r18,[%d8+192];
cvt.rn.f32.s32 %f2,%r18;
mul.rn.f32 %f2,%f1,%f2;
mad.lo.u32 %r19,%r5,256,%r6;
mul.wide.u32 %d9,%r19,4;
add.u64 %d9,%d1,%d9;
ld.global.v2.f32 {%f3,%f4},[%d9];
shr.u32 %r20,%r12,%r15;
and.b32 %r20,%r20,15;
shr.u32 %r21,%r14,%r16;
and.b32 %r21,%r21,3;
shl.b32 %r21,%r21,4;
or.b32 %r20,%r20,%r21;
sub.s32 %r20,%r20,32;
cvt.rn.f32.s32 %f5,%r20;
mul.rn.f32 %f5,%f2,%f5;
fma.rn.f32 %f0,%f5,%f3,%f0;
add.u32 %r15,%r15,8;
add.u32 %r16,%r16,8;
shr.u32 %r20,%r12,%r15;
and.b32 %r20,%r20,15;
shr.u32 %r21,%r14,%r16;
and.b32 %r21,%r21,3;
shl.b32 %r21,%r21,4;
or.b32 %r20,%r20,%r21;
sub.s32 %r20,%r20,32;
cvt.rn.f32.s32 %f5,%r20;
mul.rn.f32 %f5,%f2,%f5;
fma.rn.f32 %f0,%f5,%f4,%f0;
add.u32 %r6,%r6,64;
setp.lt.u32 %p1,%r6,256;
@%p1 bra PAIR;
add.u32 %r5,%r5,1;
setp.lt.u32 %p1,%r5,%r4;
@%p1 bra BLOCK;
shfl.sync.bfly.b32 %f6,%f0,16,31,0xffffffff;
add.rn.f32 %f0,%f0,%f6;
shfl.sync.bfly.b32 %f6,%f0,8,31,0xffffffff;
add.rn.f32 %f0,%f0,%f6;
shfl.sync.bfly.b32 %f6,%f0,4,31,0xffffffff;
add.rn.f32 %f0,%f0,%f6;
shfl.sync.bfly.b32 %f6,%f0,2,31,0xffffffff;
add.rn.f32 %f0,%f0,%f6;
shfl.sync.bfly.b32 %f6,%f0,1,31,0xffffffff;
add.rn.f32 %f0,%f0,%f6;
setp.ne.u32 %p0,%r2,0;
@%p0 bra DONE;
mul.wide.u32 %d10,%r3,4;
add.u64 %d10,%d2,%d10;
st.global.f32 [%d10],%f0;
DONE:
ret;
}
)PTX";
struct execution_stats {bytes packed_weight_bytes=0,input_bytes=0,output_bytes=0;double kernel_ms=0,wall_ms=0;};
class cuda_gemv {
    using clock=std::chrono::steady_clock;
    struct kernel{CUmodule module=nullptr;CUfunction fn=nullptr;};
    std::shared_ptr<native_cuda_context> ctx_;
    CUstream stream_=nullptr;CUevent start_=nullptr,stop_=nullptr;
    kernel q4_,q6_;
    std::mutex mutex_;bool failed_=false;
    void cleanup()noexcept{
        if(stream_&&cuStreamSynchronize(stream_)!=CUDA_SUCCESS)std::abort();
        if(q4_.module)(void)cuModuleUnload(q4_.module);
        if(q6_.module)(void)cuModuleUnload(q6_.module);
        if(start_)(void)cuEventDestroy(start_);
        if(stop_)(void)cuEventDestroy(stop_);
        if(stream_)(void)cuStreamDestroy(stream_);
    }
    CUfunction function(format type){
        auto& k=type==format::q4_k?q4_:q6_;
        if(k.fn)return k.fn;
        kernel next;
        native_cuda_check(cuModuleLoadData(&next.module,type==format::q4_k?q4_ptx:q6_ptx),"load quantized GEMV PTX");
        try{native_cuda_check(cuModuleGetFunction(&next.fn,next.module,type==format::q4_k?"q4_gemv":"q6_gemv"),"resolve quantized GEMV");}
        catch(...){(void)cuModuleUnload(next.module);throw;}
        k=next;return k.fn;
    }
public:
    explicit cuda_gemv(std::shared_ptr<native_cuda_context> c):ctx_(std::move(c)){
        if(!ctx_)throw std::invalid_argument("quantized CUDA context");
        native_cuda_context::scope scope(*ctx_);
        try{
            native_cuda_check(cuStreamCreate(&stream_,CU_STREAM_NON_BLOCKING),"quantized stream");
            native_cuda_check(cuEventCreate(&start_,0),"quantized start");
            native_cuda_check(cuEventCreate(&stop_,0),"quantized stop");
        }catch(...){cleanup();throw;}
    }
    ~cuda_gemv(){try{native_cuda_context::scope scope(*ctx_);cleanup();}catch(...){std::abort();}}
    cuda_gemv(const cuda_gemv&)=delete;
    cuda_gemv& operator=(const cuda_gemv&)=delete;
    // Scoped address operation. No native pointer escapes; caller must
    // retain source regions and never publish output on failure.
    execution_stats execute(fabric& f,geometry g,const address& w,const address& x,const address& y){
        g.validate();
        if(w.space!=address_space::device_memory||x.space!=address_space::device_memory||
           y.space!=address_space::device_memory||w.offset%2||x.offset%4||y.offset%4||
           y.registration_id==w.registration_id||y.registration_id==x.registration_id)
            throw std::invalid_argument("quantized GEMV binding/alias");
        execution_stats out{g.weights(),g.input(),g.output()};
        const auto begin=clock::now();
        f.with_allocations({{w,out.packed_weight_bytes,false},{x,out.input_bytes,false},{y,out.output_bytes,true}},
            [&](const std::vector<fabric::native_span>& spans){
                CUdeviceptr ptr[3]{};
                for(size_t i=0;i<3;++i){
                    auto* a=dynamic_cast<native_cuda_buffer*>(spans[i].data);
                    if(!a||a->context()!=ctx_.get())throw std::invalid_argument("quantized GEMV provider");
                    ptr[i]=a->native_range(spans[i].offset,spans[i].length);
                }
                std::lock_guard<std::mutex> lock(mutex_);
                if(failed_)throw std::runtime_error("quantized executor failed");
                native_cuda_context::scope scope(*ctx_);
                auto fn=function(g.type);
                void* args[]={&ptr[0],&ptr[1],&ptr[2],&g.cols};
                try{
                    native_cuda_check(cuEventRecord(start_,stream_),"quantized start record");
                    native_cuda_check(cuLaunchKernel(fn,g.rows,1,1,256,1,1,0,stream_,args,nullptr),"quantized GEMV");
                    native_cuda_check(cuEventRecord(stop_,stream_),"quantized stop record");
                    native_cuda_check(cuEventSynchronize(stop_),"quantized completion");
                    float ms=0;native_cuda_check(cuEventElapsedTime(&ms,start_,stop_),"quantized elapsed");out.kernel_ms=ms;
                }catch(...){failed_=true;if(cuStreamSynchronize(stream_)!=CUDA_SUCCESS)std::abort();throw;}
            });
        out.wall_ms=std::chrono::duration<double,std::milli>(clock::now()-begin).count();return out;
    }
};
}
