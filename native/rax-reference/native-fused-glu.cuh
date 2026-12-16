// Persisted homogeneous gate/up/GLU executable. Both dot products use the
// identical four-warp ordered reduction. The activation is a runtime
// operand, so a single image handles both SwiGLU and GEGLU.
// Keep the exact expression and operand order of the pinned ggml-cuda
// unary.cuh helpers. The stock-math image is compiled separately so
// the other native projection images retain their qualified options.
__device__ __forceinline__ float rax_glu_value(float gate,float up,unsigned activation){
#if RAX_GLU_STOCK_MATH
    // The stock fused MMVQ adds the (zero when absent) bias to each sum.
    gate+=0.0f;up+=0.0f;
#endif
    const float v=activation==1?gate/(1.0f+expf(-gate)):
        0.5f*gate*(1.0f+tanhf(0.79788456080286535587989211986876f*gate*(1.0f+0.044715f*gate*gate)));
    return up*v;
}
#if RAX_GLU_STOCK_MATH
// Separate activation-only oracle in the same math mode. Its inputs
// are produced by the previously qualified precise projection image.
extern "C" __global__ void rax_native_glu_reference(const float* a,const float* b,float* y,unsigned activation){
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<RAX_ROWS)y[i]=rax_glu_value(a[i],b[i],activation);
}
#endif
extern "C" __global__ void rax_native_glu(const rax_u8* gate,const rax_u8* up,
    const float* x,float* y,const rax_u8* scratch,unsigned activation){
    constexpr int T=RAX_TYPE;
    constexpr unsigned cols=RAX_COLS,rows=RAX_ROWS;
    using S=QSpec<T>;
    constexpr unsigned blocks=cols/S::n,parts=T==8?4:16,step=128/parts;
    const unsigned row=blockIdx.x,tid=threadIdx.x,lane=tid%32,part=tid%parts;
    if(row>=rows)return;
    const auto* q=reinterpret_cast<const rax_u32*>(scratch);
    const auto* ds=reinterpret_cast<const float2*>(scratch+cols);
    float a=0,b=0;
    for(unsigned k=tid/parts;k<blocks;k+=step){
        const auto offset=(rax_size(row)*blocks+k)*S::stride;
        const auto* qb=q+rax_size(k)*(S::n/4);
        const auto* db=ds+rax_size(k)*(S::n/32);
        const auto* xb=x+rax_size(k)*S::n;
        a=ordered_accumulate<T,false,false>(a,gate+offset,part,qb,db,xb,nullptr);
        b=ordered_accumulate<T,false,false>(b,up+offset,part,qb,db,xb,nullptr);
    }
    __shared__ float ga[96],ub[96];
    if(tid>=32){ga[tid-32]=a;ub[tid-32]=b;}
    __syncthreads();
    if(tid>=32)return;
    a+=ga[lane];a+=ga[lane+32];a+=ga[lane+64];
    b+=ub[lane];b+=ub[lane+32];b+=ub[lane+64];
    for(unsigned k=16;k;k>>=1){a+=__shfl_xor_sync(0xffffffffu,a,k);b+=__shfl_xor_sync(0xffffffffu,b,k);}
    if(!lane)y[row]=rax_glu_value(a,b,activation);
}
