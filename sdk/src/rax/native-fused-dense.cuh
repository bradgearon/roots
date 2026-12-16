// Dense fused variant: use the same ordered partial math and reduction
// as the split executable. Four output rows amortize shared activation
// preparation for non-Q8 formats. Q8_0 instead uses the prepared
// activation buffer: it amortizes CTA/reduction overhead across four
// rows without repeating quantization for each tile.
extern "C" __global__ void rax_native_fused(
    const rax_u8* w,const ExpertRegion*,const float* x,const rax_i32*,
    float* y,rax_u32*,const rax_u8* scratch,const rax_u32* memo_hit){
    if(memo_hit&&*memo_hit)return;
    constexpr int T=RAX_TYPE;
    constexpr bool SHARED=RAX_SHARED,PAIRED=RAX_PAIRED;
    constexpr unsigned rows=RAX_ROWS,cols=RAX_COLS,tile=4;
    using S=QSpec<T>;
    constexpr unsigned blocks=cols/S::n,parts=T==6?2:T==8?4:16,step=128/parts;
    const unsigned tid=threadIdx.x,lane=tid%32,part=tid%parts,first=blockIdx.x*tile;
    __shared__ float partials[tile][96];
#if RAX_TYPE == 8
    // This candidate MUST be launched after prepare_q8_1. No scratch writes.
    const auto* q=reinterpret_cast<const rax_u32*>(scratch);
    const auto* ds=reinterpret_cast<const float2*>(scratch+cols);
    const rax_i16* sums=nullptr;
#else
    __shared__ __align__(8) rax_u8 packed[cols*3/2];
    auto* q=reinterpret_cast<rax_u32*>(packed);
    auto* ds=reinterpret_cast<float2*>(packed+cols);
    auto* sums=SHARED?reinterpret_cast<rax_i16*>(ds+cols/32):nullptr;
    // Each final iteration contains whole 32-lane quantization groups.
    for(unsigned i=tid;i<((cols+127)/128)*128;i+=128)
        rax_prepare_lane(x,cols,i,q,ds,sums);
    __syncthreads();
#endif
    float acc[tile]={};
    for(unsigned b=tid/parts;b<blocks;b+=step){
        const auto* qb=q+rax_size(b)*(S::n/4);
        const auto* db=ds+rax_size(b)*(S::n/32);
        const auto* xb=x+rax_size(b)*S::n;
        const auto* sb=SHARED?sums+rax_size(b)*(S::n/8):nullptr;
        #pragma unroll
        for(unsigned j=0;j<tile;++j)if(first+j<rows){
            const auto* p=w+(rax_size(first+j)*blocks+b)*S::stride;
            acc[j]=ordered_accumulate<T,SHARED,PAIRED>(acc[j],p,part,qb,db,xb,sb);
        }
    }
    if(tid>=32){
        #pragma unroll
        for(unsigned j=0;j<tile;++j)partials[j][tid-32]=acc[j];
    }
    __syncthreads();
    if(tid>=32)return;
    #pragma unroll
    for(unsigned j=0;j<tile;++j)if(first+j<rows){
        float v=acc[j];v+=partials[j][lane];v+=partials[j][lane+32];v+=partials[j][lane+64];
        for(unsigned k=16;k;k>>=1)v+=__shfl_xor_sync(0xffffffffu,v,k);
        if(!lane)y[first+j]=v;
    }
}
