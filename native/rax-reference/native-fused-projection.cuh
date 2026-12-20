// NVRTC fragment included twice for the two routed tile-four programs.
// The prepared variant consumes the existing scratch; the fused variant
// quantizes inside the CTA. Both retain canonical ordered row arithmetic.
#if RAX_ROUTED_PREPARED
extern "C" __global__ void rax_native_prepared_tile(
#else
extern "C" __global__ void rax_native_fused(
#endif
    const rax_u8* weights,const ExpertRegion* table,const float* inputs,
    const rax_i32* ids,float* outputs,rax_u32* status,const rax_u8* scratch,
    const rax_u32* memo_hit){
    constexpr int T=RAX_TYPE;
    constexpr bool PAIRED=RAX_PAIRED,INDIRECT=RAX_INDIRECT;
    constexpr unsigned rows=RAX_ROWS,cols=RAX_COLS,experts=RAX_EXPERTS;
    constexpr unsigned vectors=RAX_VECTORS,tile=4;
    constexpr rax_size expert_bytes=RAX_EXPERT_BYTES,scratch_stride=RAX_SCRATCH_STRIDE;
    using S=QSpec<T>;
    constexpr unsigned blocks=cols/S::n,parts=16,step=8;
    const unsigned tid=threadIdx.x,lane=tid%32,part=tid%parts;
    const unsigned slot=blockIdx.y,first=blockIdx.x*tile;
    const int id=ids[slot];
    unsigned error=id>=0&&unsigned(id)<experts?0u:1u;
    float* y=outputs+rax_size(slot)*rows;
    if(memo_hit&&*memo_hit){
        if(!tid&&!first)status[slot]=error;
        if(error&&!tid)for(unsigned j=0;j<tile&&first+j<rows;++j)
            y[first+j]=__int_as_float(0x7fc00000);
        return;
    }
    const rax_u8* w=nullptr;
    if(!error){
        if constexpr(INDIRECT){
            const auto region=table[unsigned(id)];
            if(!region.address||region.address%4||region.length<expert_bytes||
               region.length>~rax_u64(0)-region.address)error=2;
            else w=reinterpret_cast<const rax_u8*>(static_cast<rax_uptr>(region.address));
        }else w=weights+rax_size(id)*expert_bytes;
    }
    if(!tid&&!first)status[slot]=error;
    if(error){
        if(!tid)for(unsigned j=0;j<tile&&first+j<rows;++j)
            y[first+j]=__int_as_float(0x7fc00000);
        return;
    }
    const unsigned input_slot=vectors==1?0:slot;
    const auto* x=inputs+rax_size(input_slot)*cols;
    __shared__ float partials[tile][96];
#if RAX_ROUTED_PREPARED
    const auto* packed=scratch+rax_size(input_slot)*scratch_stride;
    const auto* q=reinterpret_cast<const rax_u32*>(packed);
    const auto* ds=reinterpret_cast<const float2*>(packed+cols);
    const auto* sums=reinterpret_cast<const rax_i16*>(ds+cols/32);
#else
    __shared__ __align__(8) rax_u8 packed[cols*3/2];
    auto* q=reinterpret_cast<rax_u32*>(packed);
    auto* ds=reinterpret_cast<float2*>(packed+cols);
    auto* sums=reinterpret_cast<rax_i16*>(ds+cols/32);
    // K-block aligned: every iteration has complete warps.
    for(unsigned i=tid;i<cols;i+=128)rax_prepare_lane(x,cols,i,q,ds,sums);
    __syncthreads();
#endif
    float acc[tile]={};
    for(unsigned b=tid/parts;b<blocks;b+=step){
        const auto* qb=q+rax_size(b)*(S::n/4);
        const auto* db=ds+rax_size(b)*(S::n/32);
        const auto* xb=x+rax_size(b)*S::n;
        const auto* sb=sums+rax_size(b)*(S::n/8);
        #pragma unroll
        for(unsigned j=0;j<tile;++j)if(first+j<rows){
            const auto* p=w+(rax_size(first+j)*blocks+b)*S::stride;
            acc[j]=ordered_accumulate<T,true,PAIRED>(acc[j],p,part,qb,db,xb,sb);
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
