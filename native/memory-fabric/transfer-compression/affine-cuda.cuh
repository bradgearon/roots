#pragma once
#include "affine-assembly.h"
#include "compression-cuda.cuh"
#include <cub/device/device_reduce.cuh>
#include <mma.h>
#include "affine-repack.cuh"
namespace roots::memory::affine {
namespace gpu=compression::gpu;
namespace kernels {
inline constexpr word threads=128,warps=threads/32;
static __device__ integer warp_dot(const descriptor* ad,const word* ap,word ai,metadata ma,
                                   const descriptor* bd,const word* bp,word bi,metadata mb,word n){
    const word lane=threadIdx.x%32;
    const auto a=ad[ai],b=bd[bi];word sa=0,sb=0,cross=0;
    for(word j=lane;j<(n+3)/4;j+=32){
        const word x=lanes(ap,a,j,n),y=lanes(bp,b,j,n);
        sa=__dp4a(x,0x01010101u,sa);
        sb=__dp4a(y,0x01010101u,sb);
        cross=__dp4a(x,y,cross);
    }
    for(int k=16;k;k/=2){
        sa+=__shfl_down_sync(0xffffffffu,sa,k);
        sb+=__shfl_down_sync(0xffffffffu,sb,k);
        cross+=__shfl_down_sync(0xffffffffu,cross,k);
    }
    return lane==0?correct_dot(a,b,ma,mb,n,sa,sb,cross):0;
}
static __global__ void dot_partials(const descriptor* ad,const word* ap,metadata ma,
                                   const descriptor* bd,const word* bp,metadata mb,
                                   word n,word nb,integer* out){
    const word b=blockIdx.x*warps+threadIdx.x/32;
    if(b>=nb)return;
    const word remain=n-b*block_words,len=remain<block_words?remain:block_words;
    const integer v=warp_dot(ad,ap,b,ma,bd,bp,b,mb,len);
    if(threadIdx.x%32==0)out[b]=v;
}
static __global__ void matrix(const descriptor* ad,const word* ap,metadata ma,
                              const descriptor* xd,const word* xp,metadata mx,
                              word k,word nb,integer* out){
    const word r=blockIdx.x,w=threadIdx.x/32;
    integer partial=0;
    for(word b=w;b<nb;b+=warps){
        const word remain=k-b*block_words,len=remain<block_words?remain:block_words;
        partial+=warp_dot(ad,ap,r*nb+b,ma,xd,xp,b,mx,len);
    }
    __shared__ integer shared[warps];
    if(threadIdx.x%32==0)shared[w]=partial;
    __syncthreads();
    if(threadIdx.x==0){
        integer total=0;for(word i=0;i<warps;++i)total+=shared[i];out[r]=total;
    }
}
// One CTA owns one output codec block. Each warp computes complete rows,
// converts their int64 accumulator in registers, and publishes only a
// bounded shared int32 tile. No global dense accumulator is allocated.
inline constexpr word fused_threads=256,fused_warps=fused_threads/32,slot_words=block_words/4;
static_assert(block_words==fused_threads);
static __global__ void matrix_pack_tiles(const descriptor* ad,const word* ap,metadata ma,
        const descriptor* xd,const word* xp,metadata mx,word rows,word k,word nb,
        int delta,repack_op op,descriptor* desc,word* sizes,word* provisional,
        repack_kernels::summary* stats){
    const word tile=blockIdx.x,first=tile*block_words,t=threadIdx.x;
    const word len=rows-first<block_words?rows-first:block_words;
    const word w=t/32,lane=t%32;
    __shared__ std::int32_t values[block_words];
    __shared__ int mins[fused_warps],maxs[fused_warps];
    __shared__ word gcds[fused_warps],bad;
    __shared__ int base;
    __shared__ word stride,bits,used;
    if(!t)bad=0;
    __syncthreads();
    for(word j=w;j<len;j+=fused_warps){
        integer sum=0;
        for(word b=0;b<nb;++b){
            const word remain=k-b*block_words,n=remain<block_words?remain:block_words;
            sum+=warp_dot(ad,ap,(first+j)*nb+b,ma,xd,xp,b,mx,n);
        }
        if(!lane){
            std::int32_t v=0;
            if(!regrid(sum,delta,op.bias,op.relu,v,op.round_grid))atomicOr(&bad,1u);
            values[j]=v;
        }
    }
    __syncthreads();
    const int v=t<len?values[t]:0;
    int lo=t<len?v:int(grid_limit),hi=t<len?v:-int(grid_limit);
    for(int j=16;j;j/=2){
        const int l=__shfl_down_sync(0xffffffffu,lo,j),h=__shfl_down_sync(0xffffffffu,hi,j);
        lo=l<lo?l:lo;hi=h>hi?h:hi;
    }
    if(!lane){mins[w]=lo;maxs[w]=hi;}
    __syncthreads();
    if(!t){
        lo=mins[0];hi=maxs[0];
        for(word i=1;i<fused_warps;++i){lo=mins[i]<lo?mins[i]:lo;hi=maxs[i]>hi?maxs[i]:hi;}
        base=lo;const u64 envelope=u64(lo<0?-integer(lo):integer(lo))+u64(integer(hi)-lo);
        if(envelope>u64(grid_limit))bad|=2u;
        if(!bad)atomicMax(&stats->bound,word(envelope));
    }
    __syncthreads();
    // Use unsigned differences (their maximum is below UINT32_MAX).
    word g=t<len?word(integer(v)-base):0;
    for(int j=16;j;j/=2)g=gcd_word(g,__shfl_down_sync(0xffffffffu,g,j));
    if(!lane)gcds[w]=g;
    __syncthreads();
    if(!t){
        g=0;hi=maxs[0];
        for(word i=0;i<fused_warps;++i){g=gcd_word(g,gcds[i]);hi=maxs[i]>hi?maxs[i]:hi;}
        stride=g;
        const word high=g?word(integer(hi)-base)/g:0;
        if(high>255)bad|=2u;
        bits=bad?0:output_width(high,op.all_widths);
        used=(len*bits+31)/32;
        desc[tile]={base,stride,0,bits};
        sizes[tile]=used;
        if(bad)atomicOr(&stats->invalid,bad);
    }
    __syncthreads();
    if(t<used){
        word payload=0;
        for(word j=t*32/bits;j<len&&j*bits<(t+1)*32;++j){
            const word q=word((integer(values[j])-base)/stride);
            payload|=word_contribution(q,j,bits,t);
        }
        provisional[tile*slot_words+t]=payload;
    }
}
// Compact only packed slots, not full accumulator values. Constant blocks
// copy zero bytes. Each tile updates its own descriptor offset.
static __global__ void compact_tiles(descriptor* desc,const word* sizes,const word* offsets,
                                    const word* provisional,word* out,word nb){
    const word b=blockIdx.x*warps+threadIdx.x/32,lane=threadIdx.x%32;
    if(b>=nb)return;
    const word offset=offsets[b],size=sizes[b];
    if(!lane)desc[b].offset=offset;
    for(word i=lane;i<size;i+=32)out[offset+i]=provisional[b*slot_words+i];
}

enum class batch_backend { dp4a, tensor_core };
static __global__ void batch_dp4a(const descriptor* ad,const word* ap,metadata ma,
        const descriptor* xd,const word* xp,metadata mx,word batch,word nb,integer* out){
    const word r=blockIdx.x/batch,c=blockIdx.x%batch,w=threadIdx.x/32;
    integer partial=0;
    for(word b=w;b<nb;b+=warps)
        partial+=warp_dot(ad,ap,r*nb+b,ma,xd,xp,c*nb+b,mx,block_words);
    __shared__ integer sums[warps];
    if(threadIdx.x%32==0)sums[w]=partial;
    __syncthreads();
    if(!threadIdx.x){
        integer total=0;for(word i=0;i<warps;++i)total+=sums[i];
        out[blockIdx.x]=total;
    }
}
// One warp per 16x16 output tile. Each 256-wide RAC1 group has fixed
// offsets/strides. U4 lanes expand to U8 only in bounded shared tiles.
static __global__ void batch_tensor_core(const descriptor* ad,const word* ap,metadata ma,
        const descriptor* xd,const word* xp,metadata mx,word rows,word batch,word nb,
        word batch_tiles,integer* out){
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    namespace wmma=nvcuda::wmma;
    const word lane=threadIdx.x,first_r=(blockIdx.x/batch_tiles)*16,first_c=(blockIdx.x%batch_tiles)*16;
    // Each 16x16 subtile starts at a 32-byte aligned address.
    __shared__ __align__(32) word lhs[16][16][4],rhs[16][16][4];
    __shared__ __align__(32) int cross[256];
    __shared__ descriptor a_desc[16],x_desc[16];
    __shared__ word sa[16],sx[16];
    integer accum[8]={};
    for(word b=0;b<nb;++b){
        if(lane<16){
            const word r=first_r+lane;
            a_desc[lane]=r<rows?ad[r*nb+b]:descriptor{};
        }else{
            const word c=first_c+lane-16;
            x_desc[lane-16]=c<batch?xd[c*nb+b]:descriptor{};
        }
        __syncwarp();
        for(word j=lane;j<1024;j+=32){
            const word row=j/64,g=j%64;
            lhs[g/4][row][g%4]=lanes(ap,a_desc[row],g);
            rhs[g/4][row][g%4]=lanes(xp,x_desc[row],g);
        }
        __syncwarp();
        word sum=0;
        if(lane<16){
            for(word g=0;g<64;++g)sum=__dp4a(lhs[g/4][lane][g%4],0x01010101u,sum);
            sa[lane]=sum;
        }else{
            for(word g=0;g<64;++g)sum=__dp4a(rhs[g/4][lane-16][g%4],0x01010101u,sum);
            sx[lane-16]=sum;
        }
        __syncwarp();
        wmma::fragment<wmma::accumulator,16,16,16,int> cf;
        wmma::fill_fragment(cf,0);
        for(word k=0;k<16;++k){
            wmma::fragment<wmma::matrix_a,16,16,16,unsigned char,wmma::row_major> af;
            wmma::fragment<wmma::matrix_b,16,16,16,unsigned char,wmma::col_major> xf;
            wmma::load_matrix_sync(af,reinterpret_cast<const unsigned char*>(&lhs[k][0][0]),16);
            wmma::load_matrix_sync(xf,reinterpret_cast<const unsigned char*>(&rhs[k][0][0]),16);
            wmma::mma_sync(cf,af,xf,cf);
        }
        wmma::store_matrix_sync(cross,cf,16,wmma::mem_row_major);
        __syncwarp();
        for(word j=lane;j<256;j+=32){
            const word r=j/16,c=j%16;
            if(first_r+r<rows&&first_c+c<batch)
                accum[j/32]+=correct_dot(a_desc[r],x_desc[c],ma,mx,block_words,sa[r],sx[c],word(cross[j]));
        }
        __syncwarp();
    }
    for(word j=lane;j<256;j+=32){
        const word r=first_r+j/16,c=first_c+j%16;
        if(r<rows&&c<batch)out[size_t(r)*batch+c]=accum[j/32];
    }
#else
    asm volatile("trap;");
#endif
}

}
using batch_backend=kernels::batch_backend;
struct device_result {
    gpu::buffer<integer> grid;word count;int exponent;int device=-1;bool exact=false;double absolute_error=0;
};
// CPU reference packing + one upload; all subsequent math is GPU-resident.
// Owner serializes calls, keeps current device/stream alive, and retains
// results until retirement. No raw pointers or untrusted format import.
class device_tensor {
    word n_;int device_=-1;
    state state_;
    gpu::buffer<descriptor> desc_;
    gpu::buffer<word> data_;
    u64 bytes_;
    device_tensor(word n,int device,repacked_device&& p)
      :n_(n),device_(device),state_(p.transform),desc_(std::move(p.desc)),data_(std::move(p.payload)),
       bytes_(u64(blocks(n))*sizeof(descriptor)+u64(p.data_words)*4){}
    void current()const{
        int d=-1;gpu::check(cudaGetDevice(&d),"RAC1 current device");
        if(!n_||!desc_.get()||d!=device_)throw std::invalid_argument("RAC1 empty tensor or device mismatch");
    }
public:
    device_tensor(const image& src,cudaStream_t stream)
      :n_(src.count()),state_(src.transform()),desc_(src.descriptors().size()),
       data_(src.payload().size()),bytes_(src.resident_bytes()){
        gpu::check(cudaGetDevice(&device_),"RAC1 device");
        try{
            gpu::check(cudaMemcpyAsync(desc_.get(),src.descriptors().data(),src.descriptors().size()*sizeof(descriptor),cudaMemcpyHostToDevice,stream),"RAC1 descriptor upload");
            if(!src.payload().empty())gpu::check(cudaMemcpyAsync(data_.get(),src.payload().data(),src.payload().size()*4,cudaMemcpyHostToDevice,stream),"RAC1 lane upload");
            gpu::check(cudaStreamSynchronize(stream),"RAC1 upload retired");
        }catch(...){gpu::retire_on_error(stream);throw;}
    }
    device_tensor(const device_tensor&)=delete;
    device_tensor& operator=(const device_tensor&)=delete;
    // Transfer sole ownership of retired CUDA allocations. A moved-from
    // tensor is empty and cannot execute on any device. Assignment stays
    // disabled to avoid replacing an allocation on the wrong device.
    device_tensor(device_tensor&& other)noexcept
      :n_(std::exchange(other.n_,0)),device_(std::exchange(other.device_,-1)),
       state_(other.state_),desc_(std::move(other.desc_)),data_(std::move(other.data_)),
       bytes_(std::exchange(other.bytes_,0)){}
    device_tensor& operator=(device_tensor&&)=delete;
    static device_tensor repack_exact(const device_result& r,repack_op op,cudaStream_t stream){
        int d=-1;gpu::check(cudaGetDevice(&d),"RAC1 graph device");
        if(d!=r.device||!r.exact||r.absolute_error!=0||op.round_grid)throw std::invalid_argument("RAC1 exact result provenance or device");
        return device_tensor(r.count,d,repack_accumulator(r.grid.get(),r.count,r.exponent,op,stream));
    }
    static device_tensor repack_bounded(const device_result& r,repack_op op,double budget,cudaStream_t stream){
        int d=-1;gpu::check(cudaGetDevice(&d),"RAC1 bounded graph device");
        if(d!=r.device||r.exact!=(r.absolute_error==0))
            throw std::invalid_argument("RAC1 bounded result provenance or device");
        op.round_grid=true;
        return device_tensor(r.count,d,repack_accumulator(r.grid.get(),r.count,r.exponent,op,stream,r.absolute_error,budget));
    }
    double error_bound()const{return state_.error_bound();}
    const state& transform()const{return state_;}
    word count()const{return n_;}
    u64 resident_bytes()const{return bytes_;}
    // No device writes, kernel launches, or payload copies for these operations.
    void add_grid(integer b){state_.add_grid(b);}
    void add_float(float b){state_.add_grid(float_grid(b,state_.get().exponent,true));}
    void mul_grid(integer a){state_.mul_grid(a);}
    void shift_exponent(int e){state_.shift_exponent(e);}
    void mul_dyadic(integer a,int e){state_.mul_dyadic(a,e);}
    device_result dot(const device_tensor& b,cudaStream_t stream)const{
        current();b.current();
        if(n_!=b.n_)throw std::invalid_argument("RAC1 GPU dot extent");
        const auto astate=state_.get(),bstate=b.state_.get();
        dot_bound(astate,bstate,n_);
        const word nb=blocks(n_);
        gpu::buffer<integer> partial(nb);
        const double error=product_error_bound(state_,b.state_,n_);
        device_result out{gpu::buffer<integer>(1),1,astate.exponent+bstate.exponent,device_,error==0,error};
        gpu::buffer<unsigned char> scratch;
        try{
            kernels::dot_partials<<<(nb+kernels::warps-1)/kernels::warps,kernels::threads,0,stream>>>(desc_.get(),data_.get(),astate,b.desc_.get(),b.data_.get(),bstate,n_,nb,partial.get());
            gpu::check(cudaGetLastError(),"RAC1 dot partials");
            size_t size=0;
            gpu::check(cub::DeviceReduce::Sum(nullptr,size,partial.get(),out.grid.get(),int(nb),stream),"RAC1 reduce size");
            scratch=gpu::buffer<unsigned char>(size);
            gpu::check(cub::DeviceReduce::Sum(scratch.get(),size,partial.get(),out.grid.get(),int(nb),stream),"RAC1 reduce");
            gpu::check(cudaStreamSynchronize(stream),"RAC1 dot retired");
        }catch(...){gpu::retire_on_error(stream);throw;}
        return out;
    }
    device_result matvec(word rows,word k,const device_tensor& x,cudaStream_t stream)const{
        current();x.current();matrix_geometry(n_,rows,k,x.n_);
        const auto ma=state_.get(),mx=x.state_.get();
        dot_bound(ma,mx,k);
        const double error=product_error_bound(state_,x.state_,k);
        device_result out{gpu::buffer<integer>(rows),rows,ma.exponent+mx.exponent,device_,error==0,error};
        try{
            kernels::matrix<<<rows,kernels::threads,0,stream>>>(desc_.get(),data_.get(),ma,x.desc_.get(),x.data_.get(),mx,k,blocks(k),out.grid.get());
            gpu::check(cudaGetLastError(),"RAC1 matvec");
            gpu::check(cudaStreamSynchronize(stream),"RAC1 matvec retired");
        }catch(...){gpu::retire_on_error(stream);throw;}
        return out;
    }

    // X consists of independent activation rows. Result layout [rows,batch].
    device_result matmul_batch(word rows,word k,word batch,const device_tensor& x,
                              batch_backend backend,cudaStream_t stream)const{
        current();x.current();
        if(!rows||!k||k%block_words||!batch||batch>64||
           u64(rows)*k!=n_||u64(batch)*k!=x.n_||u64(rows)*batch>max_words)
            throw std::invalid_argument("RAC1 batch matrix geometry");
        const auto ma=state_.get(),mx=x.state_.get();dot_bound(ma,mx,k);
        if(backend!=batch_backend::dp4a&&backend!=batch_backend::tensor_core)
            throw std::invalid_argument("RAC1 batch backend");
        if(backend==batch_backend::tensor_core){
            cudaDeviceProp prop{};
            gpu::check(cudaGetDeviceProperties(&prop,device_),"RAC1 MMA properties");
            if(prop.major*10+prop.minor<75)throw std::invalid_argument("RAC1 U8 WMMA requires SM75+");
        }
        const word count=rows*batch,nb=blocks(k);
        const double error=product_error_bound(state_,x.state_,k);
        device_result out{gpu::buffer<integer>(count),count,ma.exponent+mx.exponent,device_,error==0,error};
        try{
            if(backend==batch_backend::tensor_core){
                const word bt=(batch+15)/16,tiles=((rows+15)/16)*bt;
                kernels::batch_tensor_core<<<tiles,32,0,stream>>>(desc_.get(),data_.get(),ma,x.desc_.get(),x.data_.get(),mx,rows,batch,nb,bt,out.grid.get());
            }else{
                kernels::batch_dp4a<<<count,kernels::threads,0,stream>>>(desc_.get(),data_.get(),ma,x.desc_.get(),x.data_.get(),mx,batch,nb,out.grid.get());
            }
            gpu::check(cudaGetLastError(),"RAC1 batch matrix");
            gpu::check(cudaStreamSynchronize(stream),"RAC1 batch retired");
        }catch(...){gpu::retire_on_error(stream);throw;}
        return out;
    }
    // Fused exact MATVEC -> grid shift -> bias/ReLU -> pack. The output
    // tile is shared memory only; global provisional storage is bounded
    // by one packed byte per row rounded to a codec block. No int64
    // accumulator array or dense float intermediate crosses kernel boundaries.
    device_tensor matvec_packed(word rows,word k,const device_tensor& x,repack_op op,cudaStream_t stream)const{
        if(state_.error_bound()!=0||x.state_.error_bound()!=0||op.round_grid)
            throw std::invalid_argument("RAC1 exact fused provenance");
        return matvec_packed_impl(rows,k,x,op,0,stream);
    }
    device_tensor matvec_packed_bounded(word rows,word k,const device_tensor& x,repack_op op,double budget,cudaStream_t stream)const{
        op.round_grid=true;
        return matvec_packed_impl(rows,k,x,op,budget,stream);
    }
private:
    device_tensor matvec_packed_impl(word rows,word k,const device_tensor& x,repack_op op,double budget,cudaStream_t stream)const{
        current();x.current();matrix_geometry(n_,rows,k,x.n_);
        const auto ma=state_.get(),mx=x.state_.get();
        dot_bound(ma,mx,k);const int exponent=ma.exponent+mx.exponent;
        const double total_error=bounded_output_error(exponent,op,product_error_bound(state_,x.state_,k),budget);
        const word nb=blocks(rows);
        gpu::buffer<descriptor> desc(nb);
        gpu::buffer<word> sizes(nb+1),offset(nb+1),provisional(size_t(nb)*kernels::slot_words),payload;
        gpu::buffer<repack_kernels::summary> info(1);
        gpu::buffer<unsigned char> scratch;
        repack_kernels::summary summary{};word data_words=0;
        try{
            gpu::check(cudaMemsetAsync(info.get(),0,sizeof(summary),stream),"RAC1 fused status");
            kernels::matrix_pack_tiles<<<nb,kernels::fused_threads,0,stream>>>(desc_.get(),data_.get(),ma,x.desc_.get(),x.data_.get(),mx,rows,k,blocks(k),exponent-op.exponent,op,desc.get(),sizes.get(),provisional.get(),info.get());
            gpu::check(cudaGetLastError(),"RAC1 fused tile matvec");
            gpu::check(cudaMemsetAsync(sizes.get()+nb,0,sizeof(word),stream),"RAC1 fused scan sentinel");
            size_t temp=0;
            gpu::check(cub::DeviceScan::ExclusiveSum(nullptr,temp,sizes.get(),offset.get(),int(nb+1),stream),"RAC1 fused scan size");
            scratch=gpu::buffer<unsigned char>(temp);
            gpu::check(cub::DeviceScan::ExclusiveSum(scratch.get(),temp,sizes.get(),offset.get(),int(nb+1),stream),"RAC1 fused scan");
            gpu::check(cudaMemcpyAsync(&summary,info.get(),sizeof(summary),cudaMemcpyDeviceToHost,stream),"RAC1 fused read status");
            gpu::check(cudaMemcpyAsync(&data_words,offset.get()+nb,sizeof(word),cudaMemcpyDeviceToHost,stream),"RAC1 fused read size");
            gpu::check(cudaStreamSynchronize(stream),"RAC1 fused analyze retired");
            if(summary.invalid)throw std::invalid_argument("RAC1 fused exact output rejected");
            if(summary.bound>u64(grid_limit)||data_words>(rows+3)/4)throw std::runtime_error("RAC1 fused metadata invalid");
            payload=gpu::buffer<word>(data_words);
            kernels::compact_tiles<<<(nb+kernels::warps-1)/kernels::warps,kernels::threads,0,stream>>>(desc.get(),sizes.get(),offset.get(),provisional.get(),payload.get(),nb);
            gpu::check(cudaGetLastError(),"RAC1 fused compact");
            gpu::check(cudaStreamSynchronize(stream),"RAC1 fused compact retired");
        }catch(...){gpu::retire_on_error(stream);throw;}
        return device_tensor(rows,device_,repacked_device{std::move(desc),std::move(payload),data_words,state(summary.bound,op.exponent,total_error)});
    }
public:
    // Explicit diagnostic readback, never used in the timed graph. Compares
    // every encoded descriptor and payload word against the CPU oracle.
    bool matches_encoding(const image& ref,cudaStream_t stream)const{
        current();
        const auto a=state_.get(),b=ref.transform().get();
        if(n_!=ref.count()||bytes_!=ref.resident_bytes()||a.gain!=b.gain||a.bias!=b.bias||
           a.bound!=b.bound||a.exponent!=b.exponent||state_.error_bound()!=ref.transform().error_bound())return false;
        std::vector<descriptor> d(ref.descriptors().size());
        std::vector<word> p(ref.payload().size());
        try{
            gpu::check(cudaMemcpyAsync(d.data(),desc_.get(),d.size()*sizeof(descriptor),cudaMemcpyDeviceToHost,stream),"RAC1 diagnostic descriptor read");
            if(!p.empty())gpu::check(cudaMemcpyAsync(p.data(),data_.get(),p.size()*sizeof(word),cudaMemcpyDeviceToHost,stream),"RAC1 diagnostic lane read");
            gpu::check(cudaStreamSynchronize(stream),"RAC1 diagnostic retired");
        }catch(...){gpu::retire_on_error(stream);throw;}
        for(size_t i=0;i<d.size();++i){
            const auto x=d[i],y=ref.descriptors()[i];
            if(x.base!=y.base||x.stride!=y.stride||x.offset!=y.offset||x.bits!=y.bits)return false;
        }
        return p==ref.payload();
    }

};
}
