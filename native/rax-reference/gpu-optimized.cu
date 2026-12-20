#include "rax-reference.hpp"
#include "rax-packed.cuh"
#include "rax-runtime.h"
#include <array>
#include <memory>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
using namespace roots::rax2;
void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
template<class T> struct Dev{
    T* p{};std::size_t n;
    explicit Dev(std::size_t count):n(count){if(n)ck(cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(T)));}
    ~Dev(){if(p)cudaFree(p);}
    Dev(const Dev&)=delete;Dev& operator=(const Dev&)=delete;
    void upload(const std::vector<T>& v){need(v.size()==n,"upload size");if(n)ck(cudaMemcpy(p,v.data(),n*sizeof(T),cudaMemcpyHostToDevice));}
    std::vector<T> read()const{std::vector<T> v(n);if(n)ck(cudaMemcpy(v.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost));return v;}
};
struct Event{cudaEvent_t e{};Event(){ck(cudaEventCreate(&e));}~Event(){cudaEventDestroy(e);}};
template<class F> double time_gpu(F f,unsigned iterations=60){
    for(unsigned i=0;i<4;++i)f();ck(cudaDeviceSynchronize());
    Event a,b;ck(cudaEventRecord(a.e));for(unsigned i=0;i<iterations;++i)f();
    ck(cudaEventRecord(b.e));ck(cudaEventSynchronize(b.e));float ms=0;
    ck(cudaEventElapsedTime(&ms,a.e,b.e));return 1000.0*ms/iterations;
}
template<class W> __device__ __forceinline__ int dp(W a,W b){
    int v=__dp4a(int(std::uint32_t(a)),int(std::uint32_t(b)),0);
    if constexpr(sizeof(W)==8)v=__dp4a(int(std::uint32_t(a>>32)),int(std::uint32_t(b>>32)),v);
    return v;
}
template<class T> __device__ __forceinline__ T warp_sum(T x){
    for(unsigned step=16;step;step>>=1)x+=__shfl_down_sync(0xffffffffu,x,step);return x;
}
__device__ __forceinline__ unsigned packed_id(const std::uint8_t* p,std::size_t i,unsigned bits){
    if(!bits)return 0;std::size_t pos=i*bits;unsigned s=unsigned(pos%8);
    const auto* q=p+pos/8;unsigned v=q[0];if(s+bits>8)v|=unsigned(q[1])<<8;
    return (v>>s)&((1u<<bits)-1);
}
template<class W> __global__ void make_lut(const W* d,const W* x,int* lut,unsigned groups,unsigned n){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<groups*n)lut[i]=dp(d[i/groups],x[i%groups]);
}
template<class W> __global__ void warp_dense(const W* w,const W* x,int* y,unsigned rows,unsigned groups){
    unsigned r=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
    if(r>=rows)return;
    int v=0;for(unsigned k=lane;k<groups;k+=32)v+=dp(w[std::size_t(r)*groups+k],x[k]);
    v=warp_sum(v);if(!lane)y[r]=v;
}
template<bool BYTE> __global__ void warp_lut(const std::uint8_t* codes,const int* lut,int* y,unsigned rows,unsigned groups,unsigned bits){
    unsigned r=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
    if(r>=rows)return;
    int v=0;for(unsigned k=lane;k<groups;k+=32){
        auto i=std::size_t(r)*groups+k;
        unsigned id=BYTE?codes[i]:packed_id(codes,i,bits);
        v+=lut[std::size_t(id)*groups+k];
    }
    v=warp_sum(v);if(!lane)y[r]=v;
}
template<class W,bool BYTE> __global__ void warp_fused(const std::uint8_t* codes,const W* dict,const W* x,int* y,unsigned rows,unsigned groups,unsigned n,unsigned bits){
    __shared__ W bank[256];
    for(unsigned i=threadIdx.x;i<n;i+=blockDim.x)bank[i]=dict[i];
    __syncthreads();
    unsigned r=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
    if(r>=rows)return;
    int v=0;for(unsigned k=lane;k<groups;k+=32){
        auto i=std::size_t(r)*groups+k;
        unsigned id=BYTE?codes[i]:packed_id(codes,i,bits);
        v+=dp(bank[id],x[k]);
    }
    v=warp_sum(v);if(!lane)y[r]=v;
}
template<class W> std::vector<W> pack_words(const std::vector<std::int8_t>& a,unsigned rows,unsigned cols){
    constexpr unsigned l=sizeof(W);unsigned groups=(cols+l-1)/l;
    std::vector<W> v(std::size_t(rows)*groups);
    for(unsigned r=0;r<rows;++r)for(unsigned c=0;c<cols;++c)
        v[std::size_t(r)*groups+c/l]|=W(std::uint8_t(a[std::size_t(r)*cols+c]))<<(8*(c%l));
    return v;
}
template<class W> void reference_bench(unsigned rows,unsigned cols,unsigned dict_n,bool bench){
    constexpr unsigned lanes=sizeof(W);
    std::mt19937 rng(123);std::vector<std::int8_t> vocab(dict_n*lanes),w(std::size_t(rows)*cols),x(cols);
    for(auto& v:vocab)v=std::int8_t(int(rng()%256)-128);
    for(unsigned r=0;r<rows;++r)for(unsigned c=0;c<cols;c+=lanes){
        unsigned k=rng()%dict_n;for(unsigned j=0;j<lanes&&c+j<cols;++j)w[std::size_t(r)*cols+c+j]=vocab[k*lanes+j];
    }
    auto m=compile(w,rows,cols,lanes,256);m.validate();need(m.words.packed(),"expected packed test matrix");
    unsigned groups=m.groups(),d=unsigned(m.words.dict.size());need(d<=256,"dictionary cap");
    std::vector<W> dict;for(U v:m.words.dict)dict.push_back(W(v));
    auto native=pack_words<W>(w,rows,cols);
    std::vector<std::uint8_t> bytes(m.words.count);
    for(std::size_t i=0;i<bytes.size();++i)bytes[i]=std::uint8_t(m.words.index(i));
    Dev<W> dw(native.size()),dx(groups),dd(d);
    Dev<std::uint8_t> packed(m.words.data.size()),byteids(bytes.size());
    Dev<int> lut(std::size_t(groups)*d),out(rows);
    dw.upload(native);dd.upload(dict);packed.upload(m.words.data);byteids.upload(bytes);
    auto base=[&]{warp_dense<W><<<(rows+3)/4,128>>>(dw.p,dx.p,out.p,rows,groups);ck(cudaGetLastError());};
    auto lut_pack=[&]{make_lut<W><<<(groups*d+127)/128,128>>>(dd.p,dx.p,lut.p,groups,d);ck(cudaGetLastError());
        warp_lut<false><<<(rows+3)/4,128>>>(packed.p,lut.p,out.p,rows,groups,m.words.bits);ck(cudaGetLastError());};
    auto lut_byte=[&]{make_lut<W><<<(groups*d+127)/128,128>>>(dd.p,dx.p,lut.p,groups,d);ck(cudaGetLastError());
        warp_lut<true><<<(rows+3)/4,128>>>(byteids.p,lut.p,out.p,rows,groups,m.words.bits);ck(cudaGetLastError());};
    auto fuse_pack=[&]{warp_fused<W,false><<<(rows+3)/4,128>>>(packed.p,dd.p,dx.p,out.p,rows,groups,d,m.words.bits);ck(cudaGetLastError());};
    auto fuse_byte=[&]{warp_fused<W,true><<<(rows+3)/4,128>>>(byteids.p,dd.p,dx.p,out.p,rows,groups,d,m.words.bits);ck(cudaGetLastError());};
    for(unsigned trial=0;trial<3;++trial){
        for(auto& v:x)v=std::int8_t(int(rng()%256)-128);
        dx.upload(pack_words<W>(x,1,cols));auto expected=dense(w,rows,cols,x);
        auto validate=[&](auto f){f();ck(cudaDeviceSynchronize());auto y=out.read();
            for(unsigned r=0;r<rows;++r)need(I(y[r])==expected[r],"optimized reference parity");};
        validate(base);validate(lut_pack);validate(lut_byte);validate(fuse_pack);validate(fuse_byte);
    }
    if(bench){
        double best=time_gpu(base);
        std::cout<<"warp_reference rows="<<rows<<" cols="<<cols<<" lanes="<<lanes<<" native_us="<<best
          <<" native_bytes="<<dw.n*sizeof(W)<<" parity=yes\n";
        auto report=[&](const char* route,auto f,std::size_t resident,std::size_t scratch){
            double t=time_gpu(f);
            std::cout<<"route="<<route<<" lanes="<<lanes<<" us="<<t<<" relative_speed="<<best/t
              <<" resident_weight_bytes="<<resident<<" scratch_bytes="<<scratch<<"\n";
        };
        report("packed_transposed_lut",lut_pack,packed.n+dd.n*sizeof(W),lut.n*sizeof(int));
        report("byte_transposed_lut",lut_byte,byteids.n+dd.n*sizeof(W),lut.n*sizeof(int));
        report("packed_fused_dp4a",fuse_pack,packed.n+dd.n*sizeof(W),0);
        report("byte_fused_dp4a",fuse_byte,byteids.n+dd.n*sizeof(W),0);
    }
    else std::cout<<"warp_tail rows="<<rows<<" cols="<<cols<<" lanes="<<lanes<<" parity=yes\n";
}
// Existing GGUF formats. Read the quantized source directly; no expanded
// weights and no requantization. Activations in this qualification are int8.
using namespace roots::rax2::packed_cuda;
template<unsigned G> __global__ void activation_sum(const std::uint32_t* x,int* sum,unsigned groups){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=groups)return;
    int s=0;for(unsigned j=0;j<G/4;++j)s=__dp4a(int(x[i*(G/4)+j]),0x01010101,s);sum[i]=s;
}
// Control: one thread per quant group, using the existing external sum
// preparation. FUSED computes the same sum in registers, no extra launch.
template<int T,bool FUSED> __global__ void quant_matvec(const std::uint8_t* w,const std::uint32_t* x,const int* sums,float* y,unsigned rows,unsigned blocks){
    using S=QSpec<T>;
    unsigned r=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
    if(r>=rows)return;
    float v=0;
    for(unsigned gi=lane;gi<blocks*S::groups;gi+=32){
        unsigned k=gi/S::groups,g=gi%S::groups;
        const auto* p=w+(std::size_t(r)*blocks+k)*S::stride;
        const auto* a=x+std::size_t(gi)*(S::gw/4);
        int dot=0,sum=0;
        for(unsigned j=0;j<S::gw/4;++j){
            dot=__dp4a(int(codes4<T>(p,g,j)),int(a[j]),dot);
            if constexpr(FUSED&&S::offset)sum=__dp4a(int(a[j]),0x01010101,sum);
        }
        if constexpr(!FUSED&&S::offset)sum=sums[gi];
        v+=finish_group<T>(p,g,dot,sum);
    }
    v=warp_sum(v);if(!lane)y[r]=v;
}
// Cooperative warp: one lane per four weights, contiguous code reads,
// exact subgroup integer reduction before applying floating-point scales.
// No dense weight materialization, no global activation-sum scratch.
template<int T> __global__ void quant_cooperative(const std::uint8_t* w,const std::uint32_t* x,float* y,unsigned rows,unsigned blocks){
    using S=QSpec<T>;
    constexpr unsigned L=S::gw/4, groups_per_warp=32/L;
    unsigned r=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
    if(r>=rows)return; // entire warp exits, not partial subgroups
    unsigned j=lane%L;float v=0;
    for(unsigned base=0;base<blocks*S::groups;base+=groups_per_warp){
        unsigned gi=base+lane/L,g=gi%S::groups,k=gi/S::groups;
        bool valid=gi<blocks*S::groups;
        const std::uint8_t* p=nullptr;
        int dot=0,sum=0;
        if(valid){
            p=w+(std::size_t(r)*blocks+k)*S::stride;
            unsigned a=x[std::size_t(gi)*L+j];
            dot=__dp4a(int(codes4<T>(p,g,j)),int(a),0);
            if constexpr(S::offset)sum=__dp4a(int(a),0x01010101,0);
        }
        for(unsigned step=L/2;step;step>>=1){
            dot+=__shfl_down_sync(0xffffffffu,dot,step,L);
            if constexpr(S::offset)sum+=__shfl_down_sync(0xffffffffu,sum,step,L);
        }
        if(valid&&!j)v+=finish_group<T>(p,g,dot,sum);
    }
    v=warp_sum(v);if(!lane)y[r]=v;
}
// Independent scalar audit by logical weight index, in double precision.
struct QuantAudit{std::vector<double> y,abs_sum;};
int sbyte(unsigned v){return v<128?int(v):int(v)-256;}
unsigned quant_n(unsigned t){return t==12||t==13||t==14?256:32;}
unsigned quant_stride(unsigned t){
    switch(t){case 2:return 18;case 3:return 20;case 6:return 22;case 7:return 24;
    case 8:return 34;case 12:return 144;case 13:return 176;case 14:return 210;
    default:throw std::runtime_error("unsupported quant type");}
}
template<class X> QuantAudit scalar_quant(std::span<const std::uint8_t> raw,unsigned typ,unsigned rows,unsigned blocks,const std::vector<X>& x){
    unsigned n=quant_n(typ),stride=quant_stride(typ);
    need(x.size()==std::size_t(blocks)*n&&raw.size()==std::size_t(rows)*blocks*stride,"quant geometry");
    QuantAudit result{std::vector<double>(rows),std::vector<double>(rows)};
    auto h16=[](auto p,unsigned off){return roots::rax2::half(std::uint16_t(get_le(p,off,2)));};
    for(unsigned r=0;r<rows;++r)for(unsigned k=0;k<blocks;++k){
        auto p=raw.subspan((std::size_t(r)*blocks+k)*stride,stride);
        double d=h16(p,typ==14?208:0);
        for(unsigned i=0;i<n;++i){
            double main=0,correction=0;
            if(typ==8)main=d*sbyte(p[i+2]);
            else if(typ==2||typ==3||typ==6||typ==7){
                unsigned off=typ==2?2:typ==3?4:typ==6?6:8;
                int q=(p[off+i%16]>>(4*(i/16)))&15;
                if(typ==6||typ==7){
                    unsigned hi=typ==6?2:4;
                    q|=int((p[hi+i/8]>>(i%8))&1u)<<4;
                }
                if(typ==2)q-=8;else if(typ==6)q-=16;
                main=d*q;if(typ==3||typ==7)correction=h16(p,2);
            }else if(typ==12||typ==13){
                unsigned g=i/32,j=i%32,s,m;q4_scale(p,g,s,m);
                unsigned off=typ==12?16:48;
                unsigned q=(p[off+(g/2)*32+j]>>(4*(g%2)))&15;
                if(typ==13)q|=((p[16+j]>>g)&1u)<<4;
                main=d*s*q;correction=-h16(p,2)*m;
            }else{
                unsigned h=i/128,j=(i%128)/32,l=i%32;
                unsigned lo=(p[h*64+(j%2)*32+l]>>(j>=2?4:0))&15;
                unsigned hi=(p[128+h*32+l]>>(2*j))&3;
                main=d*sbyte(p[192+i/16])*(int(lo|hi<<4)-32);
            }
            double a=x[std::size_t(k)*n+i];result.y[r]+=(main+correction)*a;
            result.abs_sum[r]+=(std::abs(main)+std::abs(correction))*std::abs(a);
        }
    }
    return result;
}
template<int T> void run_quant(const std::vector<std::uint8_t>& raw,unsigned rows,unsigned blocks,bool real){
    using S=QSpec<T>;
    need(rows&&rows<=4096&&blocks&&blocks<=128&&std::size_t(rows)*blocks*S::stride==raw.size(),"quant sample extent");
    unsigned ng=blocks*S::groups;std::vector<std::int8_t>x(blocks*S::n);std::mt19937 rng(47);
    Dev<std::uint8_t> weights(raw.size());weights.upload(raw);
    Dev<std::uint32_t> activations(x.size()/4);
    Dev<int> sums(S::offset?ng:0);Dev<float> out(rows);
    auto serial=[&]{
        if constexpr(S::offset){activation_sum<S::gw><<<(ng+127)/128,128>>>(activations.p,sums.p,ng);ck(cudaGetLastError());}
        quant_matvec<T,false><<<(rows+3)/4,128>>>(weights.p,activations.p,sums.p,out.p,rows,blocks);ck(cudaGetLastError());
    };
    auto fused=[&]{quant_matvec<T,true><<<(rows+3)/4,128>>>(weights.p,activations.p,nullptr,out.p,rows,blocks);ck(cudaGetLastError());};
    auto coop=[&]{quant_cooperative<T><<<(rows+3)/4,128>>>(weights.p,activations.p,out.p,rows,blocks);ck(cudaGetLastError());};
    double maxerr[3]{},normalized[3]{};
    for(unsigned trial=0;trial<3;++trial){
        for(auto& v:x)v=std::int8_t(int(rng()%256)-128);
        activations.upload(pack_words<std::uint32_t>(x,1,unsigned(x.size())));
        auto expected=scalar_quant(raw,T,rows,blocks,x);
        auto audit=[&](auto fn,unsigned route){
            fn();ck(cudaDeviceSynchronize());auto got=out.read();
            for(unsigned r=0;r<rows;++r){
                double err=std::abs(double(got[r])-expected.y[r]),den=std::max(1.0,expected.abs_sum[r]);
                need(std::isfinite(got[r])&&err<=2e-5*den,"quant route GPU parity");
                maxerr[route]=std::max(maxerr[route],err);normalized[route]=std::max(normalized[route],err/den);
            }
        };
        audit(serial,0);audit(fused,1);audit(coop,2);
    }
    double timings[3][3]{};
    // Interleave repeated timing windows, median of three; each includes
    // all kernels for the route. This is resident GEMV, not decoder TPS.
    for(unsigned i=0;i<3;++i){timings[0][i]=time_gpu(serial,40);timings[1][i]=time_gpu(fused,40);timings[2][i]=time_gpu(coop,40);}
    double t[3];const char* names[]={"group_serial","group_fused","warp_cooperative"};
    unsigned best=0;
    for(unsigned i=0;i<3;++i){
        std::sort(timings[i],timings[i]+3);t[i]=timings[i][1];
        if(t[i]<t[best])best=i;
        std::cout<<"quant_gpu_type="<<T<<" actual_model="<<(real?"yes":"no")<<" rows="<<rows<<" cols="<<blocks*S::n
          <<" route="<<names[i]<<" source_bytes="<<raw.size()<<" scratch_bytes="<<(i==0?sums.n*sizeof(int):0)
          <<" max_abs_error="<<maxerr[i]<<" normalized_error="<<normalized[i]
          <<" execution_us="<<t[i]<<" min_us="<<timings[i][0]<<" max_us="<<timings[i][2]
          <<" relative_speed="<<t[0]/t[i]<<" parity=yes\n";
    }
    // Avoid selecting a noisy marginal improvement. Prefer fused route on
    // Q8_0 only if it is actually faster than the equivalent control.
    if(t[best]>0.97*t[0])best=0;
    std::cout<<"quant_selected type="<<T<<" rows="<<rows<<" cols="<<blocks*S::n
      <<" route="<<names[best]<<" speedup="<<t[0]/t[best]<<" actual_model="<<(real?"yes":"no")<<"\n";
}
template<int T> void fixture(){
    using S=QSpec<T>;
    std::mt19937 rng(T);std::vector<std::uint8_t> raw(131*7*S::stride);
    for(auto& v:raw)v=std::uint8_t(rng());
    for(std::size_t i=0;i<raw.size();i+=S::stride){
        if constexpr(T==14){raw[i+208]=0;raw[i+209]=0x34;}
        else{raw[i]=0;raw[i+1]=0x34;if constexpr(T==3||T==7||T==12||T==13){raw[i+2]=0;raw[i+3]=0x30;}}
    }
    if constexpr(T==14){
        std::vector<std::uint8_t>b(210);
        std::fill(b.begin(),b.begin()+128,std::uint8_t(0x31));
        std::fill(b.begin()+128,b.begin()+192,std::uint8_t(0xe4));
        for(unsigned g=0;g<16;++g)b[192+g]=std::uint8_t(g+1);
        b[209]=0x3c;
        std::vector<std::int8_t> ones(256,1);int q[]={-31,-15,3,19};double expected=0;
        for(unsigned g=0;g<16;++g)expected+=16.0*(g+1)*q[(g%8)/2];
        need(scalar_quant(b,14,1,1,ones).y[0]==expected,"Q6_K known layout");
    }
    if constexpr(T==2||T==3||T==6||T==7){
        std::vector<std::uint8_t>b(S::stride);b[1]=0x3c;
        constexpr unsigned off=T==2?2:T==3?4:T==6?6:8;
        std::fill(b.begin()+off,b.end(),std::uint8_t(0x31));
        if constexpr(T==3||T==7)b[3]=0x38; // +0.5
        if constexpr(T==6||T==7){constexpr unsigned hi=T==6?2:4;
            std::fill(b.begin()+hi,b.begin()+hi+4,std::uint8_t(0xaa));}
        std::vector<std::int8_t> a(32);
        double expected=0;
        for(unsigned i=0;i<32;++i){a[i]=std::int8_t(i-16);
            int q=i<16?1:3;if constexpr(T==6||T==7)q+=i%2?16:0;
            if constexpr(T==2)q-=8;else if constexpr(T==6)q-=16;
            expected+=(q+((T==3||T==7)?0.5:0.0))*a[i];}
        need(scalar_quant(b,T,1,1,a).y[0]==expected,"legacy quant known layout");
    }
    if constexpr(T==12||T==13){
        std::vector<std::uint8_t>b(S::stride);b[1]=0x3c;b[3]=0x38;
        for(unsigned j=0;j<4;++j){b[4+j]=std::uint8_t(j+1);b[8+j]=2;b[12+j]=std::uint8_t((j+5)|0x20);}
        constexpr unsigned off=T==12?16:48;
        std::fill(b.begin()+off,b.end(),std::uint8_t(0x31));
        if constexpr(T==13)std::fill(b.begin()+16,b.begin()+48,std::uint8_t(0x55));
        std::vector<std::int8_t> ones(256,1);double expected=0;
        for(unsigned g=0;g<8;++g){int q=g%2?3:1;if constexpr(T==13)q+=g%2?0:16;
            expected+=32.0*((g+1)*q-1);}
        need(scalar_quant(b,T,1,1,ones).y[0]==expected,"K quant known layout");
    }
    run_quant<T>(raw,131,7,false);
}
// Borrowed-stream, FP32 model boundary qualification.
namespace rt=roots::rax2::runtime;
struct Stream{
    cudaStream_t s{};
    Stream(){ck(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));}
    ~Stream(){cudaStreamDestroy(s);}
};
struct Graph{
    cudaGraph_t g{};cudaGraphExec_t exec{};
    ~Graph(){if(exec)cudaGraphExecDestroy(exec);if(g)cudaGraphDestroy(g);}
};
template<class F> double stream_us(F fn,cudaStream_t s){
    for(int i=0;i<4;++i)fn();
    ck(cudaStreamSynchronize(s));Event a,b;
    ck(cudaEventRecord(a.e,s));
    for(int i=0;i<40;++i)fn();
    ck(cudaEventRecord(b.e,s));ck(cudaEventSynchronize(b.e));float ms=0;
    ck(cudaEventElapsedTime(&ms,a.e,b.e));return ms*1000.0/40;
}
std::vector<double> reconstructed(const rt::Plan& p,const std::vector<float>& x,
                                  const std::vector<std::uint8_t>& bytes,double& max_abs){
    std::vector<double> a(x.begin(),x.end());max_abs=0;
    if(p.route==rt::Route::fp32)return a;
    need(bytes.size()>=p.workspace_bytes,"digit workspace audit");
    for(unsigned i=0;i<p.cols;++i){
        float sf=std::bit_cast<float>(std::uint32_t(get_le(bytes,p.scale_offset+4*(i/p.group_width),4)));
        double s=sf;
        need(std::isfinite(s),"invalid activation scale");
        if(s<0)continue;
        int h=sbyte(bytes[p.high_offset+i]),l=0;
        if(p.route==rt::Route::digit8_residual)l=sbyte(bytes[p.low_offset+i]);
        need(h>=-127&&h<=127&&l>=-127&&l<=127,"activation digit range");
        a[i]=s*(h+double(l)/128);
        double err=std::abs(a[i]-x[i]);
        double step=p.route==rt::Route::digit8_residual?s/128:s;
        double round_slack=8*std::numeric_limits<float>::epsilon()*(std::abs(double(x[i]))+s);
        need(err<=0.501*step+round_slack,"activation digit bound");
        max_abs=std::max(max_abs,err);
    }
    return a;
}
template<int T> void runtime_test(const std::vector<std::uint8_t>& raw,unsigned rows,unsigned blocks,bool real){
    using S=QSpec<T>;
    unsigned cols=blocks*S::n,experts=real?1u:2u;
    need(rows&&rows<=4096&&blocks&&blocks<=128&&std::size_t(rows)*blocks*S::stride==raw.size(),"runtime sample extent");
    std::vector<std::uint8_t> resident=raw;
    if(experts==2){
        const auto row_bytes=std::size_t(blocks)*S::stride;
        for(unsigned r=0;r<rows;++r){
            auto p=raw.begin()+std::size_t(rows-1-r)*row_bytes;
            resident.insert(resident.end(),p,p+row_bytes);
        }
    }
    Dev<std::uint8_t> weights(resident.size());weights.upload(resident);
    Dev<float> input(cols),out(rows);
    rt::Plan plans[3];
    const rt::Route routes[]={rt::Route::fp32,rt::Route::digit8,rt::Route::digit8_residual};
    const char* names[]={"fp32","digit8","digit8_residual"};
    for(unsigned k=0;k<3;++k){
        need(rt::prepare(plans[k],T,rows,cols,experts,routes[k]),"runtime prepare");
        need(plans[k].weight_bytes==resident.size(),"runtime weight size");
    }
    Dev<std::uint8_t> scratch(plans[2].workspace_bytes);Stream stream;
    auto call=[&](const rt::Plan& plan,unsigned expert){
        return rt::submit(plan,expert,weights.p,weights.n,input.p,input.n*sizeof(float),
                          out.p,out.n*sizeof(float),scratch.p,scratch.n,stream.s);
    };
    rt::Plan invalid;
    need(!rt::prepare(invalid,T,rows,cols-1,experts,rt::Route::fp32),"misaligned runtime shape accepted");
    need(!rt::prepare(invalid,999,rows,cols,experts,rt::Route::fp32),"unsupported runtime type accepted");
    auto malformed=plans[2];++malformed.scale_offset;
    need(call(malformed,0)==cudaErrorInvalidValue,"malformed runtime plan accepted");
    need(call(plans[0],experts)==cudaErrorInvalidValue,"expert range accepted");
    need(rt::submit(plans[2],0,weights.p,weights.n-1,input.p,input.n*4,out.p,out.n*4,
                    scratch.p,scratch.n,stream.s)==cudaErrorInvalidValue,"short weight span accepted");
    need(rt::submit(plans[2],0,weights.p,weights.n,input.p,input.n*4,out.p,out.n*4,
                    scratch.p,scratch.n-1,stream.s)==cudaErrorInvalidValue,"short workspace accepted");
    need(rt::submit(plans[0],0,weights.p,weights.n,input.p,input.n*4,input.p,input.n*4,
                    nullptr,0,stream.s)==cudaErrorInvalidValue,"overlapping output accepted");
    std::mt19937 rng(791+T);std::vector<float>x(cols);
    double arith[3]{},original_rel[3]{},original_norm[3]{},activation[3]{};
    for(unsigned trial=0;trial<(real?1u:2u);++trial){
        unsigned expert=trial%experts;
        for(auto& v:x)v=float(int(rng()%20001)-10000)/7191.0f;
        std::fill(x.begin(),x.begin()+S::gw,0.0f);
        if(trial&&cols>S::gw)x[S::gw]=17.25f;
        ck(cudaMemcpyAsync(input.p,x.data(),input.n*sizeof(float),cudaMemcpyHostToDevice,stream.s));
        auto w=std::span<const std::uint8_t>(resident).subspan(expert*raw.size(),raw.size());
        auto original=scalar_quant(w,T,rows,blocks,x);
        for(unsigned k=0;k<3;++k){
            ck(call(plans[k],expert));ck(cudaStreamSynchronize(stream.s));auto got=out.read();
            double max_abs=0;
            auto a=reconstructed(plans[k],x,k?scratch.read():std::vector<std::uint8_t>{},max_abs);
            activation[k]=std::max(activation[k],max_abs);
            auto expected=k?scalar_quant(w,T,rows,blocks,a):original;
            double se=0,ss=0;
            for(unsigned r=0;r<rows;++r){
                double error=std::abs(double(got[r])-expected.y[r]);
                double den=std::max(1.0,expected.abs_sum[r]);
                need(std::isfinite(got[r])&&error<=2e-5*den,"runtime arithmetic parity");
                arith[k]=std::max(arith[k],error/den);
                double original_error=double(got[r])-original.y[r];
                original_norm[k]=std::max(original_norm[k],std::abs(original_error)/std::max(1.0,original.abs_sum[r]));
                se+=original_error*original_error;ss+=original.y[r]*original.y[r];
            }
            original_rel[k]=std::max(original_rel[k],std::sqrt(se/std::max(1e-30,ss)));
        }
    }
    for(unsigned k=0;k<3;++k){
        double us=stream_us([&]{ck(call(plans[k],0));},stream.s);
        std::cout<<"fp32_runtime type="<<T<<" actual_model="<<(real?"yes":"no")
            <<" rows="<<rows<<" cols="<<cols<<" route="<<names[k]<<" execution_us="<<us
            <<" weight_bytes="<<plans[k].expert_bytes<<" workspace_bytes="<<plans[k].workspace_bytes
            <<" arithmetic_normalized_error="<<arith[k]<<" original_relative_l2="<<original_rel[k]
            <<" original_normalized_error="<<original_norm[k]<<" activation_max_abs_error="<<activation[k]
            <<" parity=yes\n";
    }
    if constexpr(T==6||T==8||T==12||T==13||T==14){
        for(auto policy:{rt::Route::q8_1_compat,rt::Route::q8_1_ordered}){
        rt::Plan compat;
        need(rt::prepare(compat,T,rows,cols,experts,policy),"compat plan");
        need(compat.group_width==32&&compat.workspace_bytes<=scratch.n,"compat workspace");
        double max_norm=0;
        for(unsigned trial=0;trial<(real?1u:2u);++trial){
            unsigned expert=trial%experts;
            // Exactly representable tie cases, zero block, and nontrivial
            // half-rounded scale. Independent host quantization oracle.
            for(unsigned g=0;g<cols/32;++g){
                float m=g==0?0.0f:g==1?127.0f:g==2?63.5f:1.1234567f;
                for(unsigned j=0;j<32;++j){
                    float v=g<=2?m/127.0f*(float(int((j*13+trial*7)%125)-62)+0.5f):
                        m*float(int(rng()%199)-99)/100.0f;
                    x[g*32+j]=g==0?0.0f:v;
                }
                x[g*32]=m;
            }
            ck(cudaMemcpyAsync(input.p,x.data(),input.n*4,cudaMemcpyHostToDevice,stream.s));
            ck(call(compat,expert));ck(cudaStreamSynchronize(stream.s));
            auto packed=scratch.read();auto got=out.read();
            std::vector<double> xq(cols),delta(cols/32),offset_bound(cols/32);
            for(unsigned g=0;g<cols/32;++g){
                float m=0;std::array<float,32> sum{};
                for(unsigned j=0;j<32;++j){sum[j]=x[g*32+j];m=std::max(m,std::abs(sum[j]));}
                for(unsigned k=16;k;k>>=1){
                    auto old=sum;
                    for(unsigned j=0;j<32;++j)sum[j]=old[j]+old[j^k];
                }
                float d=m/127.0f;
                double hd=__half2float(__float2half_rn(d)),hs=__half2float(__float2half_rn(sum[0]));
                auto getf=[&](std::size_t off){return std::bit_cast<float>(std::uint32_t(get_le(packed,off,4)));};
                need(getf(compat.scale_offset+g*8)==hd&&getf(compat.scale_offset+g*8+4)==hs,"Q8_1 half metadata parity");
                double qs=0,qa=0;
                for(unsigned j=0;j<32;++j){
                    unsigned i=g*32+j;
                    float z=m?x[i]/d:0.0f;
                    int want=int(std::round(z)),actual=sbyte(packed[i]);
                    // Division can differ by an ulp near a half boundary;
                    // exact binary tie fixtures must use round-away.
                    need(actual==want||((g>2||policy==rt::Route::q8_1_ordered)&&std::abs(actual-want)==1&&std::abs(std::abs(z-std::trunc(z))-0.5f)<2e-5f),"Q8_1 code parity");
                    xq[i]=hd*actual;qs+=xq[i];qa+=std::abs(xq[i]);
                }
                delta[g]=hs-qs;offset_bound[g]=std::abs(hs)+qa;
            }
            auto w=std::span<const std::uint8_t>(resident).subspan(expert*raw.size(),raw.size());
            auto expected=scalar_quant(w,T,rows,blocks,xq);
            if constexpr(T==6){
                // The original-sum offset is independent of the integer
                // reconstruction. Check it independently of the CUDA loop.
                for(unsigned r=0;r<rows;++r)for(unsigned k=0;k<blocks;++k){
                    double d=roots::rax2::half(std::uint16_t(get_le(w,(std::size_t(r)*blocks+k)*S::stride,2)));
                    expected.y[r]-=16*d*delta[k];
                    expected.abs_sum[r]+=16*std::abs(d)*offset_bound[k];
                }
            }
            for(unsigned r=0;r<rows;++r){
                double err=std::abs(double(got[r])-expected.y[r])/std::max(1.0,expected.abs_sum[r]);
                need(std::isfinite(got[r])&&err<=2e-5,"Q8_1 projection parity");
                max_norm=std::max(max_norm,err);
            }
        }
        double us=stream_us([&]{ck(call(compat,0));},stream.s);
        std::cout<<"q8_1_runtime type="<<T<<" actual_model="<<(real?"yes":"no")
            <<" rows="<<rows<<" cols="<<cols<<" execution_us="<<us
            <<" route="<<(policy==rt::Route::q8_1_ordered?"q8_1_ordered":"q8_1_compat")
            <<" workspace_bytes="<<compat.workspace_bytes<<" normalized_error="<<max_norm
            <<" half_metadata_parity=yes code_parity=yes projection_parity=yes\n";
        }
    }else{
        rt::Plan rejected;
        need(!rt::prepare(rejected,T,rows,cols,experts,rt::Route::q8_1_compat),"unqualified compat format");
        need(!rt::prepare(rejected,T,rows,cols,experts,rt::Route::q8_1_ordered),"unqualified ordered format");
    }
    if constexpr(T==12||T==13){
        rt::Plan ordered,shared,paired;
        need(rt::prepare(ordered,T,rows,cols,experts,rt::Route::q8_1_ordered),"ordered plan");
        need(rt::prepare(shared,T,rows,cols,experts,rt::Route::q8_1_shared),"shared plan");
        need(shared.workspace_bytes==std::size_t(cols)*3/2&&shared.workspace_bytes<=scratch.n,"shared geometry");
        need(rt::prepare(paired,T,rows,cols,experts,rt::Route::q8_1_paired),"paired plan");
        need(paired.workspace_bytes==shared.workspace_bytes,"paired workspace ABI");
        auto prepared=[&](unsigned expert,const rt::Plan& plan,std::size_t bytes){
            return rt::submit_prepared(plan,expert,weights.p,weights.n,input.p,input.n*4,
                       out.p,out.n*4,scratch.p,bytes,stream.s);
        };
        need(prepared(0,ordered,scratch.n)==cudaErrorInvalidValue,"nonshared reuse accepted");
        need(prepared(experts,shared,scratch.n)==cudaErrorInvalidValue,"shared expert range");
        need(prepared(0,shared,shared.workspace_bytes-1)==cudaErrorInvalidValue,"shared short workspace");
        need(rt::submit(paired,0,weights.p+1,weights.n,input.p,input.n*4,out.p,out.n*4,scratch.p,scratch.n,stream.s)==cudaErrorInvalidValue,"paired misaligned weights");
        for(unsigned trial=0;trial<3;++trial){
            for(auto& a:x)a=float(int(rng()%20001)-10000)/7191.0f;
            if(!trial)std::fill(x.begin(),x.begin()+32,0.0f);
            if(trial==1){for(unsigned j=0;j<32;++j)x[j]=(j%2)?-127.0f:127.0f;}
            if(trial==2){for(unsigned j=0;j<32;++j)x[j]=127.0f;}
            ck(cudaMemcpyAsync(input.p,x.data(),input.n*4,cudaMemcpyHostToDevice,stream.s));
            std::vector<std::vector<float>> refs;
            for(unsigned e=0;e<experts;++e){
                ck(call(ordered,e));ck(cudaStreamSynchronize(stream.s));refs.push_back(out.read());
            }
            ck(call(shared,0));ck(cudaStreamSynchronize(stream.s));
            auto same_bits=[](const std::vector<float>& a,const std::vector<float>& b){
                return a.size()==b.size()&&std::equal(a.begin(),a.end(),b.begin(),[](float x,float y){
                    return std::bit_cast<std::uint32_t>(x)==std::bit_cast<std::uint32_t>(y);
                });
            };
            need(same_bits(refs[0],out.read()),"shared fresh ordered bit parity");
            auto bytes=scratch.read();
            std::size_t sum_off=cols+std::size_t(cols/32)*8;
            for(unsigned g=0;g<cols/32;++g)for(unsigned j=0;j<4;++j){
                int expected=0;
                for(unsigned k=0;k<4;++k){
                    expected+=sbyte(bytes[g*32+4*j+k])+sbyte(bytes[g*32+4*j+k+16]);
                }
                unsigned raw=unsigned(get_le(bytes,sum_off+2*(4*g+j),2));
                int got=raw<32768?int(raw):int(raw)-65536;
                need(got==expected&&std::abs(got)<=1016,"shared partial sum exact");
            }
            for(unsigned e=0;e<experts;++e){
                ck(prepared(e,shared,scratch.n));ck(cudaStreamSynchronize(stream.s));
                need(same_bits(refs[e],out.read()),"shared reuse ordered bit parity");
                ck(prepared(e,paired,scratch.n));ck(cudaStreamSynchronize(stream.s));
                need(same_bits(refs[e],out.read()),"paired reuse ordered bit parity");
            }
            need(bytes==scratch.read(),"prepared workspace mutated");
            ck(call(paired,0));ck(cudaStreamSynchronize(stream.s));
            need(same_bits(refs[0],out.read()),"paired fresh ordered bit parity");
            need(bytes==scratch.read(),"paired preparation ABI parity");
        }
        std::cout<<"rax_paired_runtime type="<<T<<" aligned_loads=yes bitwise_ordered=yes prepared_abi_equal=yes expert_reuse=yes\n";
        std::cout<<"rax_shared_runtime type="<<T<<" partial_sums_exact=yes bitwise_ordered=yes changed_input=yes expert_reuse=yes workspace_bytes="<<shared.workspace_bytes<<'\n';
    }else{
        rt::Plan rejected;
        need(!rt::prepare(rejected,T,rows,cols,experts,rt::Route::q8_1_shared),"unsupported shared format");
        need(!rt::prepare(rejected,T,rows,cols,experts,rt::Route::q8_1_paired),"unsupported paired format");
    }
    if constexpr(T==12){
        if(!real){
            Graph graph;ck(cudaStreamBeginCapture(stream.s,cudaStreamCaptureModeThreadLocal));
            ck(call(plans[2],1));ck(cudaStreamEndCapture(stream.s,&graph.g));
            ck(cudaGraphInstantiate(&graph.exec,graph.g,0));
            for(unsigned t=0;t<2;++t){
                for(auto& v:x)v=float(int(rng()%2049)-1024)/511.0f;
                ck(cudaMemcpyAsync(input.p,x.data(),input.n*4,cudaMemcpyHostToDevice,stream.s));
                ck(cudaGraphLaunch(graph.exec,stream.s));ck(cudaStreamSynchronize(stream.s));
                auto captured=out.read();ck(call(plans[2],1));ck(cudaStreamSynchronize(stream.s));
                need(captured==out.read(),"graph replay reference parity");
            }
            std::cout<<"rax_runtime_graph_replay=yes expert_offset=yes changed_input=yes\n";
        }
    }
}
template<int T> void runtime_fixture(){
    using S=QSpec<T>;
    std::mt19937 rng(T+111);std::vector<std::uint8_t> raw(129*3*S::stride);
    for(auto& v:raw)v=std::uint8_t(rng());
    for(std::size_t i=0;i<raw.size();i+=S::stride){
        if constexpr(T==14){raw[i+208]=0;raw[i+209]=0x34;}
        else{raw[i]=0;raw[i+1]=0x34;if constexpr(T==3||T==7||T==12||T==13){raw[i+2]=0;raw[i+3]=0x30;}}
    }
    runtime_test<T>(raw,129,3,false);
}

template<int T> void routed_fixture(){
    using S=QSpec<T>;
    constexpr unsigned rows=129,blocks=3,cols=blocks*S::n,experts=5,slots=3;
    std::mt19937 rng(891+T);
    std::vector<std::uint8_t> raw(std::size_t(rows)*blocks*S::stride*experts);
    for(auto& v:raw)v=std::uint8_t(rng());
    for(std::size_t i=0;i<raw.size();i+=S::stride){
        if constexpr(T==14){raw[i+208]=0;raw[i+209]=0x34;}
        else{raw[i]=0;raw[i+1]=0x34;if constexpr(T==12||T==13){raw[i+2]=0;raw[i+3]=0x30;}}
    }
    Dev<std::uint8_t> weights(raw.size());weights.upload(raw);
    Dev<float> input(cols*slots),out(rows*slots),reference(rows);
    Dev<std::int32_t> ids(slots);
    Dev<std::uint32_t> status(slots);
    rt::Plan dense;
    constexpr bool shared=T==12||T==13;
    constexpr auto baseline=shared?rt::Route::q8_1_shared:rt::Route::q8_1_ordered;
    need(rt::prepare(dense,T,rows,cols,experts,baseline),"routed dense plan");
    Dev<std::uint8_t> scratch(dense.workspace_bytes*slots),ref_scratch(dense.workspace_bytes);
    std::vector<std::unique_ptr<Dev<std::uint8_t>>> independent;
    std::vector<rt::ExpertRegion> regions(experts);
    for(unsigned e=0;e<experts;++e){
        const auto off=std::size_t(e)*dense.expert_bytes;
        auto ptr=std::make_unique<Dev<std::uint8_t>>(dense.expert_bytes);
        ptr->upload(std::vector<std::uint8_t>(raw.begin()+off,raw.begin()+off+dense.expert_bytes));
        regions[e]={std::uint64_t(reinterpret_cast<std::uintptr_t>(ptr->p)),dense.expert_bytes};
        independent.push_back(std::move(ptr));
    }
    Dev<rt::ExpertRegion> table(experts);table.upload(regions);
    Stream stream;
    rt::RoutedPlan rejected;
    need(!rt::prepare_routed(rejected,T,rows,cols,experts,0,1,rt::Route::q8_1_shared),"zero routes");
    need(!rt::prepare_routed(rejected,T,rows,cols,experts,slots,2,rt::Route::q8_1_shared),"bad input vector count");
    need(!rt::prepare_routed(rejected,T,rows,cols,experts,experts+1,1,rt::Route::q8_1_shared),"too many routes");
    need(!rt::prepare_routed(rejected,8,rows,cols,experts,slots,1,rt::Route::q8_1_shared),"unsupported routed format");
    const std::vector<rt::Route> routes=shared?std::vector<rt::Route>{rt::Route::q8_1_shared,rt::Route::q8_1_paired}:
        std::vector<rt::Route>{rt::Route::q8_1_ordered};
    for(auto route:routes)for(unsigned vectors:{1u,slots}){
        rt::RoutedPlan p;
        need(rt::prepare_routed(p,T,rows,cols,experts,slots,vectors,route),"routed plan");
        need(p.workspace_bytes==dense.workspace_bytes*vectors&&p.input_bytes==std::size_t(cols)*vectors*4&&
             p.output_bytes==std::size_t(rows)*slots*4,"routed geometry");
        auto call=[&](const rt::RoutedPlan& plan,std::size_t scratch_size){
            return rt::submit_routed(plan,weights.p,weights.n,input.p,input.n*4,
                ids.p,ids.n*4,out.p,out.n*4,status.p,status.n*4,scratch.p,scratch_size,stream.s);
        };
        auto indirect=[&](const rt::RoutedPlan& plan,std::size_t table_size){
            return rt::submit_routed_indirect(plan,table.p,table_size,input.p,input.n*4,
                ids.p,ids.n*4,out.p,out.n*4,status.p,status.n*4,scratch.p,scratch.n,stream.s);
        };
        const auto table_bytes=table.n*sizeof(rt::ExpertRegion);
        auto bad=p;++bad.matrix.rows;
        need(call(bad,scratch.n)==cudaErrorInvalidValue,"tampered route");
        need(indirect(bad,table_bytes)==cudaErrorInvalidValue,"indirect tampered route");
        need(indirect(p,table_bytes-1)==cudaErrorInvalidValue,"indirect short table");
        need(rt::submit_routed_indirect(p,reinterpret_cast<const rt::ExpertRegion*>(scratch.p),table_bytes,
            input.p,input.n*4,ids.p,ids.n*4,out.p,out.n*4,status.p,status.n*4,
            scratch.p,scratch.n,stream.s)==cudaErrorInvalidValue,"indirect table/scratch overlap");
        need(call(p,p.workspace_bytes-1)==cudaErrorInvalidValue,"routed short scratch");
        need(rt::submit_routed(p,weights.p,weights.n,input.p,input.n*4,ids.p,ids.n*4,
            out.p,out.n*4,reinterpret_cast<std::uint32_t*>(out.p),status.n*4,
            scratch.p,scratch.n,stream.s)==cudaErrorInvalidValue,"routed output/status overlap");
        for(unsigned trial=0;trial<4;++trial){
            std::vector<float> x(cols*slots);
            for(auto& v:x)v=float(int(rng()%2049)-1024)/511.0f;
            if(!trial)std::fill(x.begin(),x.begin()+32,0.0f);
            std::vector<std::int32_t> selected=trial==0?std::vector<std::int32_t>{4,0,2}:
                trial==1?std::vector<std::int32_t>{1,1,3}:
                trial==2?std::vector<std::int32_t>{-1,2,5}:std::vector<std::int32_t>{0,4,1};
            ck(cudaMemcpyAsync(input.p,x.data(),input.n*4,cudaMemcpyHostToDevice,stream.s));
            ck(cudaMemcpyAsync(ids.p,selected.data(),ids.n*4,cudaMemcpyHostToDevice,stream.s));
            ck(call(p,scratch.n));ck(cudaStreamSynchronize(stream.s));
            auto got=out.read();auto flags=status.read();
            for(unsigned slot=0;slot<slots;++slot){
                int id=selected[slot];
                bool valid=id>=0&&unsigned(id)<experts;
                need(flags[slot]==(valid?0u:1u),"routed ID status");
                if(!valid){
                    for(unsigned r=0;r<rows;++r)need(std::isnan(got[slot*rows+r]),"invalid route not NaN");
                    continue;
                }
                auto* a=input.p+std::size_t(vectors==1?0:slot)*cols;
                ck(rt::submit(dense,unsigned(id),weights.p,weights.n,a,cols*4,
                    reference.p,reference.n*4,ref_scratch.p,ref_scratch.n,stream.s));
                ck(cudaStreamSynchronize(stream.s));
                auto ref=reference.read();
                for(unsigned r=0;r<rows;++r)
                    need(std::bit_cast<std::uint32_t>(got[slot*rows+r])==
                         std::bit_cast<std::uint32_t>(ref[r]),"routed bitwise dense parity");
            }
            ck(indirect(p,table_bytes));ck(cudaStreamSynchronize(stream.s));
            auto scattered=out.read();auto scatter_flags=status.read();
            need(scatter_flags==flags,"indirect routing status");
            for(std::size_t i=0;i<got.size();++i)
                need(std::bit_cast<std::uint32_t>(got[i])==std::bit_cast<std::uint32_t>(scattered[i]),"indirect bitwise contiguous parity");
        }
        // Only the deliberately selected malformed regions are tested;
        // the unselected entries need not be populated.
        auto broken=regions;broken[0]={};--broken[1].length;++broken[2].address;
        table.upload(broken);ids.upload({0,1,2});
        ck(indirect(p,table_bytes));ck(cudaStreamSynchronize(stream.s));
        auto verify_missing=[&]{
            auto flags=status.read();auto got=out.read();
            for(unsigned slot=0;slot<slots;++slot){
                need(flags[slot]==2,"missing/malformed region status");
                for(unsigned r=0;r<rows;++r)need(std::isnan(got[slot*rows+r]),"invalid region output");
            }
        };
        verify_missing();
        broken[0]={~std::uint64_t(3),dense.expert_bytes};
        table.upload(broken);ck(indirect(p,table_bytes));ck(cudaStreamSynchronize(stream.s));
        verify_missing();table.upload(regions);
        std::cout<<"rax_indirect type="<<T<<" route="<<(route==rt::Route::q8_1_shared?"shared":route==rt::Route::q8_1_paired?"paired":"ordered")
            <<" input_vectors="<<vectors<<" independent_allocations=yes bitwise_contiguous=yes missing_region_guard=yes"
            <<" table_extent_guard=yes projection_launches=1 preparation_launches=1\n";
        std::cout<<"rax_routed type="<<T<<" route="<<(route==rt::Route::q8_1_shared?"shared":route==rt::Route::q8_1_paired?"paired":"ordered")
            <<" resident_experts="<<experts<<" selected_slots="<<slots<<" input_vectors="<<vectors
            <<" projection_launches=1 preparation_launches=1 workspace_bytes="<<p.workspace_bytes
            <<" device_ids=yes duplicate_slots=yes invalid_id_guard=yes bitwise_dense=yes\n";
    }
}
static __global__ void test_glu_values(const float* a,const float* b,float* y,unsigned n,unsigned kind){
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n){const float x=a[i];y[i]=b[i]*(kind==1?x/(1.0f+expf(-x)):
        0.5f*x*(1.0f+tanhf(0.79788456080286535587989211986876f*x*(1.0f+0.044715f*x*x))));}
}
template<int T> void glu_fixture(){
    using S=QSpec<T>;
    constexpr unsigned rows=129,cols=256,blocks=cols/S::n;
    rt::Plan p{};
    need(rt::prepare(p,T,rows,cols,1,rt::Route::q8_1_ordered),"GLU plan");
    std::mt19937 rng(781+T);
    auto weight=[&]{
        std::vector<std::uint8_t> raw(p.weight_bytes);
        for(auto& v:raw)v=std::uint8_t(rng());
        for(std::size_t i=0;i<raw.size();i+=S::stride){
            if constexpr(T==14){raw[i+208]=0;raw[i+209]=0x24;}
            else{raw[i]=0;raw[i+1]=0x24;}
        }
        return raw;
    };
    Dev<std::uint8_t> gate(p.weight_bytes),up(p.weight_bytes),scratch(p.workspace_bytes);
    gate.upload(weight());up.upload(weight());
    Dev<float> x(cols),a(rows),b(rows),ref(rows),got(rows);
    Stream stream;
    for(bool stock_math:{false,true})for(unsigned kind:{1u,2u}){
        unsigned successful=0;
        for(unsigned k=0;k<6;++k){
            std::vector<float> input(cols);
            for(auto& v:input)v=float(int(rng()%101)-50)/100.0f;
            x.upload(input);
            ck(rt::submit(p,0,gate.p,gate.n,x.p,x.n*4,a.p,a.n*4,scratch.p,scratch.n,stream.s));
            ck(rt::submit(p,0,up.p,up.n,x.p,x.n*4,b.p,b.n*4,scratch.p,scratch.n,stream.s));
            test_glu_values<<<(rows+127)/128,128,0,stream.s>>>(a.p,b.p,ref.p,rows,kind);
            ck(cudaPeekAtLastError());
            const bool executed=rt::try_submit_glu_pair(p,gate.p,up.p,x.p,got.p,scratch.p,scratch.n,kind,stream.s,stock_math);
            ck(cudaStreamSynchronize(stream.s));
            if(executed){
                const auto expect=ref.read(),actual=got.read();
                for(unsigned i=0;i<rows;++i){
                    need(std::isfinite(actual[i]),"persisted GLU finite output");
                    if(!stock_math)need(std::bit_cast<std::uint32_t>(expect[i])==std::bit_cast<std::uint32_t>(actual[i]),"persisted GLU exact output");
                    else need(std::abs(double(expect[i])-actual[i])<=1e-4*std::max(1.0,std::abs(double(expect[i]))),"stock-math GLU bounded error versus precise");
                }
                ++successful;
            }
        }
        need(successful>=2,"GLU group executable never qualified and dispatched");
    }
}
void sample(const char* path,bool runtime_only){
    std::ifstream f(path,std::ios::binary|std::ios::ate);need(bool(f),"sample open");
    auto n=f.tellg();need(n>=16&&n<=64*1024*1024,"sample size");f.seekg(0);
    std::vector<std::uint8_t>b(static_cast<std::size_t>(n));f.read(reinterpret_cast<char*>(b.data()),std::streamsize(n));need(bool(f),"sample read");
    need(get_le(b,0,4)==0x31535152,"sample magic");
    unsigned typ=unsigned(get_le(b,4,4)),r=unsigned(get_le(b,8,4)),k=unsigned(get_le(b,12,4));
    std::vector<std::uint8_t> raw(b.begin()+16,b.end());
    switch(typ){
        case 2:if(runtime_only)runtime_test<2>(raw,r,k,true);else run_quant<2>(raw,r,k,true);break;
        case 3:if(runtime_only)runtime_test<3>(raw,r,k,true);else run_quant<3>(raw,r,k,true);break;
        case 6:if(runtime_only)runtime_test<6>(raw,r,k,true);else run_quant<6>(raw,r,k,true);break;
        case 7:if(runtime_only)runtime_test<7>(raw,r,k,true);else run_quant<7>(raw,r,k,true);break;
        case 8:if(runtime_only)runtime_test<8>(raw,r,k,true);else run_quant<8>(raw,r,k,true);break;
        case 12:if(runtime_only)runtime_test<12>(raw,r,k,true);else run_quant<12>(raw,r,k,true);break;
        case 13:if(runtime_only)runtime_test<13>(raw,r,k,true);else run_quant<13>(raw,r,k,true);break;
        case 14:if(runtime_only)runtime_test<14>(raw,r,k,true);else run_quant<14>(raw,r,k,true);break;
        default:throw std::runtime_error("unsupported GPU format");}
}
// Compile the same permutation matrix as model preparation without loading
// weights or running inference. The Python restart test isolates the cache.
void compute_compile_fixture(){
    int device=0;ck(cudaGetDevice(&device));
    cudaDeviceProp prop{};ck(cudaGetDeviceProperties(&prop,device));
    const unsigned sm=unsigned(prop.major*10+prop.minor);
    unsigned compiled=0,hits=0,failed=0,requests=0;
    auto compile=[&](unsigned type,unsigned rows,unsigned cols,unsigned experts,
        unsigned slots,unsigned vectors,rt::Route route,bool dense,bool indirect,bool glu){
        rt::RoutedPlan p{};
        need(rt::prepare_routed(p,type,rows,cols,experts,slots,vectors,route),"compute compile plan");
        ++requests;
        const auto r=rt::compile_compute_kernel(p,indirect,dense,glu,sm);
        compiled+=r==rt::ComputeCompileResult::compiled;
        hits+=r==rt::ComputeCompileResult::disk_hit;
        failed+=r!=rt::ComputeCompileResult::compiled&&r!=rt::ComputeCompileResult::disk_hit;
        if(r!=rt::ComputeCompileResult::compiled&&r!=rt::ComputeCompileResult::disk_hit)
            std::cerr<<"roots_compute_fixture_failed type="<<type<<" rows="<<rows<<" cols="<<cols
                <<" route="<<unsigned(route)<<" dense="<<dense<<" indirect="<<indirect<<" glu="<<glu<<"\n";
    };
    for(unsigned type:{6u,8u,12u,13u,14u}){
        for(auto route:{rt::Route::q8_1_ordered,rt::Route::q8_1_shared,rt::Route::q8_1_paired}){
            if(route!=rt::Route::q8_1_ordered&&type!=12&&type!=13)continue;
            compile(type,129,768,1,1,1,route,true,false,false);
            // Actual Laguna expert geometry; both direct and page-table ABI.
            compile(type,512,2048,256,8,1,route,false,false,false);
            compile(type,512,2048,256,8,1,route,false,true,false);
            compile(type,2048,512,256,8,8,route,false,true,false);
            if(type==8||type==14)compile(type,129,768,1,1,1,route,true,false,true);
        }
    }
    std::cout<<"roots_compute_fixture="<<(failed?"failed":"passed")<<" requests="<<requests
        <<" compiled="<<compiled<<" disk_hits="<<hits<<" failed="<<failed<<"\n";
    need(!failed,"model compute compiler permutation matrix");
}
int main(int argc,char**argv){
    try{
        int count=0;ck(cudaGetDeviceCount(&count));need(count>0,"CUDA device required");
        if(argc==3&&std::string(argv[1])=="--quant-sample"){sample(argv[2],false);return 0;}
        if(argc==3&&std::string(argv[1])=="--runtime-sample"){sample(argv[2],true);return 0;}
        if(argc==2&&std::string(argv[1])=="--compute-compile-self-test"){compute_compile_fixture();return 0;}
        if(argc==2&&std::string(argv[1])=="--routed-self-test"){
            routed_fixture<12>();routed_fixture<13>();routed_fixture<6>();routed_fixture<8>();routed_fixture<14>();
            std::cout<<"rax_routed_validated=yes indirect_validated=yes production_enabled=no\n";return 0;
        }
        if(argc==2&&std::string(argv[1])=="--glu-cache-self-test"){
            glu_fixture<8>();glu_fixture<14>();
            std::cout<<"rax_glu_cache_validated=yes\n";return 0;
        }
        if(argc==2&&std::string(argv[1])=="--dense-cache-self-test"){
            runtime_fixture<6>();runtime_fixture<8>();runtime_fixture<12>();runtime_fixture<13>();runtime_fixture<14>();
            std::cout<<"rax_dense_cache_validated=yes\n";return 0;
        }
        if(argc==2&&std::string(argv[1])=="--runtime-self-test"){
            runtime_fixture<2>();runtime_fixture<3>();runtime_fixture<6>();runtime_fixture<7>();
            runtime_fixture<8>();runtime_fixture<12>();runtime_fixture<13>();runtime_fixture<14>();
            std::cout<<"rax_runtime_validated=yes\n";return 0;
        }
        need(argc==1,"usage: rax-optimized-gpu [--quant-sample path | --runtime-sample path | --runtime-self-test | --routed-self-test]");
        reference_bench<std::uint32_t>(257,509,17,false);
        reference_bench<std::uint64_t>(257,509,17,false);
        reference_bench<std::uint32_t>(128,512,1,false);
        reference_bench<std::uint32_t>(4096,4096,32,true);
        reference_bench<std::uint64_t>(4096,4096,32,true);
        fixture<2>();fixture<3>();fixture<6>();fixture<7>();fixture<8>();fixture<12>();fixture<13>();fixture<14>();
        std::cout<<"rax_optimized_gpu_validated=yes\n";return 0;
    }catch(const std::exception&e){std::cerr<<"FAIL: "<<e.what()<<"\n";return 1;}
}
