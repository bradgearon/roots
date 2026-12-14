#include "rax-reference.hpp"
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
__device__ __forceinline__ unsigned load4(const std::uint8_t* p){
    return unsigned(p[0])|(unsigned(p[1])<<8)|(unsigned(p[2])<<16)|(unsigned(p[3])<<24);
}
__device__ __forceinline__ float scale16(const std::uint8_t* p){
    return __half2float(__ushort_as_half(static_cast<unsigned short>(unsigned(p[0])|(unsigned(p[1])<<8))));
}
template<unsigned G> __global__ void activation_sum(const std::uint32_t* x,int* sum,unsigned groups){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=groups)return;
    int s=0;for(unsigned j=0;j<G/4;++j)s=__dp4a(int(x[i*(G/4)+j]),0x01010101,s);sum[i]=s;
}
// One descriptor for each supported exact GGML block layout.
template<int T> struct QSpec{
    static_assert(T==2||T==3||T==6||T==7||T==8||T==12||T==13||T==14);
    static constexpr unsigned stride=T==2?18:T==3?20:T==6?22:T==7?24:T==8?34:T==12?144:T==13?176:210;
    static constexpr unsigned groups=T==12||T==13?8:T==14?16:1;
    static constexpr unsigned gw=T==14?16:32;
    static constexpr unsigned n=groups*gw;
    static constexpr bool offset=T!=8;
};
__device__ __forceinline__ unsigned spread4(unsigned h){
    // Four adjacent bits -> bit 4 of each signed-byte DP4A lane.
    return ((h&1u)<<4)|((h&2u)<<11)|((h&4u)<<18)|((h&8u)<<25);
}
template<int T> __device__ __forceinline__ unsigned codes4(const std::uint8_t* p,unsigned g,unsigned j){
    if constexpr(T==8)return load4(p+2+4*j);
    else if constexpr(T==2||T==3||T==6||T==7){
        constexpr unsigned off=T==2?2:T==3?4:T==6?6:8;
        unsigned q=(load4(p+off+4*(j%4))>>(4*(j/4)))&0x0f0f0f0fu;
        if constexpr(T==6||T==7){
            constexpr unsigned hi=T==6?2:4;
            q|=spread4((load4(p+hi)>>(4*j))&15u);
        }
        return q;
    }else if constexpr(T==12||T==13){
        constexpr unsigned off=T==12?16:48;
        unsigned q=(load4(p+off+(g/2)*32+4*j)>>((g%2)*4))&0x0f0f0f0fu;
        if constexpr(T==13)q|=((load4(p+16+4*j)>>g)&0x01010101u)<<4;
        return q;
    }else{
        unsigned h=g/8,k=(g%8)/2,side=g%2;
        const auto* ql=p+h*64+(k%2)*32+side*16;
        const auto* qh=p+128+h*32+side*16;
        unsigned lo=(load4(ql+4*j)>>(k>=2?4:0))&0x0f0f0f0fu;
        unsigned hi=((load4(qh+4*j)>>(2*k))&0x03030303u)<<4;
        return lo|hi;
    }
}
template<int T> __device__ __forceinline__ float finish_group(const std::uint8_t* p,unsigned g,int dot,int sum){
    if constexpr(T==8)return scale16(p)*float(dot);
    else if constexpr(T==2||T==6)return scale16(p)*float(dot-(T==2?8:16)*sum);
    else if constexpr(T==3||T==7)return scale16(p)*float(dot)+scale16(p+2)*float(sum);
    else if constexpr(T==12||T==13){
        const auto* s=p+4;unsigned d,m;
        if(g<4){d=s[g]&63;m=s[g+4]&63;}
        else{d=(s[g+4]&15)|((s[g-4]>>6)<<4);m=(s[g+4]>>4)|((s[g]>>6)<<4);}
        return scale16(p)*float(int(d)*dot)-scale16(p+2)*float(int(m)*sum);
    }else{
        int sc=int(p[192+g]);if(sc>=128)sc-=256;
        return scale16(p+208)*float(sc*(dot-32*sum));
    }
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
QuantAudit scalar_quant(std::span<const std::uint8_t> raw,unsigned typ,unsigned rows,unsigned blocks,const std::vector<std::int8_t>& x){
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
void sample(const char* path){
    std::ifstream f(path,std::ios::binary|std::ios::ate);need(bool(f),"sample open");
    auto n=f.tellg();need(n>=16&&n<=64*1024*1024,"sample size");f.seekg(0);
    std::vector<std::uint8_t>b(static_cast<std::size_t>(n));f.read(reinterpret_cast<char*>(b.data()),std::streamsize(n));need(bool(f),"sample read");
    need(get_le(b,0,4)==0x31535152,"sample magic");
    unsigned typ=unsigned(get_le(b,4,4)),r=unsigned(get_le(b,8,4)),k=unsigned(get_le(b,12,4));
    std::vector<std::uint8_t> raw(b.begin()+16,b.end());
    switch(typ){case 2:run_quant<2>(raw,r,k,true);break;case 3:run_quant<3>(raw,r,k,true);break;
        case 6:run_quant<6>(raw,r,k,true);break;case 7:run_quant<7>(raw,r,k,true);break;
        case 8:run_quant<8>(raw,r,k,true);break;case 12:run_quant<12>(raw,r,k,true);break;
        case 13:run_quant<13>(raw,r,k,true);break;case 14:run_quant<14>(raw,r,k,true);break;
        default:throw std::runtime_error("unsupported GPU format");}
}
int main(int argc,char**argv){
    try{
        int count=0;ck(cudaGetDeviceCount(&count));need(count>0,"CUDA device required");
        if(argc==3&&std::string(argv[1])=="--quant-sample"){sample(argv[2]);return 0;}
        need(argc==1,"usage: rax-optimized-gpu [--quant-sample path]");
        reference_bench<std::uint32_t>(257,509,17,false);
        reference_bench<std::uint64_t>(257,509,17,false);
        reference_bench<std::uint32_t>(128,512,1,false);
        reference_bench<std::uint32_t>(4096,4096,32,true);
        reference_bench<std::uint64_t>(4096,4096,32,true);
        fixture<2>();fixture<3>();fixture<6>();fixture<7>();fixture<8>();fixture<12>();fixture<13>();fixture<14>();
        std::cout<<"rax_optimized_gpu_validated=yes\n";return 0;
    }catch(const std::exception&e){std::cerr<<"FAIL: "<<e.what()<<"\n";return 1;}
}
