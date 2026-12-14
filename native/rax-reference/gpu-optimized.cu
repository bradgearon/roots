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
template<int TYPE> __global__ void quant_matvec(const std::uint8_t* w,const std::uint32_t* x,const int* sums,float* y,unsigned rows,unsigned blocks){
    constexpr unsigned stride=TYPE==8?34:TYPE==12?144:210;
    constexpr unsigned groups=TYPE==8?1:TYPE==12?8:16;
    constexpr unsigned group_width=TYPE==14?16:32;
    unsigned r=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
    if(r>=rows)return;
    float v=0;
    for(unsigned gi=lane;gi<blocks*groups;gi+=32){
        unsigned k=gi/groups,g=gi%groups;const auto* p=w+(std::size_t(r)*blocks+k)*stride;
        const auto* a=x+std::size_t(gi)*(group_width/4);
        int dot=0;
        if constexpr(TYPE==8){
            for(unsigned j=0;j<8;++j)dot=__dp4a(int(load4(p+2+4*j)),int(a[j]),dot);
            v+=scale16(p)*float(dot);
        }else if constexpr(TYPE==12){
            const auto* s=p+4;unsigned d,m;
            if(g<4){d=s[g]&63;m=s[g+4]&63;}
            else{d=(s[g+4]&15)|((s[g-4]>>6)<<4);m=(s[g+4]>>4)|((s[g]>>6)<<4);}
            for(unsigned j=0;j<8;++j){
                unsigned q=(load4(p+16+(g/2)*32+4*j)>>((g%2)*4))&0x0f0f0f0fu;
                dot=__dp4a(int(q),int(a[j]),dot);
            }
            v+=scale16(p)*float(int(d)*dot)-scale16(p+2)*float(int(m)*sums[gi]);
        }else{
            unsigned h=g/8,j=(g%8)/2,side=g%2;
            const auto* ql=p+h*64+(j%2)*32+side*16;
            const auto* qh=p+128+h*32+side*16;
            for(unsigned t=0;t<4;++t){
                unsigned lo=(load4(ql+4*t)>>(j>=2?4:0))&0x0f0f0f0fu;
                unsigned hi=((load4(qh+4*t)>>(2*j))&0x03030303u)<<4;
                dot=__dp4a(int(lo|hi),int(a[t]),dot);
            }
            int sc=int(p[192+g]);if(sc>=128)sc-=256;
            v+=scale16(p+208)*float(sc*(dot-32*sums[gi]));
        }
    }
    v=warp_sum(v);if(!lane)y[r]=v;
}
// Scalar host audit by logical individual weight index, not the packed
// GPU dot grouping. Absolute sum bounds cancellation-sensitive error.
struct QuantAudit{std::vector<double> y,abs_sum;};
int sbyte(unsigned v){return v<128?int(v):int(v)-256;}
QuantAudit scalar_quant(std::span<const std::uint8_t> raw,unsigned typ,unsigned rows,unsigned blocks,const std::vector<std::int8_t>& x){
    unsigned n=typ==8?32:256,stride=typ==8?34:typ==12?144:210;
    need(x.size()==std::size_t(blocks)*n&&raw.size()==std::size_t(rows)*blocks*stride,"quant geometry");
    QuantAudit result{std::vector<double>(rows),std::vector<double>(rows)};
    for(unsigned r=0;r<rows;++r)for(unsigned k=0;k<blocks;++k){
        auto p=raw.subspan((std::size_t(r)*blocks+k)*stride,stride);
        for(unsigned i=0;i<n;++i){
            double weight=0;
            if(typ==8)weight=roots::rax2::half(std::uint16_t(get_le(p,0,2)))*sbyte(p[i+2]);
            else if(typ==12){unsigned s,m;q4_scale(p,i/32,s,m);
                weight=roots::rax2::half(std::uint16_t(get_le(p,0,2)))*s*q4_id(p,i/32,i%32)-roots::rax2::half(std::uint16_t(get_le(p,2,2)))*m;
            }else{
                unsigned h=i/128,j=(i%128)/32,l=i%32;
                unsigned lo=(p[h*64+(j%2)*32+l]>>(j>=2?4:0))&15;
                unsigned hi=(p[128+h*32+l]>>(2*j))&3;
                weight=roots::rax2::half(std::uint16_t(get_le(p,208,2)))*sbyte(p[192+i/16])*(int(lo|hi<<4)-32);
            }
            double v=weight*x[std::size_t(k)*n+i];result.y[r]+=v;result.abs_sum[r]+=std::abs(v);
            // Q4_K cancellation may occur within the weight expression too.
            if(typ==12){unsigned s,m;q4_scale(p,i/32,s,m);
                result.abs_sum[r]+=std::abs(double(x[std::size_t(k)*n+i]))*
                    (std::abs(roots::rax2::half(std::uint16_t(get_le(p,0,2)))*s*q4_id(p,i/32,i%32))+
                     std::abs(roots::rax2::half(std::uint16_t(get_le(p,2,2)))*m));}
        }
    }
    return result;
}
template<int TYPE> void run_quant(const std::vector<std::uint8_t>& raw,unsigned rows,unsigned blocks,bool real){
    constexpr unsigned n=TYPE==8?32:256,gw=TYPE==14?16:32,stride=TYPE==8?34:TYPE==12?144:210;
    need(rows&&rows<=512&&blocks&&blocks<=128&&std::size_t(rows)*blocks*stride==raw.size(),"quant sample extent");
    unsigned ng=blocks*n/gw;std::vector<std::int8_t>x(blocks*n);std::mt19937 rng(47);
    Dev<std::uint8_t> weights(raw.size());weights.upload(raw);
    Dev<std::uint32_t> activations(x.size()/4);
    Dev<int> sums(ng);Dev<float> out(rows);
    auto run=[&]{
        if constexpr(TYPE!=8){activation_sum<gw><<<(ng+127)/128,128>>>(activations.p,sums.p,ng);ck(cudaGetLastError());}
        quant_matvec<TYPE><<<(rows+3)/4,128>>>(weights.p,activations.p,sums.p,out.p,rows,blocks);ck(cudaGetLastError());
    };
    double maxerr=0,normalized=0;
    for(unsigned trial=0;trial<3;++trial){
        for(auto& v:x)v=std::int8_t(int(rng()%256)-128);
        activations.upload(pack_words<std::uint32_t>(x,1,unsigned(x.size())));
        auto expected=scalar_quant(raw,TYPE,rows,blocks,x);run();ck(cudaDeviceSynchronize());
        auto got=out.read();
        for(unsigned r=0;r<rows;++r){
            double err=std::abs(double(got[r])-expected.y[r]),den=std::max(1.0,expected.abs_sum[r]);
            need(std::isfinite(got[r])&&err<=2e-5*den,"quant packed GPU parity");
            maxerr=std::max(maxerr,err);normalized=std::max(normalized,err/den);
        }
    }
    std::cout<<"quant_gpu_type="<<TYPE<<" actual_model="<<(real?"yes":"no")<<" rows="<<rows<<" cols="<<blocks*n
      <<" source_bytes="<<raw.size()<<" max_abs_error="<<maxerr<<" normalized_error="<<normalized
      <<" execution_us="<<time_gpu(run)<<" parity=yes\n";
}
template<int TYPE> void fixture(){
    constexpr unsigned stride=TYPE==8?34:TYPE==12?144:210;
    std::mt19937 rng(TYPE);std::vector<std::uint8_t> raw(131*7*stride);
    for(auto& v:raw)v=std::uint8_t(rng());
    for(std::size_t i=0;i<raw.size();i+=stride){
        if constexpr(TYPE==14){raw[i+208]=0;raw[i+209]=0x34;}
        else{raw[i]=0;raw[i+1]=0x34;if constexpr(TYPE==12){raw[i+2]=0;raw[i+3]=0x30;}}
    }
    if constexpr(TYPE==14){
        std::vector<std::uint8_t>b(210);
        std::fill(b.begin(),b.begin()+128,std::uint8_t(0x31));
        std::fill(b.begin()+128,b.begin()+192,std::uint8_t(0xe4));
        for(unsigned g=0;g<16;++g)b[192+g]=std::uint8_t(g+1);
        b[209]=0x3c;
        std::vector<std::int8_t> ones(256,1);int q[]={-31,-15,3,19};double expected=0;
        for(unsigned g=0;g<16;++g)expected+=16.0*(g+1)*q[(g%8)/2];
        need(scalar_quant(b,14,1,1,ones).y[0]==expected,"Q6_K known layout");
    }
    run_quant<TYPE>(raw,131,7,false);
}
void sample(const char* path){
    std::ifstream f(path,std::ios::binary|std::ios::ate);need(bool(f),"sample open");
    auto n=f.tellg();need(n>=16&&n<=64*1024*1024,"sample size");f.seekg(0);
    std::vector<std::uint8_t>b(static_cast<std::size_t>(n));f.read(reinterpret_cast<char*>(b.data()),std::streamsize(n));need(bool(f),"sample read");
    need(get_le(b,0,4)==0x31535152,"sample magic");
    unsigned typ=unsigned(get_le(b,4,4)),r=unsigned(get_le(b,8,4)),k=unsigned(get_le(b,12,4));
    std::vector<std::uint8_t> raw(b.begin()+16,b.end());
    switch(typ){case 8:run_quant<8>(raw,r,k,true);break;case 12:run_quant<12>(raw,r,k,true);break;
        case 14:run_quant<14>(raw,r,k,true);break;default:throw std::runtime_error("unsupported GPU format");}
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
        fixture<8>();fixture<12>();fixture<14>();
        std::cout<<"rax_optimized_gpu_validated=yes\n";return 0;
    }catch(const std::exception&e){std::cerr<<"FAIL: "<<e.what()<<"\n";return 1;}
}
