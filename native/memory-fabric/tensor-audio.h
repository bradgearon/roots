#pragma once
// Audio macro-assembly: lower into existing resident tensor instructions.
// Caller owns all ranges, padding, constants and temporary storage.
#include "tensor-subgraph.h"
namespace roots::memory::compute::tensor::audio {
inline constexpr uint32_t whisper_rate=16000,whisper_fft=400,whisper_hop=160;
inline constexpr uint32_t qwen_codebooks=16,qwen_codebook_size=2048;
inline constexpr double pi=3.14159265358979323846;
inline void require(bool ok,const char* why){if(!ok)throw std::invalid_argument(why);}
inline uint64_t extent(const program& p,uint16_t r){
    const auto& v=reg(p,r);require(v.type==dtype::f32,"audio requires f32");return v.elements();
}
inline uint16_t slice(program& p,uint16_t r,uint64_t first,uint64_t count,uint64_t rows=0,uint64_t cols=0){
    const auto src=reg(p,r);auto n=extent(p,r);
    require(count&&first<=n&&count<=n-first,"audio slice extent");
    require(p.registers.size()<p.register_budget&&p.registers.size()<none,"audio register budget");
    view v{{src.address.object,src.address.offset+first*4,count*4},dtype::f32,1,{count,0,0,0}};
    if(rows||cols){require(rows&&cols&&count%rows==0&&count/rows==cols,"audio reshape");v.rank=2;v.shape={rows,cols,0,0};}
    auto id=static_cast<uint16_t>(p.registers.size());p.registers.push_back(v);return id;
}
inline void emit(program& p,op code,uint16_t d,uint16_t a=none,uint16_t b=none,float imm=0){
    require(p.code.size()<max_instructions,"audio instruction budget");p.code.push_back({code,d,a,b,imm});
}
template<class F>inline void append(program& p,F build){auto c=p;build(c);(void)validate(c);p=std::move(c);}
inline void frames(program& p,uint16_t pcm,uint16_t dst,uint64_t hop){
    auto n=extent(p,pcm);auto v=reg(p,dst);(void)extent(p,dst);
    require(v.rank==2&&hop&&v.shape[1]<=n&&(v.shape[0]-1)<=(n-v.shape[1])/hop,"audio framing");
    disjoint_scratch(p,{pcm},{dst});
    if(v.shape[0]>64&&hop<=16777216){append(p,[&](program& c){emit(c,op::window_pack,dst,pcm,none,float(hop));});return;}
    append(p,[&](program& c){for(uint64_t i=0;i<v.shape[0];++i){
        auto a=slice(c,pcm,i*hop,v.shape[1]),d=slice(c,dst,i*v.shape[1],v.shape[1]);emit(c,op::copy,d,a);
    }});
}
// Dense DFT correctness route. Generate immutable weights once at session setup.
struct dft_weights{std::vector<float> real,imag;};
inline dft_weights hann_dft(uint32_t n){
    require(n>1&&n<=4096,"audio DFT size");
    uint32_t bins=n/2+1;dft_weights w;w.real.resize(uint64_t(n)*bins);w.imag.resize(w.real.size());
    for(uint32_t i=0;i<n;++i)for(uint32_t k=0;k<bins;++k){
        double window=.5-.5*std::cos(2*pi*i/n),angle=2*pi*i*k/n;
        auto j=uint64_t(i)*bins+k;w.real[j]=float(window*std::cos(angle));w.imag[j]=float(-window*std::sin(angle));
    }return w;
}
struct spectrum_regs{uint16_t frames,real_weights,imag_weights,real,imag,power;};
inline void power_spectrum(program& p,spectrum_regs r){
    auto f=reg(p,r.frames),d=reg(p,r.power);
    require(f.rank==2&&d.rank==2&&d.shape[0]==f.shape[0]&&d.shape[1]==f.shape[1]/2+1,"audio spectrum geometry");
    disjoint_scratch(p,{r.frames,r.real_weights,r.imag_weights},{r.real,r.imag,r.power});
    append(p,[&](program& c){
        emit(c,op::matmul_f32,r.real,r.frames,r.real_weights);emit(c,op::matmul_f32,r.imag,r.frames,r.imag_weights);
        emit(c,op::mul,r.real,r.real,r.real);emit(c,op::mul,r.imag,r.imag,r.imag);emit(c,op::add,r.power,r.real,r.imag);
    });
}
// Mel filters [bins,mels]; output [frames,mels]. Global max is reduced over
// the entire supplied window. max_a/max_b >= ceil(N/2); ones has N literal 1s.
struct logmel_regs{uint16_t power,filters,output,temp,max_a,max_b,scalar,ones;};
inline void logmel(program& p,logmel_regs r){
    auto n=extent(p,r.output);
    require(reg(p,r.output).rank==2&&extent(p,r.max_a)>=(n+1)/2&&extent(p,r.max_b)>=(n+1)/2&&extent(p,r.scalar)==1&&extent(p,r.ones)==n,"audio logmel scratch");
    disjoint_scratch(p,{r.power,r.filters,r.ones},{r.output,r.temp,r.max_a,r.max_b,r.scalar});
    append(p,[&](program& c){
        emit(c,op::matmul_f32,r.output,r.power,r.filters);
        emit(c,op::fill,r.temp,none,none,1e-10f);
        emit(c,op::sub,r.output,r.output,r.temp);emit(c,op::relu,r.output,r.output);emit(c,op::add,r.output,r.output,r.temp);
        emit(c,op::log,r.output,r.output);emit(c,op::scale,r.output,r.output,none,.4342944819032518f);
        uint64_t len=n;uint16_t src=r.output;bool toggle=false;
        while(len>1){
            auto half=len/2;auto buf=toggle?r.max_b:r.max_a;toggle=!toggle;
            auto a=slice(c,src,0,half),b=slice(c,src,half,half),d=slice(c,buf,0,half);
            emit(c,op::sub,d,a,b);emit(c,op::relu,d,d);emit(c,op::add,d,d,b);
            if(len%2){auto tail=slice(c,buf,half,1),last=slice(c,src,len-1,1);emit(c,op::copy,tail,last);}
            src=buf;len=half+len%2;
        }
        auto mx=slice(c,src,0,1,1,1),floor=slice(c,r.scalar,0,1,1,1);
        emit(c,op::fill,floor,none,none,-8);emit(c,op::add,floor,floor,mx);
        auto full=slice(c,r.temp,0,n,1,n),ones=slice(c,r.ones,0,n,1,n);
        emit(c,op::matmul_f32,full,floor,ones);
        emit(c,op::sub,r.output,r.output,r.temp);emit(c,op::relu,r.output,r.output);emit(c,op::add,r.output,r.output,r.temp);
        emit(c,op::fill,r.temp,none,none,4);emit(c,op::add,r.output,r.output,r.temp);emit(c,op::scale,r.output,r.output,none,.25f);
    });
}
// Padded input [T,Cin], weights [K*Cin,Cout], output [O,Cout].
// Stride/dilation explicit; optional bias uses resident ones and scratch.
struct conv_regs{uint16_t input,weights,patches,output,bias=none,ones=none,bias_temp=none;};
inline void conv1d(program& p,conv_regs r,uint64_t kernel,uint64_t stride=1,uint64_t dilation=1){
    auto x=reg(p,r.input),w=reg(p,r.weights),y=reg(p,r.output),patch=reg(p,r.patches);
    (void)extent(p,r.input);(void)extent(p,r.output);
    require(x.rank==2&&w.rank==2&&y.rank==2&&patch.rank==2&&kernel&&stride&&dilation,"audio convolution geometry");
    auto time=x.shape[0],cin=x.shape[1],rows=y.shape[0],cout=y.shape[1];
    require(kernel<=max_work/cin&&kernel-1<=(time-1)/dilation,"audio convolution kernel");
    auto span=1+(kernel-1)*dilation;
    require(rows==1+(time-span)/stride&&w.shape[0]==kernel*cin&&w.shape[1]==cout&&patch.shape[0]==rows&&patch.shape[1]==kernel*cin,"audio convolution dimensions");
    std::vector<uint16_t> scratch{r.patches,r.output};
    if(r.bias!=none){require(r.ones!=none&&r.bias_temp!=none,"audio bias scratch");scratch.push_back(r.bias_temp);}
    else require(r.ones==none&&r.bias_temp==none,"unexpected audio bias scratch");
    disjoint_scratch(p,{r.input,r.weights,r.bias,r.ones},scratch);
    append(p,[&](program& c){
        if(dilation==1&&rows>64&&stride<=16777216/cin)emit(c,op::window_pack,r.patches,r.input,none,float(stride*cin));
        else for(uint64_t i=0;i<rows;++i){
            if(dilation==1){auto d=slice(c,r.patches,i*kernel*cin,kernel*cin),a=slice(c,r.input,i*stride*cin,kernel*cin);emit(c,op::copy,d,a);}
            else for(uint64_t k=0;k<kernel;++k){auto d=slice(c,r.patches,(i*kernel+k)*cin,cin),a=slice(c,r.input,(i*stride+k*dilation)*cin,cin);emit(c,op::copy,d,a);}
        }
        emit(c,op::matmul_f32,r.output,r.patches,r.weights);
        if(r.bias!=none){
            require(extent(c,r.bias)==cout&&extent(c,r.ones)==rows,"audio bias geometry");
            auto b=slice(c,r.bias,0,cout,1,cout),ones=slice(c,r.ones,0,rows,rows,1);
            emit(c,op::matmul_f32,r.bias_temp,ones,b);emit(c,op::add,r.output,r.output,r.bias_temp);
        }
    });
}
// Uncropped transposed convolution; caller owns streaming history/cropping.
struct transconv_regs{uint16_t input,weights,projected,output;};
inline void convtranspose1d(program& p,transconv_regs r,uint64_t kernel,uint64_t stride=1,uint64_t dilation=1){
    auto x=reg(p,r.input),w=reg(p,r.weights),y=reg(p,r.output),tmp=reg(p,r.projected);
    (void)extent(p,r.input);(void)extent(p,r.output);
    require(x.rank==2&&w.rank==2&&y.rank==2&&tmp.rank==2&&kernel&&stride&&dilation,"audio transposed convolution geometry");
    auto t=x.shape[0],cin=x.shape[1],o=y.shape[0],cout=y.shape[1];
    require(kernel<=max_work/cout&&kernel-1<=(o-1)/dilation&&t-1<=(o-1)/stride,"audio transposed convolution extent");
    require((t-1)*stride+(kernel-1)*dilation+1==o&&w.shape[0]==cin&&w.shape[1]==kernel*cout&&tmp.shape[0]==t&&tmp.shape[1]==kernel*cout,"audio transposed convolution dimensions");
    disjoint_scratch(p,{r.input,r.weights},{r.projected,r.output});
    append(p,[&](program& c){
        emit(c,op::matmul_f32,r.projected,r.input,r.weights);emit(c,op::fill,r.output);
        for(uint64_t i=0;i<t;++i)for(uint64_t k=0;k<kernel;++k){
            auto d=slice(c,r.output,(i*stride+k*dilation)*cout,cout),a=slice(c,r.projected,(i*kernel+k)*cout,cout);emit(c,op::add,d,d,a);
        }
    });
}
// Dense selector matrix correctness route, not sparse integer gather.
inline void codebook_project(program& p,uint16_t selectors,uint16_t table,uint16_t output){
    append(p,[&](program& c){emit(c,op::matmul_f32,output,selectors,table);});
}
inline void cross_attention(program& p,attention_registers r){append_attention(p,r);}

// Whisper affine layer norm over time-major rows. All ones tensors contain
// literal 1. Row scratch is [T,1], matrix scratch is [T,C].
struct layer_norm_regs{
    uint16_t input,output,squared,expanded,rows,row_temp,ones_channels,ones_time,gamma,beta;
};
inline void layer_norm(program& p,layer_norm_regs r,float epsilon=1e-5f){
    auto x=reg(p,r.input);(void)extent(p,r.input);
    require(x.rank==2&&std::isfinite(epsilon)&&epsilon>0,"audio layer norm geometry");
    auto time=x.shape[0],channels=x.shape[1];
    require(extent(p,r.ones_channels)==channels&&extent(p,r.ones_time)==time&&
        extent(p,r.gamma)==channels&&extent(p,r.beta)==channels,"audio layer norm weights");
    disjoint_scratch(p,{r.input,r.ones_channels,r.ones_time,r.gamma,r.beta},
        {r.output,r.squared,r.expanded,r.rows,r.row_temp});
    append(p,[&](program& c){
        auto col=slice(c,r.ones_channels,0,channels,channels,1);
        auto row=slice(c,r.ones_channels,0,channels,1,channels);
        auto time_col=slice(c,r.ones_time,0,time,time,1);
        auto gamma=slice(c,r.gamma,0,channels,1,channels);
        auto beta=slice(c,r.beta,0,channels,1,channels);
        emit(c,op::matmul_f32,r.rows,r.input,col);
        emit(c,op::scale,r.rows,r.rows,none,1.f/float(channels));
        emit(c,op::matmul_f32,r.expanded,r.rows,row);
        emit(c,op::sub,r.output,r.input,r.expanded);
        emit(c,op::mul,r.squared,r.output,r.output);
        emit(c,op::matmul_f32,r.rows,r.squared,col);
        emit(c,op::scale,r.rows,r.rows,none,1.f/float(channels));
        emit(c,op::fill,r.row_temp,none,none,epsilon);
        emit(c,op::add,r.rows,r.rows,r.row_temp);emit(c,op::rsqrt,r.rows,r.rows);
        emit(c,op::matmul_f32,r.expanded,r.rows,row);emit(c,op::mul,r.output,r.output,r.expanded);
        emit(c,op::matmul_f32,r.expanded,time_col,gamma);emit(c,op::mul,r.output,r.output,r.expanded);
        emit(c,op::matmul_f32,r.expanded,time_col,beta);emit(c,op::add,r.output,r.output,r.expanded);
    });
}
// Qwen3-TTS codec SnakeBeta: x + sin^2(x*exp(alpha))/(exp(beta)+eps).
// alpha and beta are learned log-domain channel parameters.
struct snake_regs{uint16_t input,output,alpha,beta,ones_time,alpha_temp,beta_temp;};
inline void snake_beta(program& p,snake_regs r,float epsilon=1e-9f){
    auto x=reg(p,r.input);(void)extent(p,r.input);
    require(x.rank==2&&std::isfinite(epsilon)&&epsilon>0,"audio snake geometry");
    auto time=x.shape[0],channels=x.shape[1];
    require(extent(p,r.alpha)==channels&&extent(p,r.beta)==channels&&extent(p,r.ones_time)==time,"audio snake weights");
    disjoint_scratch(p,{r.input,r.alpha,r.beta,r.ones_time},{r.output,r.alpha_temp,r.beta_temp});
    append(p,[&](program& c){
        auto one=slice(c,r.ones_time,0,time,time,1),a=slice(c,r.alpha,0,channels,1,channels),b=slice(c,r.beta,0,channels,1,channels);
        emit(c,op::matmul_f32,r.alpha_temp,one,a);emit(c,op::exp,r.alpha_temp,r.alpha_temp);
        emit(c,op::mul,r.output,r.input,r.alpha_temp);emit(c,op::sin,r.output,r.output);emit(c,op::mul,r.output,r.output,r.output);
        emit(c,op::matmul_f32,r.beta_temp,one,b);emit(c,op::exp,r.beta_temp,r.beta_temp);
        emit(c,op::fill,r.alpha_temp,none,none,epsilon);emit(c,op::add,r.beta_temp,r.beta_temp,r.alpha_temp);
        emit(c,op::div,r.output,r.output,r.beta_temp);emit(c,op::add,r.output,r.output,r.input);
    });
}
}
