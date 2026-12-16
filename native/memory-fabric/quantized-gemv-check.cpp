#include "quantized-cuda-gemv.h"
#include <iostream>
#include <iomanip>
using namespace roots::memory;
namespace q=quantized;
static void require(bool v){if(!v)throw std::runtime_error("quantized GEMV validation failed");}
template<class F> void rejects(F fn){bool rejected=false;try{fn();}catch(const std::exception&){rejected=true;}require(rejected);}
// Encode from independently generated logical codes and scale/min values.
// Compare each decoded element against its originating mathematical value
// before using the scalar reference to check the resident GPU output.
static std::vector<unsigned char> fixture(q::geometry g){
    const auto bs=q::block_bytes(g.type);
    std::vector<unsigned char> data(host_size(g.weights()));
    const auto blocks=bytes(g.rows)*(g.cols/256);
    for(bytes b=0;b<blocks;++b){
        auto* p=data.data()+b*bs;
        if(g.type==q::format::q4_k){
            p[0]=0;p[1]=0x20; // 1/128
            p[2]=0;p[3]=0x24; // 1/64
            unsigned sc[8],mn[8];
            for(unsigned j=0;j<8;++j){sc[j]=unsigned((b*3+j*11+19)%64);mn[j]=unsigned((b*7+j*9+5)%64);}
            for(unsigned j=0;j<4;++j){
                p[4+j]=static_cast<unsigned char>(sc[j]|((sc[j+4]>>4)<<6));
                p[8+j]=static_cast<unsigned char>(mn[j]|((mn[j+4]>>4)<<6));
                p[12+j]=static_cast<unsigned char>((sc[j+4]&15)|((mn[j+4]&15)<<4));
            }
            for(unsigned i=0;i<256;++i){
                const unsigned v=unsigned((b+i*7+i/32)%16),group=i/32;
                p[16+(group/2)*32+i%32]|=static_cast<unsigned char>(v<<((group%2)*4));
            }
            for(unsigned i=0;i<256;++i){
                const unsigned v=unsigned((b+i*7+i/32)%16);
                require(q::weight(g.type,p,i)==float(sc[i/32]*v)/128.0f-float(mn[i/32])/64.0f);
            }
        }else{
            p[208]=0;p[209]=0x20; // 1/128
            int sc[16];for(unsigned j=0;j<16;++j){sc[j]=int((b*13+j*17)%256)-128;p[192+j]=static_cast<unsigned char>(sc[j]);}
            for(unsigned i=0;i<256;++i){
                const unsigned v=unsigned((b*3+i*11+i/32)%64),h=i/128,j=(i%128)/32,l=i%32;
                p[h*64+(j%2)*32+l]|=static_cast<unsigned char>((v&15)<<((j/2)*4));
                p[128+h*32+l]|=static_cast<unsigned char>((v>>4)<<(j*2));
            }
            for(unsigned i=0;i<256;++i){
                const int v=int((b*3+i*11+i/32)%64)-32;
                require(q::weight(g.type,p,i)==float(sc[i/16]*v)/128.0f);
            }
        }
    }
    return data;
}
int main(int argc,char** argv){
    try{
        const bool cpu_only=argc==2&&std::string(argv[1])=="--cpu";
        auto number=[](const char* s){size_t n=0;auto v=std::stoull(s,&n);if(s[n]||!v||v>65536)throw std::invalid_argument("shape argument");return uint32_t(v);};
        if(!cpu_only&&argc!=1&&argc!=3)throw std::invalid_argument("usage: roots-quantized-gemv-check [rows cols | --cpu]");
        const uint32_t rows=argc==3?number(argv[1]):17,cols=argc==3?number(argv[2]):768;
        std::vector<float> input(cols);
        for(uint32_t i=0;i<cols;++i)input[i]=float(int((i*13)%37)-18)/32;
        rejects([&]{q::geometry{rows,257,q::format::q4_k}.validate();});
        int devices=0;
        if(!cpu_only&&(cuInit(0)!=CUDA_SUCCESS||cuDeviceGetCount(&devices)!=CUDA_SUCCESS||!devices))return 77;
        std::shared_ptr<native_cuda_context> ctx;
        if(!cpu_only)ctx=std::make_shared<native_cuda_context>();
        for(auto type:{q::format::q4_k,q::format::q6_k}){
            q::geometry g{rows,cols,type};
            auto data=fixture(g);auto expected=q::reference(g,data,input);
            if(cpu_only)continue;
            fabric f;f.add_device("gpu",std::make_shared<native_cuda_provider>(ctx,false),g.weights()+g.input()+g.output());
            auto w=f.allocate("gpu",g.weights()),x=f.allocate("gpu",g.input()),y=f.allocate("gpu",g.output());
            f.upload(w,data.data(),data.size());f.upload(x,input.data(),host_size(g.input()));
            q::cuda_gemv exec(ctx);
            rejects([&]{exec.execute(f,g,w,x,x);});
            rejects([&]{exec.execute(f,g,fabric::offset(w,2),x,y);});
            std::vector<float> actual(rows);
            for(int trial=0;trial<4;++trial){
                auto s=exec.execute(f,g,w,x,y);
                f.download(y,actual.data(),host_size(g.output()));
                double max_error=0;
                for(uint32_t r=0;r<rows;++r){
                    const double err=std::abs(double(actual[r])-expected[r]);
                    require(std::isfinite(actual[r])&&err<=2e-4*(1+std::abs(double(expected[r]))));
                    max_error=std::max(max_error,err);
                }
                std::cout<<std::fixed<<std::setprecision(5)<<"format="<<(type==q::format::q4_k?"Q4_K":"Q6_K")
                    <<" rows="<<rows<<" cols="<<cols<<" trial="<<trial<<" packed_bytes="<<s.packed_weight_bytes
                    <<" kernel_ms="<<s.kernel_ms<<" wall_ms="<<s.wall_ms
                    <<" packed_GBps="<<(s.kernel_ms?s.packed_weight_bytes/s.kernel_ms/1e6:0)
                    <<" max_abs_error="<<max_error<<" payload_h2d=0 payload_d2h=0 validated=yes\n";
            }
        }
        std::cout<<"quantized K-block reference and "<<(cpu_only?"CPU fixtures":"resident native GEMV")<<" validated=yes\n";
        return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}
