#include "affine-cuda.cuh"
#include "affine-batch-check.h"
#include "affine-adaptive-fixture.h"
#include <chrono>
#include <iostream>
using namespace roots::memory::affine;
static void require(bool v,const char* msg){if(!v)throw std::runtime_error(msg);}
static std::vector<integer> download(const device_result& r,cudaStream_t stream){
    std::vector<integer> out(r.count);
    gpu::check(cudaMemcpyAsync(out.data(),r.grid.get(),out.size()*sizeof(integer),cudaMemcpyDeviceToHost,stream),"RAC1 test readback");
    gpu::check(cudaStreamSynchronize(stream),"RAC1 test readback retired");return out;
}
int main()try{
    int devices=0;auto status=cudaGetDeviceCount(&devices);
    if(status==cudaErrorNoDevice||status==cudaErrorInsufficientDriver||(!devices&&status==cudaSuccess))return 77;
    gpu::check(status,"device discovery");
    if(std::getenv("ROOTS_RCP_REQUIRE_5080")){
        int selected=-1;
        for(int i=0;i<devices;++i){cudaDeviceProp p{};gpu::check(cudaGetDeviceProperties(&p,i),"device properties");
            if(std::string(p.name).find("RTX 5080")!=std::string::npos&&p.major==12&&p.minor==0){selected=i;break;}}
        require(selected>=0,"RTX 5080 not found");gpu::check(cudaSetDevice(selected),"select RTX 5080");
    }
    cudaStream_t stream=nullptr;gpu::check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"stream");
    struct guard{cudaStream_t s;~guard(){(void)cudaStreamDestroy(s);}} lifetime{stream};
    {
        std::vector<float> values(259);
        for(word i=0;i<values.size();++i)values[i]=float(int(i%256)-120)*0.125f;
        auto a=image::exact_floats(values),b=a;
        device_tensor da(a,stream),db(b,stream);
        auto old=da.resident_bytes();
        a.mul_dyadic(-3,-1);a.add_float(0.25f);
        da.mul_dyadic(-3,-1);da.add_float(0.25f);
        auto r=da.dot(db,stream);const auto ref=dot(a,b);
        require(r.exponent==ref.exponent&&download(r,stream)[0]==ref.grid,"GPU exact floating tail dot");
        require(old==da.resident_bytes(),"metadata payload size unchanged");
        auto zero=image::pack({-5,-5,-5});device_tensor z(zero,stream);
        auto zr=z.dot(z,stream);require(download(zr,stream)[0]==75,"GPU constant dot");
        std::cout<<"rac_metadata_transform_payload_bytes=0 dense_materialization_bytes=0 exact_float_dot=yes\n";
    }
    constexpr word rows=1024,k=4096;
    std::vector<float> weights(size_t(rows)*k),activation(k);
    for(word i=0;i<weights.size();++i){
        const word b=i/block_words,j=i%block_words;
        const int base=(int(b%17)-8)*16;
        const int q=b%3==0?0:b%3==1?int(j%16):int(j);
        weights[i]=float(base+3*q)/256;
    }
    for(word i=0;i<k;++i)activation[i]=float(int(i%16)-8)/32;
    auto a=image::floats(weights,-8),x=image::floats(activation,-5);
    device_tensor da(a,stream),dx(x,stream);
    x.mul_dyadic(-3,-1);x.add_float(0.25f);
    dx.mul_dyadic(-3,-1);dx.add_float(0.25f);
    auto expected=matvec(a,rows,k,x);
    // Independently compare against uncompressed original FP32 inputs in
    // exact-enough binary64 for this deliberately bounded dyadic fixture.
    for(word row=0;row<rows;++row){
        double sum=0;
        for(word j=0;j<k;++j)sum+=double(weights[size_t(row)*k+j])*(-1.5*double(activation[j])+0.25);
        require(expected[row].real()==sum,"dense real oracle");
    }
    auto warm=da.matvec(rows,k,dx,stream);
    auto warm_host=download(warm,stream);
    for(word row=0;row<rows;++row)require(warm_host[row]==expected[row].grid,"GPU warm parity");
    std::vector<double> times;
    for(int i=0;i<9;++i){
        const auto start=std::chrono::steady_clock::now();
        auto out=da.matvec(rows,k,dx,stream);
        times.push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count());
        auto got=download(out,stream);
        require(out.exponent==expected[0].exponent,"GPU result exponent");
        for(word r=0;r<rows;++r)require(got[r]==expected[r].grid,"GPU packed matvec exact parity");
    }
    std::sort(times.begin(),times.end());
    std::cout<<"rac_rows="<<rows<<" rac_k="<<k<<" raw_weight_bytes="<<u64(rows)*k*4
             <<" packed_weight_bytes="<<da.resident_bytes()<<" packed_activation_bytes="<<dx.resident_bytes()
             <<" result_bytes="<<u64(rows)*8<<" median_matvec_ms="<<times[times.size()/2]
             <<" dense_materialization_bytes=0 packed_dp4a=yes validated=yes\n";
    {
        auto values=adaptive_fixture::values();
        auto a=pack_adaptive(values,adaptive_fixture::options);
        device_tensor d(a.tensor,stream);
        require(d.matches_encoding(a.tensor,stream),"adaptive GPU encoding parity");
        auto output=d.dot(d,stream);
        const auto got=download(output,stream);
        const auto expected=dot(a.tensor,a.tensor);
        require(got[0]==expected.grid&&output.exponent==expected.exponent,"adaptive GPU exact encoded dot");
        double dense=0;for(float v:values)dense+=double(v)*v;
        const double observed=std::fabs(result{got[0],output.exponent}.real()-dense);
        const double error=dot_error_bound(a.tensor,a.tensor);
        require(observed<=error&&!output.exact,"adaptive GPU numerical error/provenance");
        std::cout<<"rac_adaptive_gpu_dot_error="<<observed<<" certified_dot_error_bound="<<error
                 <<" dense_materialization_bytes=0 validated=yes\n";
    }
    {
        constexpr word nr=19,nk=512,nc=21;
        std::vector<std::int32_t> av(nr*nk),xv(nc*nk);
        auto fill=[](std::vector<std::int32_t>& v){
            for(word i=0;i<v.size();++i){
                const word b=i/256,j=i%256;
                const int base=int(b%11)-8;
                const int q=b%3==0?0:b%3==1?int(j%16):int(j);
                v[i]=base+3*q;
            }
        };
        fill(av);fill(xv);
        auto aa=image::pack(av,-8),xx=image::pack(xv,-7);
        device_tensor ga(aa,stream),gx(xx,stream);
        aa.mul_dyadic(-3,-1);aa.add_grid(5);ga.mul_dyadic(-3,-1);ga.add_grid(5);
        xx.add_grid(-7);gx.add_grid(-7);
        auto measurement=batch_check::compare(aa,ga,nr,nk,xx,gx,nc,stream);
        require(measurement.count==nr*nc,"RAC1 tensor core tile tail");
        auto ref=batch_check::oracle(aa,nr,nk,xx,nc);
        for(word r=0;r<nr;++r)for(word c=0;c<nc;++c){
            integer dense=0;
            for(word j=0;j<nk;++j)dense+=(-3*integer(av[r*nk+j])+5)*(integer(xv[c*nk+j])-7);
            require(ref[r*nc+c]==dense,"RAC1 batch independent dense integer oracle");
        }
        std::cout<<"rac_tensor_core_synthetic=yes rows="<<nr<<" k="<<nk<<" batch="<<nc
                 <<" dp4a_ms="<<measurement.dp4a_ms<<" wmma_u8_ms="<<measurement.tensor_ms
                 <<" dense_global_input_materialization_bytes=0 validated=yes\n";
    }
    {
        // Full width sweep, mixed block widths, and non-word-aligned
        // tails. Both GPU dot and matvec consume variable-width lanes.
        std::vector<std::int32_t> v(8*256+17),u(v.size());
        for(word i=0;i<v.size();++i){
            const word bits=i/256%8+1,other=8-i/256%8;
            v[i]=int((i%3==0?0:i%3==1?1:(1u<<bits)-1)*3)-7;
            u[i]=int((i%3==0?0:i%3==1?1:(1u<<other)-1)*2)-9;
        }
        auto a=image::pack(v,-8,0,true),b=image::pack(u,-7,0,true);
        device_tensor da(a,stream),db(b,stream);
        integer ref=0;
        for(word i=0;i<v.size();++i)ref+=integer(v[i])*u[i];
        auto d=da.dot(db,stream),m=da.matvec(1,word(v.size()),db,stream);
        require(download(d,stream)[0]==ref&&download(m,stream)[0]==ref&&d.exponent==-15&&m.exponent==-15,"GPU variable lanes/tail parity");
        for(word bits=1;bits<=8;++bits){
            for(word n:{3u,17u,33u,65u,255u,259u}){
                std::vector<std::int32_t> tail(n);
                for(word i=0;i<n;++i)tail[i]=int((i%3==0?0:i%3==1?1:(1u<<bits)-1)*3)-7;
                auto a=image::pack(tail,0,0,true);
                device_tensor da(a,stream);
                integer ref=0;for(auto x:tail)ref+=integer(x)*x;
                auto d=da.dot(da,stream);
                require(download(d,stream)[0]==ref,"GPU variable width tail");
            }
        }
        // Tensor-core and DP4A batches, every width, partial M/N tiles.
        constexpr word rows=19,k=512,batch=17;
        std::vector<std::int32_t> weights(rows*k),activations(batch*k);
        auto fill=[](std::vector<std::int32_t>& t){
            for(word i=0;i<t.size();++i){
                const word bits=i/256%8+1;
                t[i]=int((i%3==0?0:i%3==1?1:(1u<<bits)-1)*3)-7;
            }
        };
        fill(weights);fill(activations);
        auto wa=image::pack(weights,-8,0,true),xa=image::pack(activations,-7,0,true);
        device_tensor dw(wa,stream),dx(xa,stream);
        auto measured=batch_check::compare(wa,dw,rows,k,xa,dx,batch,stream);
        require(measured.count==rows*batch,"variable lane batched exact parity");
        std::cout<<"rac_variable_widths=1_to_8 gpu_dot_matvec_wmma=yes partial_tail=yes validated=yes\n";
    }
    std::cout<<"RAC1 CUDA floating affine execution passed\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
