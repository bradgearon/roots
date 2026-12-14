#include "ffn-executable.h"
#include <iostream>
#include <iomanip>
#include <chrono>
#include <random>
namespace ra=roots::rct::assembly;
using ra::ffn_require;
static std::vector<std::vector<float>> input_rows(const ra::FfnProgram& p,const char* path){
    std::vector<std::vector<float>> inputs;
    if(path){
        std::ifstream f(path,std::ios::binary);std::uint32_t h[3]{};
        f.read(reinterpret_cast<char*>(h),sizeof(h));
        ffn_require(bool(f)&&h[0]==0x31484352&&h[1]>=3&&h[1]<=2048&&h[2]==p.hidden,"RFF1 activation fixture");
        std::vector<float> row(p.hidden);
        for(unsigned j=0;j<h[1];++j){
            f.read(reinterpret_cast<char*>(row.data()),row.size()*sizeof(float));ffn_require(bool(f),"RFF1 activation read");
            if(j==0||j==h[1]/2||j==h[1]-1)inputs.push_back(row);
        }
        ffn_require(f.peek()==std::char_traits<char>::eof(),"RFF1 activation trailing data");
    }else{
        std::mt19937 rng(5080);for(unsigned i=0;i<3;++i){
            std::vector<float> x(p.hidden);for(auto& v:x)v=float(int(rng()%257)-128)/128;inputs.push_back(std::move(x));
        }
    }
    return inputs;
}
int main(int argc,char** argv)try{
    ffn_require(argc==2||argc==3,"usage: rct-ffn-executable program.rff1 [RCH1 activations]");
    auto p=ra::load_ffn(argv[1]);auto inputs=input_rows(p,argc==3?argv[2]:nullptr);
    auto bytes=ra::validate_ffn(p,ra::ffn_wire::max_file);
    auto start=std::chrono::steady_clock::now();
    std::vector<std::vector<double>> refs;
    for(const auto& x:inputs)refs.push_back(ra::execute_ffn(p,x));
    double cpu=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()/inputs.size();
    // Corrupt one byte, verify the file cannot be published, then clean up.
    auto bad=std::filesystem::path(argv[1]);bad+=".reject";
    ffn_require(!std::filesystem::exists(bad),"RFF1 reject path exists");
    struct Cleanup{std::filesystem::path p;~Cleanup(){std::error_code e;std::filesystem::remove(p,e);}}cleanup{bad};
    std::filesystem::copy_file(argv[1],bad);
    {std::fstream f(bad,std::ios::binary|std::ios::in|std::ios::out);f.seekg(-1,std::ios::end);char c=0;f.read(&c,1);f.seekp(-1,std::ios::end);c=char(static_cast<unsigned char>(c)^1);f.write(&c,1);f.close();ffn_require(bool(f),"RFF1 reject fixture");}
    bool rejected=false;try{(void)ra::load_ffn(bad);}catch(const std::exception&){rejected=true;}
    ffn_require(rejected,"RFF1 corrupt archive accepted");
    std::cout<<std::setprecision(9)<<"rff1_cpu_validated=yes activation="<<ra::gate_name(p.activation)
        <<" hidden="<<p.hidden<<" inner="<<p.inner<<" tiles="<<p.tiles.size()<<" archive_bytes="<<std::filesystem::file_size(argv[1])
        <<" resident_weight_bytes="<<bytes<<" mean_cpu_ms="<<cpu<<" original_weights_required=no checksum_rejection=yes\n";
#ifdef RCT_BRIDGE_GPU
    ra::ResidentFfn g(p,256*1024*1024);
    auto before=g.metrics();double ordinary=0,replay=0,max_rel=0;
    for(unsigned i=0;i<inputs.size();++i){
        auto a=g.run(inputs[i],40,false),b=g.run(inputs[i],40,true);
        ffn_require(a.output==b.output,"RFF1 ordinary/replay parity");
        double err=0,norm=0;for(unsigned j=0;j<b.output.size();++j){
            double d=b.output[j]-refs[i][j];err+=d*d;norm+=refs[i][j]*refs[i][j];
        }
        double rel=std::sqrt(err/std::max(norm,1e-30));ffn_require(rel<2e-4,"RFF1 CPU/GPU parity");
        max_rel=std::max(max_rel,rel);ordinary+=a.mean_device_ms;replay+=b.mean_device_ms;
    }
    auto m=g.metrics();
    ffn_require(m.weight_upload_bytes==bytes&&before.weight_upload_bytes==bytes&&
        m.activation_upload_bytes==inputs.size()*2*p.hidden*sizeof(float)&&m.output_download_bytes==m.activation_upload_bytes&&
        m.graph_launches==inputs.size()*40&&m.ordinary_launches==m.graph_launches,"RFF1 GPU counters");
    std::cout<<"rff1_gpu_validated=yes graph_replays="<<m.graph_launches<<" ordinary_ms="<<ordinary/inputs.size()
        <<" replay_ms="<<replay/inputs.size()<<" max_relative_error="<<max_rel<<" bind_ms="<<m.bind_ms<<" capture_ms="<<m.capture_ms
        <<" weight_upload_bytes="<<m.weight_upload_bytes<<" repeat_weight_upload_bytes=0 scratch_bytes="<<m.scratch_bytes
        <<" input_bytes="<<m.activation_upload_bytes<<" output_bytes="<<m.output_download_bytes
        <<" intermediate_transfer_bytes=0 dense_weight_materializations=0\n";
#endif
    return 0;
}catch(const std::exception& e){std::cerr<<"rct-ffn-executable: "<<e.what()<<'\n';return 1;}
