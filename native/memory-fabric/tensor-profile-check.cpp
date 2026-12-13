#include "tensor-tuning-profile.h"
#include <iostream>
namespace t=roots::memory::compute::tensor;
int main(int argc,char** argv){
    try{
        if(argc!=2)throw std::invalid_argument("profile test directory");
        std::filesystem::path dir=std::filesystem::u8path(argv[1]);
        t::program p{{{{1,0,1024},t::dtype::f32,2,{1,256,0,0}},
            {{2,0,144},t::dtype::q4_k,2,{1,256,0,0}},{{3,0,4},t::dtype::f32,2,{1,1,0,0}}},
            {{t::op::matmul_quantized,2,0,1}}};
        auto key=t::tuning_key(p,"test-gpu-driver","test-kernel-revision");
        t::tuning_profiles profiles(dir);
        auto path=dir/(t::tensor_source_id(key)+".profile");
        std::filesystem::remove(path);
        if(profiles.load(key))return 1;
        t::profile_choice c{t::projection_policy::generic,t::graph_policy::fused,0.125};
        profiles.save(key,c);
        c.median_wall_ms=0.25;profiles.save(key,c);
        auto got=profiles.load(key);
        if(!got||got->projection!=c.projection||got->graph!=c.graph||got->median_wall_ms!=c.median_wall_ms)return 1;
        auto opts=t::profile_options(*got);
        if(!opts.graph||!opts.fuse_graph||opts.projection!=c.projection)return 1;
        if(profiles.load(t::tuning_key(p,"test-gpu-driver2","test-kernel-revision")))return 1;
        if(profiles.load(t::tuning_key(p,"test-gpu-driver","test-kernel-revision2")))return 1;
        p.work_budget=t::max_program_work;
        if(profiles.load(t::tuning_key(p,"test-gpu-driver","test-kernel-revision")))return 1;
        // Truncated, wrong-key and forbidden reduced-precision choices fail closed.
        for(auto bad:{std::string("RTP1\n"),std::string("RTP1\nwrong\n0 0 1\n"),
                      std::string("RTP1\n")+key+"\n3 0 1\n"}){
            {std::ofstream out(path,std::ios::binary|std::ios::trunc);out<<bad;}
            if(profiles.load(key))return 1;
        }
        std::filesystem::remove(path);
        std::cout<<"persistent tuning profile roundtrip and invalidation validated\n";return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}
