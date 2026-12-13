#include "tensor-program-aot.h"
#include <iostream>
namespace t=roots::memory::compute::tensor;
int main(int argc,char** argv){
    try{
        if(argc!=2)throw std::invalid_argument("inventory test directory");
        namespace fs=std::filesystem;
        auto dir=fs::u8path(argv[1]);fs::create_directories(dir);
        t::program p;
        p.registers={{{1,0,16},t::dtype::f32,2,{1,4,0,0}},{{2,0,16},t::dtype::f32,2,{1,4,0,0}}};
        p.code={{t::op::scale,1,0,t::none,.125f},{t::op::tanh,1,1},{t::op::scale,1,1,t::none,2.f}};
        t::emit_program_modules({p},dir);
        std::vector<t::cuda_detail::encoded> words;
        for(auto i:p.code)words.push_back(t::cuda_detail::encode(i));
        auto exact=t::cuda_detail::compiled_ptx(words,0,3);
        auto path=dir/(t::tensor_source_id(exact)+".ptx");
        std::ifstream in(path,std::ios::binary);std::string contents((std::istreambuf_iterator<char>(in)),{});
        if(contents!=exact)throw std::runtime_error("missing exact model specialization");
        t::emit_program_modules({p},dir);
        std::cout<<"model-specific AOT inventory validated"<<std::endl;return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
}
