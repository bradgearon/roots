#include "affine-program.h"
#include <fstream>
#include <iostream>
using namespace roots::memory::affine::program;
int main(int argc,char** argv)try{
    if(argc!=3)throw std::invalid_argument("usage: roots-rag-compile schedule.txt output.rag");
    std::ifstream in(argv[1]);if(!in)throw std::runtime_error("RAG1 input open");
    auto p=compile_text(in);auto data=serialize(p);in.close();
    std::ofstream out(argv[2],std::ios::binary|std::ios::trunc);
    if(!out.write(reinterpret_cast<const char*>(data.data()),std::streamsize(data.size())))
        throw std::runtime_error("RAG1 write");
    std::cout<<"rag_compiled_stages="<<p.stages().size()<<" bytes="<<data.size()
             <<" intermediate_packed_upper_bytes="<<p.intermediate_upper_bytes()<<"\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
