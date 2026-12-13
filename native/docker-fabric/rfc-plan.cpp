// Compile bounded RFA source to a native C++ plan initializer. No GPU needed.
#include "execution-graph.h"
#include <fstream>
#include <iomanip>
#include <iostream>
namespace ca=roots::memory::container_assembly;
namespace a=roots::memory::assembly;
int main(int argc,char** argv){
    try{
        if(argc!=5)throw std::invalid_argument("usage: rfc-plan INPUT OUTPUT BUDGET_MIB cuda|ram");
        auto budget=ca::number(argv[3],4096)*ca::mib;
        const std::string_view backend=argv[4];
        if(backend!="cuda"&&backend!="ram")throw std::invalid_argument("backend must be cuda or ram");
        std::ifstream input(argv[1],std::ios::binary|std::ios::ate);
        const auto n=input.tellg();
        if(n<=0||n>static_cast<std::streamoff>(ca::max_source))throw std::runtime_error("source unavailable or too large");
        std::string s(static_cast<size_t>(n),'\0');input.seekg(0);
        if(!input.read(s.data(),static_cast<std::streamsize>(s.size())))throw std::runtime_error("source read failed");
        auto p=ca::compile(s,budget);
        auto g=ca::graph(p);
        if(backend=="ram")for(const auto& c:p.commands)if(c.code==ca::op::gemm)
            throw std::invalid_argument("RAM reference does not implement GEMM");
        std::ofstream out(argv[2],std::ios::binary|std::ios::trunc);
        if(!out)throw std::runtime_error("cannot create generated plan");
        out<<"// Generated RFA-AOT1; do not edit.\n#pragma once\n"
           <<"inline constexpr uint64_t roots_embedded_budget="<<budget<<"ULL;\n"
           <<"inline constexpr bool roots_embedded_ram="<<(backend=="ram"?"true":"false")<<";\n"
           <<"inline ca::plan roots_embedded_plan(){\nca::plan p;\n"
           <<"p.peak_bytes="<<p.peak_bytes<<"ULL; p.expanded="<<p.expanded<<"ULL;\n"
           <<"p.commands.reserve("<<p.commands.size()<<");\n";
        for(const auto& c:p.commands){
            // The parser bounds all names to ASCII identifiers or hex stamps.
            out<<"{\nca::command c{};\nc.code=static_cast<ca::op>("<<static_cast<unsigned>(c.code)<<");\n";
            out<<"c.x="<<std::quoted(c.x)<<"; c.y="<<std::quoted(c.y)<<"; c.z="<<std::quoted(c.z)
               <<"; c.generation="<<std::quoted(c.generation)<<";\n";
#define FIELD(name) out<<"c." #name "="<<c.name<<"ULL;\n"
            FIELD(value);FIELD(size);FIELD(offset);FIELD(segment);FIELD(copy_bytes);FIELD(write_length);
            FIELD(line);FIELD(batch);FIELD(chain);FIELD(stage);FIELD(rd);FIELD(ra);FIELD(rb);
#undef FIELD
            out<<"c.shape={"<<c.shape.m<<"u,"<<c.shape.n<<"u,"<<c.shape.k<<"u};\n"
               <<"c.route=static_cast<roots::memory::assembly::matrix_route>("<<static_cast<unsigned>(c.route)<<");\n";
            if(!c.instructions.empty()){
                out<<"c.instructions.reserve("<<c.instructions.size()<<");\n";
                for(size_t i=0;i<c.instructions.size();){
                    const auto& x=c.instructions[i];size_t j=i+1;
                    while(j<c.instructions.size()&&c.instructions[j].op==x.op&&c.instructions[j].x==x.x&&c.instructions[j].y==x.y)++j;
                    out<<"c.instructions.insert(c.instructions.end(),"<<j-i<<",roots::memory::assembly::instruction{static_cast<roots::memory::assembly::opcode>("
                       <<static_cast<unsigned>(x.op)<<"),"<<x.x<<"u,"<<x.y<<"u});\n";i=j;
                }
            }
            out<<"p.commands.push_back(std::move(c));\n}\n";
        }
        out<<"return p;\n}\n";out.close();
        if(!out)throw std::runtime_error("generated plan write failed");
        std::cout<<"compiled=yes format=RFA-AOT1 commands="<<p.commands.size()<<" expanded_instructions="<<p.expanded
                 <<" peak_bytes="<<p.peak_bytes<<" dependency_waves="<<g.waves<<" backend="<<backend<<'\n';
        return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
