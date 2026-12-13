// Compile bounded RFA source to a native C++ plan initializer. No GPU needed.
#include "aot-graph-fusion.h"
#include "aot-cpu-x64.h"
#include <fstream>
#include <iomanip>
#include <iostream>
namespace ca=roots::memory::container_assembly;
namespace a=roots::memory::assembly;
int main(int argc,char** argv){
    try{
        if(argc<5||argc>9)throw std::invalid_argument("usage: rfc-plan INPUT OUTPUT BUDGET_MIB cuda|ram [0..3] [SPECIALIZATION_MANIFEST] [library|executable] [CPU_ASM_OUTPUT]");
        const auto opt=argc>=6?ca::number(argv[5],3):3;
        auto budget=ca::number(argv[3],4096)*ca::mib;
        const std::string_view backend=argv[4];
        if(backend!="cuda"&&backend!="ram")throw std::invalid_argument("backend must be cuda or ram");
        std::ifstream input(argv[1],std::ios::binary|std::ios::ate);
        const auto n=input.tellg();
        if(n<=0||n>static_cast<std::streamoff>(ca::max_source))throw std::runtime_error("source unavailable or too large");
        std::string s(static_cast<size_t>(n),'\0');input.seekg(0);
        if(!input.read(s.data(),static_cast<std::streamsize>(s.size())))throw std::runtime_error("source read failed");
        const bool library=argc>=8&&std::string_view(argv[7])=="library";
        if(argc>=8&&!library&&std::string_view(argv[7])!="executable")throw std::invalid_argument("invalid output kind");
        auto p=ca::compile(s,budget,nullptr,library);
        const auto source_commands=p.commands.size();
        size_t parameter_count=0;
        for(const auto& c:p.commands)if(c.code==ca::op::alloc&&c.parameter)++parameter_count;
        ca::fusion_stats fusion{};ca::dead_stats dead{};
        if(opt==3){dead=ca::eliminate_dead(p);fusion=ca::fuse_graphs(p);dead.commands_removed+=ca::eliminate_dead(p).commands_removed;}
        const auto reduction_pairs=opt==3?ca::mark_affine_reductions(p):0;
        auto g=ca::graph(p);
        if(backend=="ram")for(const auto& c:p.commands)if(c.code==ca::op::gemm)
            throw std::invalid_argument("RAM reference does not implement GEMM");
        size_t fused_commands=0,stored_instructions=0;
        for(const auto& c:p.commands)if(ca::instruction_count(c)){
            if(opt)++fused_commands;else stored_instructions+=ca::instruction_count(c);
        }
        struct cpu_entry {size_t index;std::string name,field;bool returns_sum;};
        std::vector<cpu_entry> cpu_entries;
        if(argc==9){
            std::ofstream cpu(argv[8],std::ios::binary|std::ios::trunc);
            if(!cpu)throw std::runtime_error("cannot create CPU assembly");
#ifdef _WIN32
            constexpr bool windows=true;
            cpu<<".code\n";
#else
            constexpr bool windows=false;
            cpu<<".text\n";
#endif
            if(backend=="ram"&&opt>=2)for(size_t i=0;i<p.commands.size();++i){
                const auto& c=p.commands[i];
                const bool affine=c.code==ca::op::exec;
                const bool sum=c.code==ca::op::reduce_reg||c.code==ca::op::sum;
                if(!affine&&!sum)continue;
                const auto f=affine?ca::affine_coefficients(c):a::affine{1,0};
                const auto name="rfc_cpu_"+std::to_string(i);
                if(affine){
                    ca::write_x64_affine(cpu,name,f,windows);
                    cpu_entries.push_back({i,name,"cpu_affine",false});
                }
                ca::write_x64_code(cpu,name+"_avx2",ca::x64_avx2_bytes(f,windows,affine,sum),windows);
                cpu_entries.push_back({i,name+"_avx2","cpu_vector",true});
                if(c.aot_reduce_pair){
                    ca::write_x64_code(cpu,name+"_fused",ca::x64_avx2_bytes(f,windows,true,true),windows);
                    cpu_entries.push_back({i,name+"_fused","cpu_fused",true});
                }
            }
            if(windows)cpu<<"END\n";
            else cpu<<".section .note.GNU-stack,\"\",@progbits\n";
            cpu.close();if(!cpu)throw std::runtime_error("CPU assembly write failed");
        }
        std::ofstream out(argv[2],std::ios::binary|std::ios::trunc);
        if(!out)throw std::runtime_error("cannot create generated plan");
        out<<"// Generated RFA-AOT1; do not edit.\n#pragma once\n"
           <<"inline constexpr uint64_t roots_embedded_budget="<<budget<<"ULL;\n"
           <<"inline constexpr bool roots_embedded_ram="<<(backend=="ram"?"true":"false")<<";\n"
           <<"inline constexpr unsigned roots_embedded_opt="<<opt<<"u;\n"
           <<"inline constexpr size_t roots_embedded_fused="<<fused_commands<<"ULL;\n"
           <<"inline constexpr size_t roots_embedded_stored="<<stored_instructions<<"ULL;\n"
           <<"inline constexpr size_t roots_embedded_waves="<<g.waves<<"ULL;\n"
           <<"inline constexpr size_t roots_embedded_source_commands="<<source_commands<<"ULL;\n"
           <<"inline constexpr size_t roots_embedded_graph_removed="<<fusion.commands_removed<<"ULL;\n"
           <<"inline constexpr size_t roots_embedded_stages_removed="<<fusion.stages_removed<<"ULL;\n"
           <<"inline constexpr size_t roots_embedded_parameters="<<parameter_count<<"ULL;\n"
           <<"inline constexpr size_t roots_embedded_dead_removed="<<dead.commands_removed<<"ULL;\n"
           <<"inline constexpr size_t roots_embedded_cpu_kernels="<<cpu_entries.size()<<"ULL;\n"
           <<"inline constexpr size_t roots_embedded_reduce_pairs="<<reduction_pairs<<"ULL;\n";
        for(const auto& e:cpu_entries)out<<"extern \"C\" "<<(e.returns_sum?"uint64_t ":"void ")<<e.name<<"(uint32_t*,size_t);\n";
        out<<"inline ca::plan roots_embedded_plan(){\nca::plan p;\n"
           <<"p.peak_bytes="<<p.peak_bytes<<"ULL; p.expanded="<<p.expanded<<"ULL;\n"
           <<"p.commands.reserve("<<p.commands.size()<<");\n";
        size_t command_index=0;
        for(const auto& c:p.commands){
            // The parser bounds all names to ASCII identifiers or hex stamps.
            out<<"{\nca::command c{};\nc.code=static_cast<ca::op>("<<static_cast<unsigned>(c.code)<<");\n";
            out<<"c.x="<<std::quoted(c.x)<<"; c.y="<<std::quoted(c.y)<<"; c.z="<<std::quoted(c.z)
               <<"; c.generation="<<std::quoted(c.generation)<<";\n";
#define FIELD(name) out<<"c." #name "="<<c.name<<"ULL;\n"
            FIELD(value);FIELD(size);FIELD(offset);FIELD(segment);FIELD(copy_bytes);FIELD(write_length);
            FIELD(line);FIELD(batch);FIELD(chain);FIELD(stage);FIELD(rd);FIELD(ra);FIELD(rb);FIELD(descriptor_count);
            if(c.parameter)out<<"c.parameter=true;\n";
            if(c.aot_reduce_pair)out<<"c.aot_reduce_pair=true;\n";
            for(const auto& e:cpu_entries)if(e.index==command_index)out<<"c."<<e.field<<"=&"<<e.name<<";\n";
            ++command_index;
#undef FIELD
            out<<"c.shape={"<<c.shape.m<<"u,"<<c.shape.n<<"u,"<<c.shape.k<<"u};\n"
               <<"c.route=static_cast<roots::memory::assembly::matrix_route>("<<static_cast<unsigned>(c.route)<<");\n";
            if(opt>=2&&c.chain){
                uint32_t op=0,mul=0,add=0,slot=0;
                switch(c.code){
                case ca::op::exec:{auto f=ca::affine_coefficients(c);mul=f.mul;add=f.add;break;}
                case ca::op::fill:op=1;add=static_cast<uint32_t>(c.value);break;
                case ca::op::reduce_reg:op=2;slot=static_cast<uint32_t>(c.rd);break;
                case ca::op::exec_reg:op=c.value==1?4:5;slot=static_cast<uint32_t>(c.ra);break;
                case ca::op::reg_add:op=6;mul=static_cast<uint32_t>(c.ra);add=static_cast<uint32_t>(c.rb);slot=static_cast<uint32_t>(c.rd);break;
                default:throw std::logic_error("unsupported graph template");
                }
                out<<"c.aot_graph=true; c.graph_opcode="<<op<<"u; c.graph_mul="<<mul
                   <<"u; c.graph_add="<<add<<"u; c.graph_slot="<<slot<<"u;\n";
            }
            if(opt&&ca::instruction_count(c)){
                auto f=ca::affine_coefficients(c);
                out<<"c.aot_instruction_count="<<ca::instruction_count(c)<<"ULL; c.aot_affine={"<<f.mul<<"u,"<<f.add<<"u};\n";
            }else if(!c.instructions.empty()){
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
        if(argc>=7){
            std::ofstream manifest(argv[6],std::ios::trunc);
            if(!manifest)throw std::runtime_error("cannot create specialization manifest");
            std::vector<std::pair<uint32_t,uint32_t>> seen;
            if(opt==3)for(const auto& c:p.commands){
                if(c.code!=ca::op::exec||c.chain||c.batch||seen.size()>=8)continue;
                auto f=ca::affine_coefficients(c);
                auto pair=std::make_pair(f.mul,f.add);
                if(std::find(seen.begin(),seen.end(),pair)!=seen.end())continue;
                seen.push_back(pair);manifest<<f.mul<<' '<<f.add<<'\n';
            }
            manifest.close();if(!manifest)throw std::runtime_error("manifest write failed");
        }
        std::cout<<"compiled=yes format=RFA-AOT1 commands="<<p.commands.size()<<" expanded_instructions="<<p.expanded
                 <<" peak_bytes="<<p.peak_bytes<<" dependency_waves="<<g.waves<<" backend="<<backend
                 <<" optimization="<<opt<<" fused_commands="<<fused_commands<<" stored_instructions="<<stored_instructions<<" source_commands="<<source_commands
                 <<" graph_commands_removed="<<fusion.commands_removed<<" graph_stages_removed="<<fusion.stages_removed
                 <<" parameters="<<parameter_count<<" dead_commands_removed="<<dead.commands_removed
                 <<" cpu_native_kernels="<<cpu_entries.size()<<" affine_reduce_pairs="<<reduction_pairs<<'\n';
        return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
