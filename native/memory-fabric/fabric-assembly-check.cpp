#include "fabric-assembly.h"
#include "memory-fabric.h"
#include <iostream>
#include <random>
using namespace roots::memory;
using namespace roots::memory::assembly;
void require(bool x){if(!x)throw std::runtime_error("assembly contract mismatch");}
template<class F> void rejects(F f){bool caught=false;try{f();}catch(const std::exception&){caught=true;}require(caught);}
int main(){
    std::mt19937 rng(42);
    for(size_t pass=0;pass<20;++pass){
        std::vector<instruction> program;
        for(size_t i=0;i<5000;++i)
            program.push_back({static_cast<opcode>(i%3+1),uint32_t(rng())|uint32_t(pass%2),uint32_t(rng())});
        const auto fused=compile(program);
        for(size_t i=0;i<100;++i){
            uint32_t v=rng(),expected=v;
            for(auto op:program){
                if(op.op==opcode::add)expected+=op.x;
                else if(op.op==opcode::mul)expected*=op.x;
                else expected=expected*op.x+op.y;
            }
            require(fused.apply(v)==expected);
        }
    }
    require(compile({parse("add:2"),parse("mul:3"),parse("mad:5:7")}).apply(1)==52);
    require(compile({parse("add:4294967295"),parse("add:1")}).apply(7)==7);
    rejects([]{compile({});});rejects([]{parse("mad:2:3:4");});
    rejects([]{parse("mul:4294967296");});rejects([]{parse("add:-1");});
    rejects([]{parse("jump:4");});rejects([]{compile({{static_cast<opcode>(0),0,0}});});
    rejects([]{compile(std::vector<instruction>(max_instructions+1,{opcode::add,1,0}));});
    const std::string session="0123456789abcdef0123456789abcdef";
    auto wire=encode(session,0x0123456789abcdefull,std::vector<instruction>(max_instructions,{opcode::mad,0xffffffffu,0xfedcba98u}));
    require(wire.size()==wire_header+max_instructions*wire_instruction);
    require(static_cast<unsigned char>(wire[36])==0xef&&static_cast<unsigned char>(wire[43])==1);
    auto decoded=decode(wire);
    require(decoded.session==session&&decoded.id==0x0123456789abcdefull&&decoded.code.size()==max_instructions);
    require(decoded.code.back().op==opcode::mad&&decoded.code.back().x==0xffffffffu&&decoded.code.back().y==0xfedcba98u);
    require(compile(decoded.code).apply(7)==compile(std::vector<instruction>(max_instructions,{opcode::mad,0xffffffffu,0xfedcba98u})).apply(7));
    rejects([&]{decode(std::string_view(wire).substr(0,wire.size()-1));});
    rejects([&]{decode(wire+"x");});
    auto invalid=wire;invalid[48]=0;rejects([&]{decode(invalid);});
    invalid=wire;invalid[4]='z';rejects([&]{decode(invalid);});
    invalid=wire;invalid[44]=0;invalid[45]=0;rejects([&]{decode(invalid);});
    rejects([&]{encode(session,0,decoded.code);});
    auto shape=matrix_shape{5008,32,64};shape.validate();
    require(shape.tensor_aligned());
    require(shape.macs()==uint64_t(5008)*32*64&&shape.c_bytes()==uint64_t(5008)*32*4);
    require(!matrix_shape{5000,32,64}.tensor_aligned());
    rejects([]{matrix_shape{0,16,16}.validate();});
    rejects([]{matrix_shape{16384,16384,16384}.validate();});
    fabric f;f.add_device("ram",std::make_shared<ram_provider>(),64);
    auto a=f.allocate("ram",16),b=f.allocate("ram",16),c=f.allocate("ram",16);
    bool visited=false;
    f.with_allocations({{a,16,false},{b,16,false},{c,16,true}},[&](const auto& spans){
        require(spans.size()==3&&spans[2].length==16);
        uint32_t x=42;spans[2].data->write(spans[2].offset,&x,sizeof(x));visited=true;
    });
    uint32_t x=0;f.download(c,&x,sizeof(x));require(visited&&x==42);
    visited=false;f.release(b);
    rejects([&]{f.with_allocations({{a,16,false},{b,16,false},{c,16,true}},[&](const auto&){visited=true;});});
    require(!visited);f.release(a);f.release(c);
    std::cout<<"5000-instruction equivalence, wraparound, validation, matrix geometry and multi-object locking passed\n";
}
