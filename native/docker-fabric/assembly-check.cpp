#include "aot-graph-fusion.h"
#include "aot-cpu-x64.h"
#include <iostream>
using namespace roots::memory::container_assembly;
void require(bool b){if(!b)throw std::runtime_error("contract check failed");}
template<class F>void rejects(F f){try{f();}catch(const std::exception&){return;}throw std::runtime_error("invalid plan accepted");}
int main(){
    const auto p=compile("alloc x 64\nfill x 0\nrepeat x 5000 mad:3:7\nsum x 69233527144579072\ncheck x 4126639792\nfree x\n",64*mib);
    require(p.peak_bytes==64*mib&&p.expanded==5000&&p.commands.size()==6);
    require(a::compile(p.commands[2].instructions).apply(0)==4126639792u);
    const auto matrix=compile("alloc a 1\nalloc b 1\nalloc c 1\nfill a 0x3c003c00\nfill b 0x40004000\nfill c 0\ngemm a b c 512 512 64 tensor\ncheck c 0x43000000\nfree a\nfree b\nfree c\n",3*mib);
    require(matrix.peak_bytes==3*mib&&matrix.commands[6].shape.c_bytes()==mib);
    rejects([]{compile("alloc x 1\nexec x add:1\nfree x",mib);});
    rejects([]{compile("alloc x 2\nfree x",mib);});
    rejects([]{compile("alloc x 1\nfill x 0\nrepeat x 8193 add:1\nfree x",mib);});
    rejects([]{compile("alloc x 1\nfree x\nfree x",mib);});
    rejects([]{compile("alloc x 1\nfill x 0\ngemm x x x 16 16 16 tensor\nfree x",mib);});
    rejects([]{compile("alloc x 1\nfill x 0",mib);});
    rejects([]{compile("alloc x 1\nfill x 4294967296\nfree x",mib);});
    rejects([]{compile("alloc x 1\nalloc x 1\nfree x",2*mib);});
    const auto sliced=compile("alloc x 1\nfill x 0\nexec.range x 4 8 add:1\nsum.range x 4 8 2\ncheck.range x 0 4 0\nfree x",mib);
    require(sliced.commands[2].offset==4&&sliced.commands[2].size==8&&sliced.commands[3].value==2);
    rejects([]{compile("alloc x 1\nfill x 0\nexec.range x 3 4 add:1\nfree x",mib);});
    rejects([]{compile("alloc x 1\nfill x 0\nsum.range x 1048576 4 0\nfree x",mib);});
    rejects([]{compile("alloc x 1\nfill x 0\ncheck.range x 0 0 0\nfree x",mib);});
    const auto parallel=compile("alloc x 1\nfill x 0\nexec.range x 0 4 add:1\nexec.range x 4 4 add:2\nsum.range x 0 8 3\nfree x\nalloc y 1\nfree y",mib);
    const auto g=graph(parallel);
    require(g.wave[2]==g.wave[3]&&g.wave[4]>g.wave[2]&&g.wave[5]>g.wave[4]&&g.wave[6]>g.wave[5]&&g.max_width>=2);
    require(!conflicts({"x",0,4,true},{"x",4,4,true}));
    require(conflicts({"x",0,8,true},{"x",4,4,false}));
    require(!conflicts({"x",0,8,false},{"x",4,4,false}));
    require(!conflicts({"x",0,8,true},{"y",0,8,true}));
    catalog empty;
    auto publish=compile("alloc x 1\nfill x 7\npublish x data",mib,&empty);
    require(publish.commands.back().code==op::publish&&publish.peak_bytes==mib);
    const std::string gen="0123456789abcdef0123456789abcdef";
    catalog shared{{"data",{mib,gen}}};
    auto borrow=compile("acquire r data\nsum.range r 0 8 14\nrelease r",mib,&shared);
    require(borrow.peak_bytes==0&&borrow.commands[0].size==mib);
    require(compile("destroy data",mib,&shared).commands.size()==1);
    rejects([&]{compile("alloc x 1\nfree x",mib,&shared);});
    rejects([&]{compile("alloc x 1\nfill x 7\npublish x data",2*mib,&shared);});
    rejects([&]{compile("acquire r data\nexec r add:1\nrelease r",mib,&shared);});
    rejects([&]{compile("acquire r data\nfree r",mib,&shared);});
    rejects([&]{compile("acquire r data\nfill r 0\nrelease r",mib,&shared);});
    rejects([&]{compile("acquire r data\nrelease r\ndestroy data",mib,&shared);});
    rejects([&]{compile("alloc x 1\nfill x 7\npublish x data\nalloc y 1\nfree y",mib,&empty);});
    rejects([&]{compile("alloc x 1\npublish x data",mib,&empty);});
    rejects([&]{compile("acquire r missing\nrelease r",mib,&shared);});
    auto write=compile("acquire.write x data "+gen+"\nexec x add:1\ncommit x",2*mib,&shared);
    require(write.peak_bytes==mib&&write.commands[0].generation==gen&&write.commands.back().code==op::commit);
    auto wg=graph(write);require(wg.wave.back()>wg.wave[1]);
    require(compile("acquire x data "+gen+"\nrelease x",mib,&shared).commands[0].generation==gen);
    rejects([&]{compile("acquire.write x data "+gen+"\ncommit x",mib,&shared);});
    rejects([&]{compile("acquire.write x data 00000000000000000000000000000000\ncommit x",2*mib,&shared);});
    rejects([&]{compile("acquire.write x data\ncommit x",2*mib,&shared);});
    rejects([&]{compile("acquire.write x data "+gen+"\npublish x other",2*mib,&shared);});
    rejects([&]{compile("acquire.write x data "+gen+"\ncommit x\nrelease x",2*mib,&shared);});
    rejects([&]{compile("acquire x data "+gen+"\ncommit x",2*mib,&shared);});
    rejects([&]{compile("destroy data 00000000000000000000000000000000",mib,&shared);});
    require(compile("acquire.write x data "+gen+"\nfree x",2*mib,&shared).commands.back().code==op::free);
    const auto segmented=compile("alloc.segmented x 64 256\nfill x 7\npublish x data",64*mib,&empty);
    require(segmented.commands[0].segment==256*1024&&segmented.commands.back().segment==256*1024);
    catalog chunks{{"data",{64*mib,gen,256*1024}}};
    auto small=compile("acquire.write.range x data "+gen+" 4 8\nexec.range x 4 8 add:5\nsum x 117440522\ncommit x",65*mib,&chunks);
    require(small.peak_bytes==256*1024&&small.commands[0].copy_bytes==256*1024&&small.commands.back().copy_bytes==256*1024);
    auto cross=compile("acquire.write.range x data "+gen+" 262140 8\nexec.range x 262140 8 add:5\nfree x",65*mib,&chunks);
    require(cross.peak_bytes==512*1024);
    rejects([&]{compile("acquire.write.range x data "+gen+" 4 8\nexec.range x 0 4 add:1\ncommit x",65*mib,&chunks);});
    rejects([&]{compile("acquire.write.range x data "+gen+" 4 8\nfill x 0\ncommit x",65*mib,&chunks);});
    rejects([&]{compile("acquire.write.range x data "+gen+" 4 8\ncommit x",64*mib,&chunks);});
    rejects([&]{compile("acquire.write.range x data "+gen+" 4 8\ncommit x",2*mib,&shared);});
    rejects([&]{compile("alloc.segmented x 128 64\nfree x",128*mib);});
    const auto mixed=compile("alloc x 1\nalloc y 1\nbatch.begin\nfill x 7\nfill y 8\nexec x add:5\nsum y 2097152\nsum x 3145728\ncheck x 12\nbatch.submit\nfree x\nfree y",2*mib);
    require(mixed.commands[2].batch&&mixed.commands[2].batch==mixed.commands[3].batch);
    require(mixed.commands[4].batch!=mixed.commands[3].batch&&mixed.commands[4].batch==mixed.commands[5].batch);
    require(mixed.commands[6].batch!=mixed.commands[5].batch&&mixed.commands[6].batch==mixed.commands[7].batch);
    const auto limit=compile("alloc.segmented x 64 64\nfill x 7\nbatch.begin\nsum x 117440512\ncheck x 7\nbatch.submit\nfree x",64*mib);
    require(limit.commands[2].batch!=limit.commands[3].batch);
    rejects([]{compile("alloc x 1\nbatch.begin\nfill x 1\nfree x\nbatch.submit",mib);});
    rejects([]{compile("batch.begin\nbatch.submit",mib);});
    rejects([]{compile("batch.submit",mib);});
    rejects([]{compile("alloc x 1\nbatch.begin\nfill x 1",mib);});
    rejects([]{compile("batch.begin\nbatch.begin",mib);});
    auto regs=compile("alloc x 1\nfill x 7\nreduce.range x 0 8 r0\nreg.add r1 r0 r0\nexec.reg.range x 4 8 add r1\nreduce x r2\nfree x\nreturn r2",2*mib);
    require(regs.peak_bytes==mib+register_bytes&&regs.commands[2].rd==0&&regs.commands[3].rd==1&&regs.commands[4].ra==1);
    auto rg=graph(regs);
    require(rg.wave[3]>rg.wave[2]&&rg.wave[4]>rg.wave[3]&&rg.wave[5]>rg.wave[4]&&rg.wave[7]>rg.wave[5]);
    rejects([]{compile("alloc x 1\nfill x 7\nreduce x r0\nfree x",mib);});
    rejects([]{compile("return r0",mib);});
    rejects([]{compile("reg.add r0 r1 r2",mib);});
    rejects([]{compile("alloc x 1\nfill x 7\nreduce x r0\nreduce x r0\nfree x",2*mib);});
    rejects([]{compile("alloc x 1\nreduce x r0\nfree x",2*mib);});
    rejects([]{compile("alloc x 1\nfill x 7\nbatch.begin\nreduce x r0\nbatch.submit\nfree x",2*mib);});
    rejects([&]{compile("acquire x data\nreduce x r0\nexec.reg x add r0\nrelease x",2*mib,&shared);});
    rejects([&]{compile("acquire.write.range x data "+gen+" 4 8\nreduce x r0\nexec.reg.range x 0 4 mul r0\ncommit x",65*mib,&chunks);});
    rejects([]{
        std::string s="alloc x 1\nfill x 1\nreduce x r0\n";
        for(size_t i=1;i<=register_count;++i)s+="reg.add r"+std::to_string(i)+" r0 r0\n";
        compile(s+"free x",2*mib);
    });
    const auto chain=compile("alloc.segmented x 1 64\nalloc y 1\nalloc z 1\ngraph.begin\nfill x 7\nfill y 3\nfill z 2\nreduce.range x 65532 8 r0\nreduce.range y 0 8 r1\nreg.add r2 r0 r1\nexec.reg z mul r2\nexec.reg.range z 4 4 add r0\nreduce z r3\ngraph.submit\nfree x\nfree y\nfree z\nreturn r3",4*mib);
    require(chain.commands[3].chain==1&&chain.commands[3].stage==1&&chain.commands[5].stage==1);
    require(chain.commands[6].stage==2&&chain.commands[7].stage==2);
    require(chain.commands[8].stage==3&&chain.commands[9].stage==4&&chain.commands[10].stage==5&&chain.commands[11].stage==6);
    require(chain.commands[12].chain==0&&chain.peak_bytes==3*mib+register_bytes);
    const auto independent=compile("alloc x 1\nfill x 7\ngraph.begin\nreduce.range x 0 4 r0\nreduce.range x 0 4 r1\nreg.add r2 r0 r1\ngraph.submit\ngraph.begin\nreg.add r3 r2 r1\ngraph.submit\nfree x\nreturn r3",2*mib);
    require(independent.commands[2].stage==1&&independent.commands[3].stage==1&&independent.commands[4].stage==2);
    require(independent.commands[5].chain==2&&independent.commands[5].stage==1);
    std::string many="alloc.segmented x 64 64\ngraph.begin\nfill x 1\n";
    for(size_t i=0;i<7;++i)many+="exec x add:1\n";
    auto full=compile(many+"graph.submit\nfree x",64*mib);
    require(full.commands[8].stage==8);
    rejects([&]{compile(many+"exec x add:1\ngraph.submit\nfree x",64*mib);});
    rejects([]{compile("graph.begin\ngraph.submit",mib);});
    rejects([]{compile("graph.submit",mib);});
    rejects([]{compile("graph.begin\ngraph.begin",mib);});
    rejects([]{compile("graph.begin\nbatch.begin",mib);});
    rejects([]{compile("batch.begin\ngraph.begin",mib);});
    rejects([]{compile("alloc x 1\ngraph.begin\nfill x 7\nfree x\ngraph.submit",mib);});
    rejects([]{compile("alloc x 1\ngraph.begin\nfill x 7\ncheck x 7\ngraph.submit\nfree x",mib);});
    rejects([]{compile("alloc x 1\ngraph.begin\nfill x 7",mib);});
    rejects([]{compile("alloc x 1\nfill x 7\ngraph.begin\nexec.reg x mul r0\ngraph.submit\nfree x",2*mib);});
    rejects([&]{compile("acquire.write.range x data "+gen+" 4 8\ngraph.begin\nreduce x r0\nexec.reg.range x 0 4 mul r0\ngraph.submit\ncommit x",65*mib,&chunks);});
    auto dead_plan=compile("alloc x 1\nfill x 3\nexec x add:0\nexec x add:4\nfill x 9\ncheck x 9\nexec x add:1\ncheck x 10\nfree x",mib);
    require(eliminate_dead(dead_plan).commands_removed==3&&dead_plan.commands.size()==6);
    require(dead_plan.commands[1].code==op::fill&&dead_plan.commands[1].value==9);
    require(dead_plan.commands[2].code==op::check&&dead_plan.commands[3].code==op::exec);
    for(bool win:{false,true}){
        auto code=x64_affine_bytes({565473185u,4126639792u},win);
        require(code.front()==0xf3&&code.back()==0xc3);
        require(code[6]==(win?0xd2:0xf6));
        require(size_t(9+code[8])==code.size()-1);
        require(static_cast<int>(code.size()-1)+static_cast<int8_t>(code[code.size()-2])==9);
    }
    // Regression: long AVX2 functions must not exceed MASM DB limits.
    // Reconstruct the byte stream to prove chunking adds no padding.
    for(bool win:{false,true}){
        const auto code=x64_avx2_bytes({565473185u,4126639792u},win,true,true);
        std::ostringstream encoded;write_x64_code(encoded,"test_avx2",code,win);
        std::istringstream lines(encoded.str());std::string line;
        std::vector<uint8_t> decoded;size_t directives=0;
        const std::string prefix=win?"DB ":".byte ";
        while(std::getline(lines,line)){
            if(!line.starts_with(prefix))continue;
            std::istringstream fields(line.substr(prefix.size()));std::string value;
            size_t n=0;
            while(std::getline(fields,value,',')){
                auto byte=number(value,255);decoded.push_back(static_cast<uint8_t>(byte));++n;
            }
            require(n>0&&n<=16&&line.size()<80);++directives;
        }
        require(directives>1&&decoded==code);
    }
    auto resident=compile("param x 1\ngraph.begin\nexec x add:3\nexec x mul:2\nexec x add:1\nreduce x total\ngraph.submit\nfree x\nreturn total",2*mib,nullptr,true);
    require(resident.peak_bytes==mib+register_bytes&&resident.expanded==3);
    const auto fused=fuse_graphs(resident);
    require(fused.commands_removed==2&&fused.stages_removed==2&&resident.commands.size()==5);
    require(affine_coefficients(resident.commands[1]).apply(5)==17);
    require(mark_affine_reductions(resident)==1&&resident.commands[1].aot_reduce_pair);
    auto different=compile("alloc x 1\nfill x 1\ngraph.begin\nexec.range x 0 16 add:1\nreduce.range x 0 8 r0\ngraph.submit\nfree x\nreturn r0",2*mib);
    require(mark_affine_reductions(different)==0);
    auto siblings=compile("alloc x 1\nalloc y 1\nfill x 1\nfill y 2\ngraph.begin\nexec y add:2\nexec x add:1\nreduce x r0\ngraph.submit\nfree x\nfree y\nreturn r0",4*mib);
    require(mark_affine_reductions(siblings)==0);
    auto observer=compile("alloc x 1\nfill x 1\ngraph.begin\nexec x add:1\nreduce x r0\nexec x mul:2\ngraph.submit\nfree x\nreturn r0",2*mib);
    require(fuse_graphs(observer).commands_removed==0);
    rejects([]{compile("param x 1\nfree x",mib);});
    rejects([]{compile("param x 1\nfree x\nalloc y 1\nfree y",mib,nullptr,true);});
    rejects([]{compile("param x 1\nfree x\nalloc x 1\nfree x",2*mib,nullptr,true);});
    rejects([]{compile("alloc x 1\nfree x\nparam y 1\nfree y",2*mib,nullptr,true);});
    std::cout<<"container assembly, graph, publication, version, segment, batch, register and stream graph contract passed\n";
}
