#pragma once
// Host-side bounded assembly plan; no pointers, shell, arbitrary GPU code or jumps.
#include "../memory-fabric/fabric-assembly.h"
#include <sstream>
#include <unordered_map>
#include <utility>
#include <algorithm>
namespace roots::memory::container_assembly {
namespace a = assembly;
inline constexpr uint64_t mib=1024*1024;
inline constexpr size_t max_source=1024*1024, max_commands=4096, max_live=64, max_expanded=65536;
enum class op { alloc, fill, exec, gemm, check, sum, free, publish, acquire, release, destroy, acquire_write, commit, reduce_reg, reg_add, exec_reg, return_reg, check_reg };
inline constexpr size_t register_count=64,register_bytes=register_count*8;
inline constexpr size_t graph_descriptor_limit=8192;
struct publication_info {uint64_t length;std::string generation;uint64_t segment=0;};
inline constexpr uint64_t max_segments=1024;
inline uint64_t dirty_capacity(uint64_t length,uint64_t segment,uint64_t offset,uint64_t count){
    if(!segment||!count||offset>=length||count>length-offset)throw std::invalid_argument("segmented write geometry");
    const auto first=offset/segment*segment;
    const auto last=std::min(length,((offset+count-1)/segment+1)*segment);
    return last-first;
}
using catalog=std::unordered_map<std::string,publication_info>;
inline bool valid_generation(std::string_view s){return s.size()==32&&s.find_first_not_of("0123456789abcdef")==std::string_view::npos;}
struct command {
    op code;
    std::string x,y,z,generation;
    uint64_t value=0, size=0, offset=0, segment=0, copy_bytes=0, write_length=0;
    std::vector<a::instruction> instructions;
    // Only trusted AOT initializers populate this; source validation is unchanged.
    using cpu_affine_fn=void(*)(uint32_t*,size_t);
    cpu_affine_fn cpu_affine=nullptr;
    using cpu_vector_fn=uint64_t(*)(uint32_t*,size_t);
    cpu_vector_fn cpu_vector=nullptr,cpu_fused=nullptr;
    bool aot_reduce_pair=false; // validated adjacent exact-span affine + reduction
    size_t aot_instruction_count=0;
    a::affine aot_affine{};
    size_t descriptor_count=0;
    bool parameter=false; // library-owned persistent buffer; never a native pointer
    bool aot_graph=false;
    uint32_t graph_opcode=0,graph_mul=0,graph_add=0,graph_slot=0;
    a::matrix_shape shape{};
    a::matrix_route route=a::matrix_route::automatic;
    size_t line=0,batch=0,chain=0,stage=0;
    size_t rd=0,ra=0,rb=0;
};
inline a::affine affine_coefficients(const command& c){
    return c.aot_instruction_count?c.aot_affine:a::compile(c.instructions);
}
inline size_t instruction_count(const command& c){return c.aot_instruction_count?c.aot_instruction_count:c.instructions.size();}
struct plan {std::vector<command> commands;uint64_t peak_bytes=0;size_t expanded=0;};
inline uint64_t number(std::string_view s,uint64_t limit=UINT64_MAX) {
    uint64_t n=0;int base=10;
    if(s.starts_with("0x")){s.remove_prefix(2);base=16;}
    auto p=std::from_chars(s.data(),s.data()+s.size(),n,base);
    if(s.empty()||p.ec!=std::errc{}||p.ptr!=s.data()+s.size()||n>limit)
        throw std::invalid_argument("invalid or out-of-range integer");
    return n;
}
inline bool valid_name(std::string_view s) {
    if(s.empty()||s.size()>48)return false;
    auto alpha=[](char c){return (c>='a'&&c<='z')||(c>='A'&&c<='Z')||c=='_';};
    if(!alpha(s.front()))return false;
    for(char c:s)if(!alpha(c)&&!(c>='0'&&c<='9'))return false;
    return true;
}
inline plan compile(std::string_view source,uint64_t budget,const catalog* published=nullptr,bool allow_parameters=false) {
    if(source.size()>max_source||!budget||source.find('\0')!=std::string_view::npos)
        throw std::invalid_argument("invalid source or budget");
    struct object {uint64_t bytes;bool initialized=false,borrowed=false;std::string write_target;std::string generation;uint64_t segment=0,charge=0,write_offset=0,write_length=0;};
    uint64_t reserved=0;
    if(published){for(const auto& entry:*published){if(entry.second.length>budget-reserved)throw std::invalid_argument("retained budget");reserved+=entry.second.length;}}
    bool terminal=false,in_batch=false,in_graph=false;
    size_t chain_id=0,stage_id=0,stage_start=0,stage_descriptors=0,chain_descriptors=0,chain_start=0;
    size_t batch_id=0,batch_start=0,batch_descriptors=0,block_start=0;
    std::unordered_map<std::string,object> live;
    std::unordered_map<std::string,uint64_t> parameters;
    plan out;uint64_t used=0;size_t line_no=0;
    std::unordered_map<std::string,size_t> registers;
    auto reg_get=[&](const std::string& name){auto i=registers.find(name);if(i==registers.end())throw std::invalid_argument("undefined register");return i->second;};
    auto reg_new=[&](const std::string& name){
        if(!valid_name(name)||registers.contains(name)||registers.size()==register_count)throw std::invalid_argument("invalid, duplicate or excess register");
        if(registers.empty()){
            if(register_bytes>budget-reserved-used)throw std::length_error("register bank exceeds budget");
            used+=register_bytes;out.peak_bytes=std::max(out.peak_bytes,used);
        }
        auto slot=registers.size();registers.emplace(name,slot);return slot;
    };
    std::istringstream input{std::string(source)};
    for(std::string line;std::getline(input,line);){
        ++line_no;
        try{
            if(auto p=line.find('#');p!=std::string::npos)line.resize(p);
            std::istringstream tokens(line);std::vector<std::string> t;
            for(std::string s;tokens>>s;)t.push_back(std::move(s));
            if(t.empty())continue;
            if(terminal)throw std::invalid_argument("publish, commit or destroy must be final");
            if(t[0]=="graph.begin"||t[0]=="graph.submit"){
                if(t.size()!=1||in_batch)throw std::invalid_argument("graph marker or nested scope");
                if(t[0]=="graph.begin"){
                    if(in_graph)throw std::invalid_argument("nested graph");
                    in_graph=true;++chain_id;stage_id=1;chain_start=stage_start=out.commands.size();
                    stage_descriptors=chain_descriptors=0;
                }else{
                    if(!in_graph||chain_start==out.commands.size())throw std::invalid_argument("empty or unmatched graph");
                    in_graph=false;
                }
                continue;
            }
            if(in_graph&&t[0]!="fill"&&t[0]!="exec"&&t[0]!="repeat"&&t[0]!="exec.range"&&
               t[0]!="reduce"&&t[0]!="reduce.range"&&t[0]!="reg.add"&&t[0]!="exec.reg"&&t[0]!="exec.reg.range")
                throw std::invalid_argument("graph supports fill, affine and resident register instructions only");
            if(t[0]=="batch.begin"||t[0]=="batch.submit"){
                if(t.size()!=1)throw std::invalid_argument("batch marker operands");
                if(t[0]=="batch.begin"){
                    if(in_batch)throw std::invalid_argument("nested batch");
                    in_batch=true;block_start=batch_start=out.commands.size();batch_descriptors=0;++batch_id;
                }else{
                    if(!in_batch||block_start==out.commands.size())throw std::invalid_argument("empty or unmatched batch");
                    in_batch=false;
                }
                continue;
            }
            if(in_batch&&t[0]!="fill"&&t[0]!="exec"&&t[0]!="repeat"&&t[0]!="exec.range"&&t[0]!="sum"&&t[0]!="sum.range"&&t[0]!="check"&&t[0]!="check.range")
                throw std::invalid_argument("batch supports only fill, affine, sum and check");
            if(out.commands.size()==max_commands)throw std::length_error("command limit");
            if(t.size()<2||!valid_name(t[1]))throw std::invalid_argument("object name required");
            auto exact=[&](size_t n){if(t.size()!=n)throw std::invalid_argument("wrong operand count");};
            auto get=[&](const std::string& name)->object&{
                auto i=live.find(name);if(i==live.end())throw std::invalid_argument("unknown or freed object "+name);
                return i->second;
            };
            auto initialized=[&](const std::string& name)->object&{
                auto& o=get(name);if(!o.initialized)throw std::invalid_argument("fill object before reading: "+name);
                return o;
            };
            auto writable=[&](const std::string& name)->object&{auto& o=get(name);if(o.borrowed)throw std::invalid_argument("immutable borrowed object");return o;};
            command c{};c.x=t[1];c.line=line_no;
            auto range=[&](uint64_t total){
                c.offset=number(t[2],total);c.size=number(t[3],total-c.offset);
                if(!c.size||c.offset%4||c.size%4)throw std::invalid_argument("unaligned or empty u32 address range");
            };
            auto check_write=[&](const object& o,uint64_t offset,uint64_t n){
                if(o.write_length&&(offset<o.write_offset||offset-o.write_offset>o.write_length||n>o.write_length-(offset-o.write_offset)))
                    throw std::invalid_argument("outside declared writable range");
            };
            if(t[0]=="alloc"||t[0]=="alloc.segmented"||t[0]=="param"){
                c.parameter=t[0]=="param";
                if(c.parameter&&(!allow_parameters||published||out.commands.size()!=parameters.size()))
                    throw std::invalid_argument("param requires library compilation and a declaration prefix");
                if(parameters.contains(c.x))throw std::invalid_argument("parameter names cannot be reused");
                const bool segmented=t[0]=="alloc.segmented";
                exact(segmented?4:3);c.code=op::alloc;auto count=number(t[2],1024);c.size=count*mib;
                if(segmented){
                    const auto kib=number(t[3],2048);
                    if(kib<64||(kib&(kib-1)))throw std::invalid_argument("segment KiB must be power of two in 64..2048");
                    c.segment=kib*1024;
                    if(!c.size||1+(c.size-1)/c.segment>max_segments)throw std::length_error("segment count limit");
                }
                if(!count||c.size>budget-reserved-used||live.size()==max_live||live.contains(c.x))
                    throw std::invalid_argument("allocation size, budget, count or duplicate name");
                live.emplace(c.x,object{c.size,c.parameter,false,{},{},c.segment,c.parameter?0:c.size,0,0});
                if(c.parameter)parameters.emplace(c.x,c.size);
                used+=c.size;out.peak_bytes=std::max(out.peak_bytes,used);
            }else if(t[0]=="fill"){
                exact(3);c.code=op::fill;c.value=number(t[2],UINT32_MAX);c.size=writable(c.x).bytes;check_write(get(c.x),0,c.size);get(c.x).initialized=true;
            }else if(t[0]=="exec"||t[0]=="repeat"||t[0]=="exec.range"){
                c.code=op::exec;c.size=initialized(c.x).bytes;(void)writable(c.x);
                if(t[0]=="repeat"){
                    exact(4);auto n=number(t[2],a::max_instructions);
                    if(!n)throw std::invalid_argument("zero repeat");
                    c.instructions.assign(static_cast<size_t>(n),a::parse(t[3]));
                }else{
                    const size_t first=t[0]=="exec.range"?4:2;
                    if(t.size()<=first||t.size()-first>a::max_instructions)throw std::invalid_argument("instruction count");
                    if(first==4)range(c.size);
                    for(size_t i=first;i<t.size();++i)c.instructions.push_back(a::parse(t[i]));
                }
                check_write(get(c.x),c.offset,c.size);
                (void)a::compile(c.instructions);
                if(c.instructions.size()>max_expanded-out.expanded)throw std::length_error("expanded program limit");
                out.expanded+=c.instructions.size();
            }else if(t[0]=="reduce"||t[0]=="reduce.range"){
                const bool ranged=t[0]=="reduce.range";exact(ranged?5:3);
                c.code=op::reduce_reg;c.size=initialized(c.x).bytes;
                if(ranged)range(c.size);
                c.y=t[ranged?4:2];c.rd=reg_new(c.y);
            }else if(t[0]=="reg.add"){
                exact(4);c.code=op::reg_add;c.y=t[2];c.z=t[3];
                c.ra=reg_get(c.y);c.rb=reg_get(c.z);c.rd=reg_new(c.x);
            }else if(t[0]=="exec.reg"||t[0]=="exec.reg.range"){
                const bool ranged=t[0]=="exec.reg.range";exact(ranged?6:4);
                c.code=op::exec_reg;c.size=initialized(c.x).bytes;(void)writable(c.x);
                if(ranged)range(c.size);
                check_write(get(c.x),c.offset,c.size);
                const auto& kind=t[ranged?4:2];
                if(kind!="add"&&kind!="mul")throw std::invalid_argument("register affine operation");
                c.value=kind=="add"?1:2;c.y=t[ranged?5:3];c.ra=reg_get(c.y);
            }else if(t[0]=="return"||t[0]=="reg.check"){
                const bool check=t[0]=="reg.check";exact(check?3:2);
                c.code=check?op::check_reg:op::return_reg;c.ra=reg_get(c.x);
                if(check)c.value=number(t[2]);
            }else if(t[0]=="gemm"){
                exact(8);c.code=op::gemm;c.y=t[2];c.z=t[3];
                auto& x=initialized(c.x);auto& y=initialized(c.y);auto& z=initialized(c.z);(void)writable(c.z);
                c.shape={static_cast<uint32_t>(number(t[4],16384)),static_cast<uint32_t>(number(t[5],16384)),static_cast<uint32_t>(number(t[6],16384))};
                c.shape.validate();c.route=a::parse_route(t[7]);
                if(x.segment||y.segment||z.segment)throw std::invalid_argument("GEMM requires contiguous objects");
                check_write(z,0,c.shape.c_bytes());
                if(c.x==c.y||c.x==c.z||c.y==c.z||x.bytes<c.shape.a_bytes()||y.bytes<c.shape.b_bytes()||z.bytes<c.shape.c_bytes())
                    throw std::invalid_argument("aliased or undersized matrix objects");
                if(c.route==a::matrix_route::tensor&&!c.shape.tensor_aligned())throw std::invalid_argument("tensor tile geometry");
            }else if(t[0]=="check"||t[0]=="sum"||t[0]=="check.range"||t[0]=="sum.range"){
                const bool ranged=t[0]=="check.range"||t[0]=="sum.range";
                exact(ranged?5:3);c.code=(t[0]=="check"||t[0]=="check.range")?op::check:op::sum;c.size=initialized(c.x).bytes;
                if(ranged)range(c.size);
                c.value=number(t[ranged?4:2],c.code==op::check?UINT32_MAX:UINT64_MAX);
            }else if(t[0]=="free"){
                exact(2);c.code=op::free;c.parameter=parameters.contains(c.x);used-=writable(c.x).charge;live.erase(c.x);
            }else if(t[0]=="publish"){
                exact(3);c.code=op::publish;c.y=t[2];
                if(!published||!valid_name(c.y)||published->contains(c.y)||published->size()>=max_live||live.size()!=1)
                    throw std::invalid_argument("publication requires owner, unused name and final owned object");
                c.size=initialized(c.x).bytes;c.segment=get(c.x).segment;if(!writable(c.x).write_target.empty())throw std::invalid_argument("write lease requires commit or free");live.erase(c.x);terminal=true;
            }else if(t[0]=="acquire"||t[0]=="acquire.write"||t[0]=="acquire.write.range"){
                const bool ranged=t[0]=="acquire.write.range",write=t[0]!="acquire";
                if((ranged&&t.size()!=6)||(write&&!ranged&&t.size()!=4)||(!write&&t.size()!=3&&t.size()!=4))throw std::invalid_argument("acquire operand count");
                c.code=write?op::acquire_write:op::acquire;c.y=t[2];
                if(!published||!published->contains(c.y)||live.contains(c.x)||live.size()==max_live)
                    throw std::invalid_argument("unknown publication or duplicate local name");
                const auto& item=published->at(c.y);c.size=item.length;c.generation=item.generation;c.segment=item.segment;
                if(t.size()>=4&&(!valid_generation(t[3])||t[3]!=item.generation))throw std::invalid_argument("stale publication generation");
                if(write){
                    if(ranged){
                        c.offset=number(t[4],c.size);c.write_length=number(t[5],c.size-c.offset);
                        if(c.offset%4||!c.write_length||c.write_length%4)throw std::invalid_argument("unaligned or empty writable range");
                        c.copy_bytes=dirty_capacity(c.size,c.segment,c.offset,c.write_length);
                    }else c.copy_bytes=c.size;
                    if(c.copy_bytes>budget-reserved-used)throw std::length_error("working copy exceeds budget");
                    used+=c.copy_bytes;out.peak_bytes=std::max(out.peak_bytes,used);
                    live.emplace(c.x,object{c.size,true,false,c.y,c.generation,c.segment,c.copy_bytes,c.offset,c.write_length});
                }else live.emplace(c.x,object{c.size,true,true,{},{},c.segment,0,0,0});
            }else if(t[0]=="commit"){
                exact(2);c.code=op::commit;auto& o=writable(c.x);
                if(o.write_target.empty()||live.size()!=1)throw std::invalid_argument("commit requires final write lease");
                c.y=o.write_target;c.generation=o.generation;c.size=o.bytes;c.segment=o.segment;c.copy_bytes=o.charge;live.erase(c.x);terminal=true;
            }else if(t[0]=="release"){
                exact(2);c.code=op::release;
                if(!get(c.x).borrowed)throw std::invalid_argument("release requires borrowed object");
                live.erase(c.x);
            }else if(t[0]=="destroy"){
                if(t.size()!=2&&t.size()!=3)throw std::invalid_argument("destroy operand count");
                c.code=op::destroy;
                if(!published||!published->contains(c.x)||!out.commands.empty())
                    throw std::invalid_argument("destroy requires a standalone owner job and existing name");
                const auto& item=published->at(c.x);c.size=item.length;c.generation=item.generation;c.segment=item.segment;
                if(t.size()==3&&(!valid_generation(t[2])||t[2]!=c.generation))throw std::invalid_argument("stale publication generation");
                terminal=true;
            }else throw std::invalid_argument("unknown command "+t[0]);
            if(in_batch){
                const auto segment=get(c.x).segment;
                const size_t descriptors=segment?1+(c.offset+c.size-1)/segment-c.offset/segment:1;
                const auto writes=[](op code){return code==op::fill||code==op::exec;};
                bool hazard=false;
                for(size_t i=batch_start;i<out.commands.size();++i){
                    const auto& prev=out.commands[i];
                    if(prev.x==c.x&&(writes(prev.code)||writes(c.code))&&
                       c.offset<prev.offset+prev.size&&prev.offset<c.offset+c.size)hazard=true;
                }
                if(hazard||descriptors>max_segments-batch_descriptors){
                    ++batch_id;batch_start=out.commands.size();batch_descriptors=0;
                }
                c.batch=batch_id;c.descriptor_count=descriptors;batch_descriptors+=descriptors;
            }
            if(in_graph){
                const auto seg=c.code==op::reg_add?0:get(c.x).segment;
                const size_t descriptors=seg?1+(c.offset+c.size-1)/seg-c.offset/seg:1;
                if(descriptors>graph_descriptor_limit-chain_descriptors)throw std::length_error("graph descriptor limit");
                const auto writes=[](op code){return code==op::fill||code==op::exec||code==op::exec_reg;};
                const auto defines=[](op code){return code==op::reduce_reg||code==op::reg_add;};
                const auto uses=[](const command& q,size_t r){return
                    (q.code==op::exec_reg&&q.ra==r)||(q.code==op::reg_add&&(q.ra==r||q.rb==r));};
                bool hazard=false;
                for(size_t i=stage_start;i<out.commands.size();++i){
                    const auto& prev=out.commands[i];
                    if(prev.code!=op::reg_add&&c.code!=op::reg_add&&prev.x==c.x&&
                       (writes(prev.code)||writes(c.code))&&c.offset<prev.offset+prev.size&&prev.offset<c.offset+c.size)
                        hazard=true;
                    if(defines(prev.code)&&uses(c,prev.rd))hazard=true;
                }
                if(hazard||descriptors>max_segments-stage_descriptors){
                    ++stage_id;stage_start=out.commands.size();stage_descriptors=0;
                }
                c.chain=chain_id;c.stage=stage_id;c.descriptor_count=descriptors;stage_descriptors+=descriptors;chain_descriptors+=descriptors;
            }
            out.commands.push_back(std::move(c));
        }catch(const std::exception& e){throw std::invalid_argument("line "+std::to_string(line_no)+": "+e.what());}
    }
    if(in_batch||in_graph)throw std::invalid_argument("unterminated scope");
    if(out.commands.empty()||!live.empty())throw std::invalid_argument("empty program or objects not explicitly freed");
    return out;
}
}
