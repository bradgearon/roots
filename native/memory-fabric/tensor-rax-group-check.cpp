#include "tensor-projection-group.h"
#include <iostream>
namespace t=roots::memory::compute::tensor;
static void check(bool ok){if(!ok)throw std::runtime_error("RAX group contract");}
int main(){
    try{
        auto rules=t::parse_rax_shape_rules("64x32=q8_1_compat,32x32=off");
        check(t::select_rax_projection({1,64,32},t::dtype::q8_0,t::rax_projection_policy::off,rules)==t::rax_projection_policy::q8_1_compat);
        check(t::select_rax_projection({1,32,32},t::dtype::q8_0,t::rax_projection_policy::digit8,rules)==t::rax_projection_policy::off);
        check(t::select_rax_projection({2,64,32},t::dtype::q8_0,t::rax_projection_policy::digit8,rules)==t::rax_projection_policy::off);
        for(auto invalid:{"64x31=digit8","64x32=unknown","64x32=off,64x32=digit8","64x32=off,"}){
            bool rejected=false;try{(void)t::parse_rax_shape_rules(invalid);}catch(const std::invalid_argument&){rejected=true;}
            check(rejected);
        }
        t::program p;
        auto add=[&](uint64_t id,t::dtype type,uint64_t n,uint64_t k){
            p.registers.push_back({{id,0,t::storage_bytes(type,n*k)},type,2,{n,k,0,0}});
            return uint16_t(p.registers.size()-1);
        };
        auto x=add(1,t::dtype::f32,1,32);
        auto w1=add(2,t::dtype::q8_0,64,32),w2=add(3,t::dtype::q8_0,32,32),w3=add(4,t::dtype::q8_0,96,32);
        auto y1=add(5,t::dtype::f32,1,64),y2=add(6,t::dtype::f32,1,32),y3=add(7,t::dtype::f32,1,96);
        t::instruction a{t::op::matmul_quantized,y1,x,w1},b{t::op::matmul_quantized,y2,x,w2},c{t::op::matmul_quantized,y3,x,w3};
        p.code={a,b,c};(void)t::validate(p);
        check(t::rax_group_compatible(p,a,b)&&t::rax_group_compatible(p,a,c)&&t::rax_group_compatible(p,b,c));
        auto overlap=p;
        overlap.registers[y2].address.object=overlap.registers[y1].address.object;
        check(!t::rax_group_compatible(overlap,a,b));
        auto changed=b;changed.a=y2;changed.dst=x;
        check(!t::rax_group_compatible(p,a,changed));
        auto packed=p;
        packed.registers[w2].address.object=packed.registers[w1].address.object;
        packed.registers[w2].address.offset=packed.registers[w1].address.bytes;
        packed.registers[y2].address.object=packed.registers[y1].address.object;
        packed.registers[y2].address.offset=packed.registers[y1].address.bytes;
        packed.code={a,b};
        t::execution_options opts;opts.rax_projection=t::rax_projection_policy::q8_1_ordered;
        auto merged=t::lower_contiguous_q8_groups(packed,false,&opts);
        check(merged.groups==1&&merged.removed==1&&merged.graph.code.size()==1);
        check(t::quant_geometry(merged.graph,merged.graph.code.front()).n==96);
        opts.rax_shape_rules=t::parse_rax_shape_rules("96x32=off");
        check(t::lower_contiguous_q8_groups(packed,false,&opts).groups==0);
        opts.rax_shape_rules=t::parse_rax_shape_rules("32x32=digit8");
        check(t::lower_contiguous_q8_groups(packed,false,&opts).groups==0);
        opts.rax_projection=t::rax_projection_policy::off;opts.rax_shape_rules.clear();
        check(t::lower_contiguous_q8_groups(packed,false,&opts).groups==0);
        std::cout<<"rax_group_contract=yes mixed_shape=yes dependency_hazards_rejected=yes route_aware_coalescing=yes\n";
        return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
