// Compile and check the shared contract without a GPU or CUDA toolkit.
#include "rax-plan.h"
#include <iostream>
#include <stdexcept>
using namespace roots::rax2::runtime;
static void require(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
int main()try{
    Plan p{};
    require(prepare_plan(p,12,512,2048,8192,Route::q8_1_shared),"large metadata-derived expert bank");
    require(p.experts==8192&&p.weight_bytes==p.expert_bytes*8192,"large bank checked extent");
    require(!prepare_plan(p,12,512,2048,UINT32_MAX,Route::q8_1_shared),"signed graph ID bound");
    require(prepare_plan(p,12,1408,2816,128,Route::q8_1_shared),"Gemma routed gate/up");
    require(p.expert_bytes==2230272&&p.weight_bytes==285474816&&p.workspace_bytes==4224,"Gemma packed geometry");
    require(prepare_plan(p,8,262144,32,1,Route::q8_1_ordered),"dense upper row limit");
    require(p.weight_bytes==262144ull*34,"dense packed extent");
    require(!prepare_plan(p,8,262145,32,1,Route::q8_1_ordered)&&p==Plan{},"dense overflow rows");
    require(prepare_plan(p,14,65536,256,2,Route::q8_1_ordered),"routed upper row limit");
    require(!prepare_plan(p,14,65537,256,2,Route::q8_1_ordered)&&p==Plan{},"routed overflow rows");
    require(!prepare_plan(p,14,16,256,2,Route::q8_1_shared),"invalid shared quant");
    require(!prepare_plan(p,12,16,255,2,Route::q8_1_ordered),"invalid packed width");
    std::cout<<"rax_plan_contract=yes\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
