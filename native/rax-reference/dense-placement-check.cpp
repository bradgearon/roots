#include "dense-placement.h"
#include "model-adapter.h"
#include "fixed-admission.h"
#include <stdexcept>
using roots::rax2::dense_placement::fit;
static void check(bool ok){if(!ok)throw std::runtime_error("dense placement regression");}
using roots::rax2::model_adapter::Route;
using roots::rax2::model_adapter::select;
static_assert(select(true,false,0,true)==Route::fixed_dense);
static_assert(select(true,true,0,true)==Route::fixed_routed);
static_assert(select(true,true,30,true)==Route::paged_routed);
static_assert(select(true,true,33,true)==Route::paged_routed);
static_assert(select(true,true,256,true)==Route::paged_routed);
static_assert(select(true,true,257,true)==Route::fixed_routed);
static_assert(select(true,true,0,false)==Route::unsupported);
static_assert(select(false,true,0,true)==Route::unsupported);
namespace admission=roots::rax2::fixed_admission;
static_assert(admission::profiles.size()==8);
static_assert(!admission::decode_wins(8550.34,8632.69,63,63));
static_assert(!admission::decode_wins(8701.26,8762.04,63,63));
static_assert(admission::decode_wins(100.0,95.0,63,63));
static_assert(!admission::decode_wins(100.0,99.5,63,63));
static_assert(!admission::decode_wins(100.0,50.0,63,32));
static_assert(!admission::decode_wins(0.0,1.0,63,63));
static_assert(admission::includes(admission::Profile::attention_input,"blk.1.attn_qkv.weight",0,3));
static_assert(admission::includes(admission::Profile::attention_output,"blk.1.attn_output.weight",0,3));
static_assert(admission::includes(admission::Profile::attention_other,"blk.1.attn_gate.weight",0,3));
static_assert(!admission::includes(admission::Profile::attention_other,"blk.1.attn_qkv.weight",0,3));
static_assert(admission::includes(admission::Profile::all,"output.weight",0,3));
static_assert(!admission::includes(admission::Profile::no_output,"output.weight",3,3));
static_assert(!admission::includes(admission::Profile::no_output,"token_embd.weight",3,3));
static_assert(admission::includes(admission::Profile::ffn,"blk.1.ffn_up.weight",0,3));
static_assert(!admission::includes(admission::Profile::ffn,"blk.1.attn_q.weight",3,3));
static_assert(admission::includes(admission::Profile::attention,"blk.1.attn_q.weight",0,3));
static_assert(admission::includes(admission::Profile::exact_only,"output.weight",3,3));
static_assert(!admission::includes(admission::Profile::exact_only,"output.weight",2,3));
static_assert(!admission::includes(admission::Profile::exact_only,"output.weight",1,1));
int main(){
    using roots::rax2::dense_placement::effective_free;
    using roots::rax2::dense_placement::runtime_fits;
    constexpr std::uint64_t mib=1ull<<20;
    using roots::rax2::dense_placement::worker_pool_budget;
    static_assert(worker_pool_budget(2000,6000,2000,UINT64_MAX,1500,256)==6244);
    static_assert(worker_pool_budget(2000,6000,2000,5000,1500,256)==3000);
    static_assert(worker_pool_budget(500,0,2000,5000,1500,256)==0);
    static_assert(worker_pool_budget(8000,0,6000,5000,1500,256)==0);
    static_assert(worker_pool_budget(UINT64_MAX,1,0,UINT64_MAX,0,0)==UINT64_MAX);
    static_assert(std::string_view(roots::rax2::model_adapter::connector_name(Route::fixed_dense))=="dense_weight_connector");
    static_assert(std::string_view(roots::rax2::model_adapter::connector_name(Route::paged_routed))=="routed_expert_connector");
    static_assert(effective_free(2000,true,3000,2000)==1000);
    static_assert(effective_free(2000,true,1000,2000)==0);
    static_assert(effective_free(2000,false,0,0)==2000);
    static_assert(!runtime_fits(27,12000,UINT64_MAX,1595400192,1500*mib,256*mib));
    static_assert(!runtime_fits(27,12000,UINT64_MAX,1628127232,1500*mib,256*mib));
    static_assert(runtime_fits(26,12000,UINT64_MAX,1756*mib,1500*mib,256*mib));
    static_assert(!runtime_fits(26,12000,11999,4000*mib,1500*mib,256*mib));
    static_assert(runtime_fits(0,0,0,0,1500*mib,256*mib));
    static_assert(!runtime_fits(0,1,0,0,1500*mib,256*mib));
    const std::vector<std::uint64_t> blocks{100,200,300,400,500};
    auto all=fit(blocks,100,10,2000,100,50,UINT64_MAX,5);
    check(all.blocks==5&&all.weights==1600&&all.kv==50);
    auto capped=fit(blocks,100,10,2000,100,50,1000,5);
    check(capped.blocks==2&&capped.weights==1000);
    auto free=fit(blocks,100,10,1100,100,50,UINT64_MAX,5);
    check(free.blocks==1&&free.weights==600);
    auto hint=fit(blocks,100,10,2000,100,50,UINT64_MAX,2);
    check(hint.blocks==2&&hint.weights==1000);
    check(fit(blocks,100,10,100,100,50,UINT64_MAX,5).blocks==0);
    check(fit(blocks,100,UINT64_MAX,2000,100,50,UINT64_MAX,5).blocks==0);
    check(fit(blocks,100,10,2000,100,50,99,5).blocks==0);
}
