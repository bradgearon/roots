#include "projection-adapter.h"
#include <array>
#include <iostream>
#include <stdexcept>
using namespace roots::rax2;
using namespace roots::rax2::projection;
static void need(bool b){if(!b)throw std::runtime_error("projection adapter regression");}
int main()try{
    alignas(8) std::array<unsigned char,4096> weights{},workspace{};
    std::array<float,32> input{};
    std::array<float,4> output{};
    std::array<std::uint32_t,64> records{},dirty{},state{};
    std::array<std::uint64_t,2> counts{};
    generic_memo::View memo{records.data(),dirty.data(),counts.data(),state.data(),1,64};
    Binding b;
    need(runtime::prepare_plan(b.plan,8,4,32,1,runtime::Route::q8_1_ordered));
    b.tensor_id=7;b.weights=weights.data();b.weight_bytes=weights.size();
    Call c{input.data(),sizeof(input),output.data(),sizeof(output),workspace.data(),workspace.size(),1};
    need(choose(b,c,memo,true)==Choice::stock);
    b.qualified=true;
    need(choose(b,c,memo,true)==Choice::rax_memo);
    need(choose(b,c,memo,false)==Choice::rax);
    need(choose(b,c)==Choice::rax);
    auto no_id=b;no_id.tensor_id=0;need(choose(no_id,c,memo,true)==Choice::rax);
    auto batch=c;batch.vectors=2;need(choose(b,batch,memo,true)==Choice::stock);
    auto alias=c;alias.output=input.data();need(choose(b,alias,memo,true)==Choice::stock);
    auto short_output=c;short_output.output_bytes=1;need(choose(b,short_output,memo,true)==Choice::stock);
    auto bad=b;++bad.plan.workspace_bytes;need(choose(bad,c,memo,true)==Choice::stock);
    auto smaller=memo;smaller.stride=8;need(choose(b,c,smaller,true)==Choice::rax);
    auto other=b;need(runtime::prepare_plan(other.plan,8,4,32,1,runtime::Route::fp32));
    need(choose(other,c,memo,true)==Choice::rax);
    unsigned stock=0,rax=0;
    auto s=[&]{++stock;return 0;};
    auto r=[&](bool cache){++rax;need(cache);return -17;};
    need(dispatch(choose(b,c,memo,true),s,r)==-17&&stock==0&&rax==1);
    need(dispatch(choose(b,batch,memo,true),s,r)==0&&stock==1&&rax==1);
    std::cout<<"rax_projection_adapter_validated=yes exact_scope_required=yes native_failure_propagated=yes\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
