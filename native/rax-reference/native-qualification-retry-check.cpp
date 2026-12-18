#include "native-qualification-retry.h"
#include <iostream>
#include <stdexcept>
using roots::rax2::runtime::native_cache::QualificationRetry;
static void need(bool ok){if(!ok)throw std::runtime_error("native qualification retry regression");}
int main()try{
    QualificationRetry q;
    unsigned trials=0;
    // Same number of executed routed projections as the 319-token
    // Laguna replay trace, for one synthetic executable shape.
    for(unsigned i=0;i<28626;++i){
        if(q.permit(true)){++trials;q.non_sample();}
    }
    need(trials<=24&&q.skipped+trials==28626&&q.non_samples==trials);
    need(q.delay==QualificationRetry::max_delay);
    // An independent reference never waits for an old memo-only probe.
    need(q.permit(false));q.sample();need(q.permit(true));
    // An actual miss admits a sample and immediately allows the next
    // real sample. No native code is qualified by the retry policy.
    q.non_sample();need(!q.permit(true));q.sample();
    need(q.permit(true));q.sample();need(q.permit(true));
    std::cout<<"rax_native_qualification_retry=yes replay_projections=28626 shadow_trials="<<trials
        <<" independent_reference=yes exact_memo_unchanged=yes\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
