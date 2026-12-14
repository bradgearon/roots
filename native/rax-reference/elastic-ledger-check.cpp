#include "adaptive-backfill.h"
#include <iostream>
using namespace roots::rax2::backfill;
static void need(bool ok){if(!ok)throw std::runtime_error("elastic ledger regression");}
int main()try{
    std::uint64_t cases=0;
    for(std::size_t cap=0;cap<=12;++cap){
        for(unsigned mask=0;mask<(1u<<cap);++mask){
            for(std::size_t keep=0;keep<=cap;++keep){
                Slots slots(32,cap);
                std::vector<unsigned char> resident(32,0);
                std::vector<std::size_t> old(32,none);
                // Claim all slots, then create arbitrary holes.
                for(std::size_t e=0;e<cap;++e){old[e]=slots.claim(e);resident[e]=1;}
                for(std::size_t e=0;e<cap;++e)if(!(mask&(1u<<e))){slots.release(e);resident[e]=0;}
                for(std::size_t e=0;e<cap;++e)if(resident[e]&&old[e]>=keep){
                    resident[e]=0;slots.release(e);
                }
                slots.resize(keep);slots.check(resident);
                for(std::size_t e=0;e<cap;++e)if(resident[e])need(slots.slot(e)==old[e]);
                slots.resize(32);slots.check(resident);
                for(std::size_t e=0;e<cap;++e)if(resident[e])need(slots.slot(e)==old[e]);
                for(std::size_t e=0;e<32;++e)if(!resident[e]){slots.claim(e);resident[e]=1;}
                slots.check(resident);need(slots.size()==32);++cases;
            }
        }
    }
    Slots bad(2,2);bad.claim(0);bad.claim(1);
    bool rejected=false;try{bad.resize(1);}catch(const std::logic_error&){rejected=true;}
    need(rejected);
    std::cout<<"rax_elastic_ledger_validated=yes cases="<<cases<<" retained_slots_unchanged=yes live_tail_rejected=yes\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
