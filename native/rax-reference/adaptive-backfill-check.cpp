#include "adaptive-backfill.h"
#include <iostream>
using namespace roots::rax2::backfill;
static void need(bool ok){if(!ok)throw std::runtime_error("adaptive backfill regression");}
int main()try{
    need(update_heat(10,3)==8);
    need(update_heat(UINT64_MAX,UINT64_MAX)==UINT64_MAX);
    auto pairs=choose({8,1,10,7},{1,1,0,0},2,2);
    need(pairs.size()==1&&pairs[0].incoming==2&&pairs[0].outgoing==1);
    need(choose({4,5},{1,0}).empty());
    need(choose({0,0},{1,0}).empty());
    need(choose({0,9,9},{1,0,0},1)[0].incoming==1);
    need(choose({1,2},{1,1}).empty());
    need(choose({1,2},{0,0}).empty());
    need(worker_score(UINT64_MAX,UINT64_MAX)==UINT64_MAX);
    need(choose_workers({0,0},{0,1},{1,0}).empty());
    need(choose_workers({800,0},{0,2},{1,0}).empty());
    auto worker=choose_workers({80,0,0,0},{0,4,3,1},{1,0,0,0},1);
    need(worker.size()==1&&worker[0].incoming==1&&worker[0].outgoing==0);
    need(choose_workers({0,0},{4,4},{1,0}).empty());
    need(choose_workers({0,0},{0,8},{1,0},0).empty());
    {
        const std::vector<std::uint64_t> history{0,0,0,0},recent{1,1,8,6};
        const std::vector<unsigned char> resident{1,1,0,0},locked{1,0,0,0};
        auto changes=choose_interleaved(history,recent,resident,locked,8,true);
        need(changes.size()==1&&changes[0].incoming==2&&changes[0].outgoing==1);
        need(choose_interleaved({0,0},{4,5},{1,0},{0,0},8,true).size()==1);
        need(choose_interleaved({0,0},{8,9},{1,0},{0,0},8,true).empty());
        need(choose_interleaved({0,0},{0,1},{1,0},{0,0},8,true).empty());
        need(choose_interleaved({0,0},{0,8},{1,0},{1,0},8,false).empty());
    }
    {
        const auto normalized=normalize_history({1000000,500000,0});
        need(normalized[0]<=128&&normalized[1]<=64&&normalized[1]>0&&normalized[2]==0);
        auto changed=choose_interleaved(normalized,{0,0,5},{1,1,0},{0,0,0},1,true);
        need(changed.size()==1&&changed[0].incoming==2);
        TemporalRoutes temporal(8192);
        temporal.observe(8191,1);temporal.observe(8191,1);
        need(temporal.bonus(8191,1)==0);
        temporal.observe(8191,2);need(temporal.bonus(8191,2)==1);
        temporal.observe(8191,3);need(temporal.bonus(8191,3)==2);
        need(temporal.bonus(8191,4)==0);
        temporal.observe(8191,5);need(temporal.bonus(8191,5)==0);
    }
    std::uint64_t cases=0,moves=0;
    // Enumerate every four-expert heat vector (0..4), every residency
    // mask, and several limits. Validate order, gain, uniqueness and
    // physical-slot conservation under the demote-then-promote rule.
    for(unsigned n=0;n<625;++n){
        std::vector<std::uint64_t> heat(4);unsigned code=n;
        for(auto& h:heat){h=code%5;code/=5;}
        for(unsigned mask=0;mask<16;++mask)for(unsigned limit=0;limit<=4;++limit){
            std::vector<unsigned char> resident(4);
            for(unsigned e=0;e<4;++e)resident[e]=(mask>>e)&1;
            Slots ledger(4,std::count(resident.begin(),resident.end(),1));
            for(unsigned e=0;e<4;++e)if(resident[e])ledger.claim(e);
            ledger.check(resident);const auto original=resident;
            const auto count=ledger.size();auto swaps=choose(heat,resident,limit);
            need(swaps.size()<=limit);
            std::vector<unsigned char> seen(4);
            for(auto p:swaps){
                need(original[p.outgoing]&&!original[p.incoming]&&!seen[p.outgoing]&&!seen[p.incoming]);
                need(heat[p.incoming]>=heat[p.outgoing]&&heat[p.incoming]-heat[p.outgoing]>=2);
                seen[p.outgoing]=seen[p.incoming]=1;
                resident[p.outgoing]=0; // published mapped fallback
                ledger.release(p.outgoing);
            }
            ledger.check(resident);
            for(auto p:swaps){ledger.claim(p.incoming);resident[p.incoming]=1;++moves;}
            ledger.check(resident);need(ledger.size()==count);
            ++cases;
        }
    }
    // A full Laguna-scale pool with an initially unranked placement must
    // match a fresh warm load after a single request-boundary refresh.
    {
        constexpr std::size_t entries=78*256,capacity=7552;
        std::vector<std::uint64_t> heat(entries,0);
        std::vector<unsigned char> resident(entries,0);
        Slots slots(entries,capacity);
        for(std::size_t e=0;e<capacity;++e){slots.claim(e);resident[e]=1;}
        std::vector<std::size_t> target;
        for(std::size_t e=4096;e<4096+capacity;++e){target.push_back(e);heat[e]=100;}
        const auto moves=reconcile_profile(target,heat,resident,capacity);
        need(moves.incoming.size()==4096&&moves.outgoing.size()==4096&&moves.retained==capacity-4096);
        for(auto e:moves.outgoing){need(resident[e]);resident[e]=0;slots.release(e);}
        slots.check(resident);
        for(auto e:moves.incoming){need(!resident[e]);slots.claim(e);resident[e]=1;}
        slots.check(resident);
        for(std::size_t e=0;e<entries;++e)need(bool(resident[e])==(e>=4096&&e<4096+capacity));
        const auto again=reconcile_profile(target,heat,resident,capacity);
        need(again.incoming.empty()&&again.outgoing.empty()&&again.retained==capacity);
        // Partial profile should reuse free capacity before evicting.
        const auto partial=reconcile_profile({2,3},{0,0,4,5,0},{1,0,0,0,0},3);
        need(partial.incoming.size()==2&&partial.outgoing.empty());
        // Shrink or growth uses the newly ranked target, not stale slots.
        const auto changed=reconcile_profile({3,4},{1,1,2,8,9},{1,1,0,0,0},2);
        need(changed.incoming.size()==2&&changed.outgoing.size()==2);
        ++cases;
    }
    // Multiple replacements of the same physical pool slots.
    Slots ledger(16,3);std::vector<unsigned char> resident(16);
    for(unsigned e=0;e<3;++e){ledger.claim(e);resident[e]=1;}
    for(unsigned round=0;round<10000;++round){
        std::vector<std::uint64_t> heat(16);
        for(unsigned e=0;e<16;++e)heat[e]=(e*31+round*17)%101;
        auto swaps=choose(heat,resident,2);
        for(auto p:swaps){resident[p.outgoing]=0;ledger.release(p.outgoing);}
        ledger.check(resident);
        for(auto p:swaps){ledger.claim(p.incoming);resident[p.incoming]=1;++moves;}
        ledger.check(resident);need(ledger.size()==3);
        ++cases;
    }
    std::cout<<"rax_adaptive_backfill_validated=yes cases="<<cases<<" replacements="<<moves<<" slot_conservation=yes\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
