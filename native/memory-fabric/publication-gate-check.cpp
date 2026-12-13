#include "publication-gate.h"
#include <chrono>
#include <future>
#include <iostream>
#include <stdexcept>
using roots::memory::publication_gate;
using namespace std::chrono_literals;
static void require(bool b){if(!b)throw std::runtime_error("publication contract");}
int main(){
    publication_gate g({true,false,true});
    int first_weight=0, later_weight=0;
    auto graph=std::async(std::launch::async,[&]{
        if(!g.wait({0,1}))return -1;
        return first_weight*2; // actual first segment, no later weight access
    });
    try {
        first_weight=21;
        g.retire(0,true);
        g.retire(1,false);
        require(!g.ready({0,1}));
        require(graph.wait_for(0ms)==std::future_status::timeout);
        g.acquire(1);
        require(graph.wait_for(5s)==std::future_status::ready);
        require(graph.get()==42);
        require(!g.ready({2}));
        later_weight=7;
        g.retire(2,true);
        require(g.ready({0,1,2}) && later_weight==7);
        auto c=g.snapshot();
        require(c.visible==3 && c.retired==0 && c.pending==0);
        bool rejected=false;
        try{g.retire(0,true);}catch(const std::logic_error&){rejected=true;}
        require(rejected);
        rejected=false;
        try{g.ready({3});}catch(const std::out_of_range&){rejected=true;}
        require(rejected);
    }catch(...){g.fail();throw;}
    publication_gate cancelled({false});
    auto waiter=std::async(std::launch::async,[&]{return cancelled.wait({0});});
    cancelled.fail();
    require(waiter.wait_for(5s)==std::future_status::ready && !waiter.get());
    require(!cancelled.ready({}));
    std::cout<<"publication gate: dependency overlap, GPU acquire and cancellation passed\n";
}
