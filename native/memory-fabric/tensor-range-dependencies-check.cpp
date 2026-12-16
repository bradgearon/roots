#include "tensor-range-dependencies.h"
#include <stdexcept>
#include <iostream>
using roots::memory::tensor_range_dependencies;
static void require(bool x){if(!x)throw std::runtime_error("tensor range dependency contract");}
int main(){
    tensor_range_dependencies d(4);
    d.add({0,1},false);
    d.add({1,2,2},false);
    d.add({0},true);
    d.add({3},false);
    d.add({},true);
    d.publish(1);require(d.ready()==0);
    d.publish(0);require(d.ready()==1 && d.ranges_pending()==2);
    d.publish(2);require(d.ready()==2);
    d.publish(3);require(d.ready()==3 && d.tail_blocked()==2 && d.tensors()==5 && d.ranges_pending()==0);
    bool rejected=false;
    try{d.publish(3);}catch(const std::logic_error&){rejected=true;}
    require(rejected);
    std::cout<<"tensor range dependencies: shared coverage, partial readiness and edge gating passed\n";
}
