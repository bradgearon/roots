#include "roots-quest.h"
#include <cassert>
#include <iostream>
#include <limits>
#include <vector>
int main(){
    const float inf=std::numeric_limits<float>::infinity();
    // Four pages, two tokens per page. Protect edges. The middle page
    // chosen must change with the sign of the actual query vector.
    std::vector<float> k{0,0, 0,0, 10,0, 9,0, -10,0,-9,0, 0,0,0,0};
    std::vector<float> mask(8,0),out(8),q{1,0};
    auto s=roots_quest::apply(q,k,mask,out,2,3);
    assert(s.eligible==4&&s.selected==3&&out[2]==0&&out[4]==-inf);
    q[0]=-1;s=roots_quest::apply(q,k,mask,out,2,3);
    assert(out[2]==-inf&&out[4]==0&&out[0]==0&&out[7]==0);
    mask[7]=-inf;s=roots_quest::apply(q,k,mask,out,2,9);
    assert(s.selected==4&&out==mask);
    mask[4]=mask[5]=-inf;s=roots_quest::apply(q,k,mask,out,2,3);
    assert(s.eligible==3&&s.selected==3&&out==mask);
    q[0]=inf;s=roots_quest::apply(q,k,mask,out,2,2);
    assert(s.eligible==0&&out==mask);
    std::cout<<"Quest live-key page selection reference checks passed\n";
}
