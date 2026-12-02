#include "../pcm_queue.h"
#include <cassert>
#include <array>
int main() {
    PcmQueue q(4);
    std::int16_t a[]={1,2,3,4,5,6};
    std::array<std::int16_t,5> out{};
    q.push(a,6);
    assert(q.dropped()==2);
    q.push(a,2);
    assert(q.dropped()==4);
    assert(q.pop(out.data(),out.size())==4);
    assert((out==std::array<std::int16_t,5>{5,6,1,2,0}));
    q.push(nullptr,4,true);
    assert(q.wait_for_block(4,std::chrono::milliseconds(1)));
    assert(q.pop(out.data(),5)==4);
    assert((out==std::array<std::int16_t,5>{0,0,0,0,0}));
    q.stop();
    q.push(a,4);
    assert(!q.wait_for_block(1,std::chrono::milliseconds(1)));
    assert(q.pop(out.data(),5)==0);
}
