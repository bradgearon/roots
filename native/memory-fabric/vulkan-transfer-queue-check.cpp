#include "vulkan-transfer-queue.h"
#include <iostream>
using namespace roots::memory;
int main(){
    using P=transfer_queue_policy;
    std::vector<VkQueueFamilyProperties> q(4);
    q[0].queueFlags=VK_QUEUE_GRAPHICS_BIT|VK_QUEUE_COMPUTE_BIT|VK_QUEUE_TRANSFER_BIT;q[0].queueCount=16;
    q[1].queueFlags=VK_QUEUE_TRANSFER_BIT;q[1].queueCount=0;
    q[2].queueFlags=VK_QUEUE_TRANSFER_BIT|VK_QUEUE_SPARSE_BINDING_BIT;q[2].queueCount=2;
    q[3].queueFlags=VK_QUEUE_COMPUTE_BIT|VK_QUEUE_TRANSFER_BIT;q[3].queueCount=8;
    if(select_transfer_family(q,P::automatic)!=2 || select_transfer_family(q,P::transfer)!=2 ||
       select_transfer_family(q,P::graphics)!=0)return 1;
    q[2].queueCount=0;
    if(select_transfer_family(q,P::automatic)!=0 || select_transfer_family(q,P::transfer)!=UINT32_MAX)return 2;
    q[0].queueCount=0;
    if(select_transfer_family(q,P::automatic)!=3)return 3;
    q[3].queueCount=0;
    if(select_transfer_family(q,P::automatic)!=UINT32_MAX)return 4;
    std::cout<<"transfer queue selection contract passed\n";
}
