#pragma once
#include <vulkan/vulkan.h>
#include <cstdint>
#include <vector>
namespace roots::memory {
// Selection only. Caller must create/retrieve a queue and manage exclusive
// queue access, buffer ownership and synchronization. No physical engine claim.
enum class transfer_queue_policy { graphics, transfer, automatic };
inline bool dedicated_transfer(const VkQueueFamilyProperties& q) noexcept {
    return q.queueCount && (q.queueFlags & VK_QUEUE_TRANSFER_BIT) &&
        !(q.queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT));
}
inline uint32_t select_transfer_family(const std::vector<VkQueueFamilyProperties>& families,
    transfer_queue_policy policy) noexcept {
    if(policy != transfer_queue_policy::graphics)
        for(uint32_t i=0;i<families.size();++i)
            if(dedicated_transfer(families[i]))return i;
    if(policy != transfer_queue_policy::transfer)
        for(uint32_t i=0;i<families.size();++i)
            if(families[i].queueCount &&
                (families[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)))return i;
    return UINT32_MAX;
}
}
