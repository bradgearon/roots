// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <mutex>

namespace roots::audio {
struct PcmStats {
    std::uint64_t samples=0,squareSum=0;
    unsigned peak=0;
};
// Aggregate-only interval meters. One producing thread per meter; readers
// take and reset the complete window under a short lock. No PCM retained.
class PcmMeter {
    std::mutex mutex_;
    PcmStats stats_;
public:
    void add(const std::int16_t* data,std::size_t count,bool silent=false){
        PcmStats block;
        block.samples=count;
        if(!silent){
            for(std::size_t i=0;i<count;++i){
                const std::int32_t sample=data[i];
                const unsigned magnitude=static_cast<unsigned>(sample<0?-sample:sample);
                block.peak=std::max(block.peak,magnitude);
                block.squareSum+=static_cast<std::uint64_t>(magnitude)*magnitude;
            }
        }
        std::lock_guard lock(mutex_);
        stats_.samples+=block.samples;
        stats_.squareSum+=block.squareSum;
        stats_.peak=std::max(stats_.peak,block.peak);
    }
    PcmStats take(){
        std::lock_guard lock(mutex_);
        auto result=stats_;stats_={};return result;
    }
};
}
