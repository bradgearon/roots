// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <condition_variable>
#include <chrono>
#include <atomic>

// Bounded recent samples; no disk, no logging of samples, no allocation
// proportional to call duration. Each queue has one consumer.
class PcmQueue {
    std::mutex mutex_;
    std::condition_variable changed_;
    std::deque<std::int16_t> samples_;
    std::size_t cap_;
    bool stopped_{false};
    std::uint64_t dropped_{0};
public:
    explicit PcmQueue(std::size_t capacity) : cap_(capacity) {}
    void push(const std::int16_t* in, std::size_t count, bool silence=false) {
        std::lock_guard lock(mutex_);
        if(stopped_) return;
        if(count > cap_) {
            dropped_ += count-cap_;
            if(!silence) in += count-cap_;
            count=cap_;
        }
        while(samples_.size()+count>cap_) {samples_.pop_front(); ++dropped_;}
        for(std::size_t i=0;i<count;++i) samples_.push_back(silence?0:in[i]);
        changed_.notify_one();
    }
    std::size_t pop(std::int16_t* out, std::size_t count) {
        std::lock_guard lock(mutex_);
        const auto n=std::min(count,samples_.size());
        for(std::size_t i=0;i<n;++i) {out[i]=samples_.front();samples_.pop_front();}
        std::fill(out+n,out+count,0);
        return n;
    }
    bool wait_for_block(std::size_t count, std::chrono::milliseconds timeout) {
        std::unique_lock lock(mutex_);
        changed_.wait_for(lock,timeout,[&]{return stopped_||samples_.size()>=count;});
        return !stopped_ && samples_.size()>=count;
    }
    void stop() {
        std::lock_guard lock(mutex_); stopped_=true; samples_.clear(); changed_.notify_all();
    }
    std::uint64_t dropped() {
        std::lock_guard lock(mutex_); return dropped_;
    }
};
