#pragma once
#include <condition_variable>
#include <chrono>
#include <cstddef>
#include <mutex>
#include <stdexcept>
#include <vector>
#include <utility>

namespace roots::memory {
// Per-load range IDs; never reuse a gate across model allocations. Consumers
// must enumerate every dependency, including aliases and postprocessed tails.
class publication_gate {
public:
    enum class state { pending, transfer_retired, visible };
    struct counts { std::size_t pending=0, retired=0, visible=0; };
    explicit publication_gate(std::vector<bool> host)
        : host_(std::move(host)), states_(host_.size(),state::pending) {}
    // Called after the final piece of a range retires. Host writes can be
    // consumed immediately; a GPU transfer fence is not compute visibility.
    void retire(std::size_t id,bool host) {
        std::lock_guard<std::mutex> lock(mutex_);
        check(id);
        if(failed_ || host_[id]!=host || states_[id]!=state::pending)
            throw std::logic_error("invalid publication retirement");
        states_[id]=host?state::visible:state::transfer_retired;
        changed_.notify_all();
    }
    // Call only after the actual backend has established a memory dependency
    // with its compute queue. Individual ranges can be acquired independently.
    void acquire(std::size_t id) {
        std::lock_guard<std::mutex> lock(mutex_);
        check(id);
        if(failed_ || host_[id] || states_[id]!=state::transfer_retired)
            throw std::logic_error("invalid publication acquire");
        states_[id]=state::visible;
        changed_.notify_all();
    }
    // Import a notification from a backend which has already retired the
    // transfer AND established the consumer queue dependency. Never call
    // from a raw disk completion callback or a mere GPU transfer fence.
    void publish_acquired(std::size_t id,bool host) {
        std::lock_guard<std::mutex> lock(mutex_);
        check(id);
        if(failed_||host_[id]!=host||states_[id]!=state::pending)
            throw std::logic_error("invalid acquired publication");
        states_[id]=state::visible;
        changed_.notify_all();
    }
    bool ready(const std::vector<std::size_t>& ids) const {
        std::lock_guard<std::mutex> lock(mutex_);
        validate(ids);
        return !failed_ && ready_locked(ids);
    }
    // Producer failure/cancellation is terminal. Never interpret it as ready.
    bool wait(const std::vector<std::size_t>& ids) {
        std::unique_lock<std::mutex> lock(mutex_);
        validate(ids);
        changed_.wait(lock,[&]{return failed_ || ready_locked(ids);});
        return !failed_;
    }
    template<class Rep,class Period>
    bool wait_for(const std::vector<std::size_t>& ids,const std::chrono::duration<Rep,Period>& limit) {
        std::unique_lock<std::mutex> lock(mutex_);
        validate(ids);
        return changed_.wait_for(lock,limit,[&]{return failed_||ready_locked(ids);})&&!failed_;
    }
    void fail() {
        std::lock_guard<std::mutex> lock(mutex_);
        failed_=true;
        changed_.notify_all();
    }
    counts snapshot() const {
        std::lock_guard<std::mutex> lock(mutex_);
        counts c;
        for(auto s:states_) {
            if(s==state::pending)++c.pending;
            else if(s==state::transfer_retired)++c.retired;
            else ++c.visible;
        }
        return c;
    }
private:
    void check(std::size_t id) const {
        if(id>=states_.size())throw std::out_of_range("publication range id");
    }
    void validate(const std::vector<std::size_t>& ids) const {
        for(auto id:ids)check(id);
    }
    bool ready_locked(const std::vector<std::size_t>& ids) const {
        for(auto id:ids)if(states_[id]!=state::visible)return false;
        return true;
    }
    std::vector<bool> host_;
    std::vector<state> states_;
    mutable std::mutex mutex_;
    std::condition_variable changed_;
    bool failed_=false;
};
}
