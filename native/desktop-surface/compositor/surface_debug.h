// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
#pragma once
#include <windows.h>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace roots::surface {
// Debug data is in-memory geometry/counts only. It never enters the
// Experience stream or the translation socket.
struct DebugBox {
    RECT bounds{}; // source-local capture coordinates
    uint64_t id{};
    bool operator==(DebugBox const& b)const{return id==b.id&&EqualRect(&bounds,&b.bounds)!=FALSE;}
};
enum class DebugPhase {idle,detecting,recognizing,fullOcr,failed};
struct DebugSnapshot {
    uint64_t epoch{},revision{},active{},queued{},result{},resultTick{};
    DebugPhase phase=DebugPhase::idle;
    std::wstring reason,queuedReason,backend;
    bool settling=false,gpu=false,fallback=false;
    unsigned motion{},stableMs{},crops{},total{},lines{},detectorMs{},cropQueued{},cropActive{};
    std::vector<DebugBox> found; // last complete detector snapshot
};
class DebugFeed {
    mutable std::mutex gate;
    DebugSnapshot value;
public:
    void reset(uint64_t epoch){
        std::lock_guard lock(gate);auto rev=value.revision+1;value={};value.epoch=epoch;value.revision=rev;
    }
    template<class F> void change(uint64_t epoch,F&& fn){
        std::lock_guard lock(gate);
        if(value.epoch!=epoch)return;
        fn(value);++value.revision;
    }
    DebugSnapshot snapshot()const{std::lock_guard lock(gate);return value;}
    // The compositor polls independently of UIA and OCR.
    bool readIfChanged(uint64_t epoch,uint64_t previous,DebugSnapshot& out)const{
        std::lock_guard lock(gate);
        if(value.epoch!=epoch){if(out.epoch==epoch){out={};return true;}return false;}
        if(previous==value.revision&&out.epoch==epoch)return false;
        out=value;return true;
    }
};
}
