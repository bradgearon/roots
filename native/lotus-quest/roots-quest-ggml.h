// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
#pragma once
#include "roots-quest.h"
#include "ggml.h"
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstdint>

namespace roots_quest {
// Read once in the dedicated, host-owned model process. Zero is exact mode.
inline std::size_t configured_budget() {
    static const auto value=[](){
        const char *s=std::getenv("ROOTS_QUEST_PAGES");
        if(!s||!*s)return std::size_t(0);
        char *end=nullptr;const auto n=std::strtoul(s,&end,10);
        return *end=='\0'&&n>=2&&n<=256?std::size_t(n):std::size_t(0);
    }();
    return value;
}
// ggml CPU custom node. q=[d,1,heads,1], k=[d,kv,kvheads,1],
// original mask=[kv,>=1,1,1], all contiguous float32. Dense matmul
// still runs in the ordinary graph. A per-head causal mask is the result.
inline void mask_node(ggml_tensor *dst,int ith,int,void *) {
    if(ith!=0)return;
    const auto *q=dst->src[0], *k=dst->src[1], *mask=dst->src[2];
    const auto d=std::size_t(q->ne[0]), n=std::size_t(k->ne[1]);
    const auto heads=std::size_t(q->ne[2]), kv_heads=std::size_t(k->ne[2]);
    const auto group=heads/kv_heads;
    const auto *qp=static_cast<const float *>(q->data);
    const auto *kp=static_cast<const float *>(k->data);
    const auto *mp=static_cast<const float *>(mask->data);
    auto *op=static_cast<float *>(dst->data);
    std::size_t eligible=0,selected=0;
    for(std::size_t h=0;h<heads;++h){
        const auto result=apply({qp+h*d,d},{kp+(h/group)*n*d,n*d},{mp,n},
            {op+h*n,n},16,configured_budget());
        eligible+=result.eligible;selected+=result.selected;
    }
    if(eligible>selected){
        static std::atomic<std::uint64_t> events{0};
        // Emit bounded telemetry; the first real pruning event establishes
        // that this isn't merely a compiled capability marker.
        const auto count=++events;
        if(count==1||count%128==0){
            std::fprintf(stderr,"roots-quest-v1 active pages=%zu/%zu event=%llu\n",
                selected,eligible,static_cast<unsigned long long>(count));
            std::fflush(stderr);
        }
    }
}
}
