#pragma once
// RCT supplies its archive-backed owner and omission map to the same
// dense connector used by the raw resident GGUF host.
#include "../rax-reference/connectors/dense-worker-connector.h"
namespace runnable {
namespace rp=roots::rax2::policy;
namespace dense_connector=roots::rax2::dense_connector;
using DensePager=dense_connector::DensePager;
using dense_connector::worker_budget;
using dense_connector::dense_page_catalog;
using dense_connector::open_worker_model;
inline void worker_decode(Whole& native,DensePager& page,llama_context* ctx,std::vector<Token>& batch,RaxLive* rax=nullptr){
    const auto* mapped_direct=std::getenv("ROOTS_RCT_MAPPED_DIRECT");
    dense_connector::worker_decode(native,page,rax,!mapped_direct||std::string_view(mapped_direct)!="0",
        [&]{native.decode(ctx,batch);});
}
}
