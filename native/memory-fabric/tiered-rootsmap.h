#pragma once
#include "tiered-residency.h"
#include "striped-storage.h"

namespace roots::memory {
// Trusted local immutable map generation. ROOTS_STRIPE_1 validates
// geometry and shard lengths but does not authenticate source contents.
// Caller supplies a version identity and ensures files remain unchanged
// until invalidate() completes. No llama or GGML dependency.
inline tiered_residency::loader rootsmap_region_loader(striped::layout map,bytes budget=256*striped::mib){
    striped::validate(map);
    auto shared=std::make_shared<const striped::layout>(std::move(map));
    return [shared,budget](fabric& f,const std::string& hw,bytes offset,bytes length){
        return striped::load(f,hw,*shared,offset,length,budget).location;
    };
}
#ifdef _WIN32
inline tiered_residency::loader rootsmap_queued_region_loader(striped::layout map,striped::queue_options options={}){
    striped::validate(map);
    auto shared=std::make_shared<const striped::layout>(std::move(map));
    return [shared,options](fabric& f,const std::string& hw,bytes offset,bytes length){
        return striped::load_queued(f,hw,*shared,offset,length,options).location;
    };
}
#endif
}
