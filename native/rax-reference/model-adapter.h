#pragma once
// Select an execution adapter independently of the model's filename,
// quantization and native-kernel eligibility. Unknown topology fails closed.
#include <cstddef>
namespace roots::rax2::model_adapter {
enum class Route { unsupported, fixed_dense, fixed_routed, paged_routed };
constexpr Route select(bool known,bool routed,std::size_t qualified_experts,
                       bool allow_fixed) noexcept {
    if(!known)return Route::unsupported;
    if(routed&&qualified_experts&&qualified_experts<=256)return Route::paged_routed;
    if(!allow_fixed)return Route::unsupported;
    return routed?Route::fixed_routed:Route::fixed_dense;
}
constexpr const char* connector_name(Route route) noexcept {
    switch(route){
        case Route::fixed_dense:return "dense_weight_connector";
        case Route::fixed_routed:return "resident_routed_connector";
        case Route::paged_routed:return "routed_expert_connector";
        default:return "unsupported";
    }
}
constexpr bool fixed(Route route) noexcept {
    return route==Route::fixed_dense||route==Route::fixed_routed;
}
constexpr const char* name(Route route) noexcept {
    switch(route){
        case Route::fixed_dense:return "dense";
        case Route::fixed_routed:return "routed_resident";
        case Route::paged_routed:return "paged_routed";
        default:return "unsupported";
    }
}
}
