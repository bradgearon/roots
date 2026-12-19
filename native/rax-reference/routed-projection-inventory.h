#pragma once
#include <string_view>
namespace roots::rax2::routed_inventory {
enum class Role { other, gate_up, up, gate, down };
constexpr Role role(std::string_view name){
    if(!name.starts_with("blk."))return Role::other;
    if(name.ends_with(".ffn_gate_up_exps.weight"))return Role::gate_up;
    if(name.ends_with(".ffn_up_exps.weight"))return Role::up;
    if(name.ends_with(".ffn_gate_exps.weight"))return Role::gate;
    if(name.ends_with(".ffn_down_exps.weight"))return Role::down;
    return Role::other;
}
constexpr const char* name(Role r){
    switch(r){case Role::gate_up:return "gate_up";case Role::up:return "up";
        case Role::gate:return "gate";case Role::down:return "down";default:return "other";}
}
constexpr unsigned vectors(Role r,unsigned slots){return r==Role::down?slots:1;}
}
