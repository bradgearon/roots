#pragma once
#include <array>
#include <string_view>
namespace roots::rax2::fixed_admission {
enum class Profile { all, no_output, ffn, attention, exact_only };
inline constexpr std::array profiles{Profile::all,Profile::no_output,Profile::ffn,Profile::attention,Profile::exact_only};
constexpr const char* name(Profile p) noexcept {
    switch(p){
        case Profile::all:return "all";
        case Profile::no_output:return "no_output";
        case Profile::ffn:return "ffn";
        case Profile::attention:return "attention";
        case Profile::exact_only:return "exact_only";
    }
    return "unknown";
}
constexpr bool includes(Profile p,std::string_view tensor,unsigned exact,unsigned samples) noexcept {
    switch(p){
        case Profile::all:return true;
        case Profile::no_output:return tensor!="output.weight"&&tensor!="token_embd.weight";
        case Profile::ffn:return tensor.find(".ffn_")!=std::string_view::npos;
        case Profile::attention:return tensor.find(".attn_")!=std::string_view::npos;
        case Profile::exact_only:return samples==3&&exact==samples;
    }
    return false;
}
}
