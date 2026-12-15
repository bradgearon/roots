#pragma once
#include <array>
#include <string_view>
namespace roots::rax2::fixed_admission {
enum class Profile { all, no_output, ffn, attention, attention_input, attention_output, attention_other, exact_only };
inline constexpr std::array profiles{Profile::all,Profile::no_output,Profile::ffn,Profile::attention,Profile::attention_input,Profile::attention_output,Profile::attention_other,Profile::exact_only};
constexpr const char* name(Profile p) noexcept {
    switch(p){
        case Profile::all:return "all";
        case Profile::no_output:return "no_output";
        case Profile::ffn:return "ffn";
        case Profile::attention:return "attention";
        case Profile::attention_input:return "attention_input";
        case Profile::attention_output:return "attention_output";
        case Profile::attention_other:return "attention_other";
        case Profile::exact_only:return "exact_only";
    }
    return "unknown";
}
constexpr bool attention_input(std::string_view t) noexcept {
    return t.find(".attn_q")!=std::string_view::npos||t.find(".attn_k")!=std::string_view::npos||
           t.find(".attn_v")!=std::string_view::npos;
}
constexpr bool attention_output(std::string_view t) noexcept {
    return t.find(".attn_output.")!=std::string_view::npos||t.find(".attn_o.")!=std::string_view::npos;
}
constexpr bool includes(Profile p,std::string_view tensor,unsigned exact,unsigned samples) noexcept {
    switch(p){
        case Profile::all:return true;
        case Profile::no_output:return tensor!="output.weight"&&tensor!="token_embd.weight";
        case Profile::ffn:return tensor.find(".ffn_")!=std::string_view::npos;
        case Profile::attention:return tensor.find(".attn_")!=std::string_view::npos;
        case Profile::attention_input:return attention_input(tensor);
        case Profile::attention_output:return attention_output(tensor);
        case Profile::attention_other:return tensor.find(".attn_")!=std::string_view::npos&&!attention_input(tensor)&&!attention_output(tensor);
        case Profile::exact_only:return samples==3&&exact==samples;
    }
    return false;
}
}
