#pragma once
#include <string>
struct llama_model;
namespace roots::rax2::chat {
// Implemented in the CPU-only C++17 adapter. Do not include
// the Jinja implementation or its JSON headers in the RAX ABI.
std::string render(llama_model* model,const std::string& user);
std::string render_history(llama_model* model,const std::string& json,unsigned drop_pairs);
}
