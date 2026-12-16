#include "rax-chat-template.h"
#include "../computational-tensor/native-chat-template.h"

namespace roots::rax2::chat {
std::string render(llama_model* model,const std::string& user){
    // Same embedded-template renderer and default nonthinking
    // user turn as the native RCT generation interface.
    return roots::rct::chat::render(model,user);
}
std::string render_history(llama_model* model,const std::string& json,unsigned drop_pairs){
    const auto all=common_json::parse(json);
    if(!all.is_array()||all.empty()||all.size()%2!=1)
        throw std::runtime_error("chat history must end with a user turn");
    for(std::size_t i=0;i<all.size();++i){
        const auto& m=all[i];
        if(!m.is_object()||!m.contains("role")||!m.contains("content")||
            !m["role"].is_string()||!m["content"].is_string()||
            m["role"].get<std::string>()!=(i%2?"assistant":"user"))
            throw std::runtime_error("invalid chat history turn");
    }
    if(std::size_t(drop_pairs)>all.size()/2)return {};
    auto messages=common_json::array();
    for(std::size_t i=std::size_t(drop_pairs)*2;i<all.size();++i)messages.push_back(all[i]);
    return roots::rct::chat::render_messages(model,messages,all.back()["content"].get<std::string>());
}
}
