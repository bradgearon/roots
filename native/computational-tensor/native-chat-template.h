#pragma once
// Render the actual local GGUF Jinja using the pinned llama.cpp sources.
#include "jinja/parser.h"
#include "jinja/runtime.h"
#include "json.h"
#include "llama.h"
#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
namespace roots::rct::chat {
inline std::string piece(const llama_vocab* vocab,llama_token id){
    if(id<0)return {};
    std::vector<char> buf(256);
    int n=llama_token_to_piece(vocab,id,buf.data(),int(buf.size()),0,true);
    if(n<0){
        if(n < -65536)throw std::runtime_error("chat special token extent");
        buf.resize(-n);n=llama_token_to_piece(vocab,id,buf.data(),int(buf.size()),0,true);
    }
    if(n<0||std::size_t(n)>buf.size())throw std::runtime_error("chat special token conversion");
    return std::string(buf.data(),n);
}
inline bool spark(llama_model* model){
    char value[128]{};
    auto n=llama_model_meta_val_str(model,"general.architecture",value,sizeof(value));
    return n>=0&&n<int(sizeof(value))&&std::string(value)=="spark2_5";
}
inline std::string render_messages(llama_model* model,const common_json& messages,const std::string& prompt){
    const char* raw=llama_model_chat_template(model,nullptr);
    if(!raw||!*raw||std::strlen(raw)>262144)
        throw std::runtime_error("missing or oversized model chat template; use --raw for completion");
    const auto* v=llama_model_get_vocab(model);
    common_json vars=common_json::object();
    vars["messages"]=messages;
    vars["tools"]=common_json::array();
    vars["add_generation_prompt"]=true;
    vars["enable_thinking"]=false;
    vars["reasoning_effort"]="low";
    vars["bos_token"]=piece(v,llama_vocab_bos(v));
    vars["eos_token"]=piece(v,llama_vocab_eos(v));
    jinja::lexer lexer;
    auto lex=lexer.tokenize(raw);
    auto program=jinja::parse_from_tokens(lex);
    jinja::context ctx(lex.source);
    jinja::global_from_json(ctx,vars,false);
    jinja::runtime runtime(ctx);
    auto text=jinja::runtime::gather_string_parts(runtime.execute(program))->as_string().str();
    if(text.empty()||text.size()>262144||text.find(prompt)==std::string::npos)
        throw std::runtime_error("chat template did not render user message");
    if(spark(model)){
        constexpr const char* begin=u8"<\uFF5Cstart\u2581of\u2581sentence\uFF5C>";
        constexpr const char* end=u8"<\uFF5Cend\u2581of\u2581sentence\uFF5C>";
        const std::string user=std::string(begin)+"<|User|>";
        const std::string bot=std::string(begin)+"<|Bot|>";
        const auto up=text.find(user),bp=text.rfind(bot);
        if(up==std::string::npos||bp==std::string::npos||bp<=up||
           text.find(end,up)==std::string::npos||text.find(prompt,up)>=bp)
            throw std::runtime_error("Spark template missing user/assistant turn delimiters");
        if(text.find("<|System|>")==std::string::npos)
            throw std::runtime_error("Spark template missing system turn");
    }
    return text;
}
inline std::string render(llama_model* model,const std::string& prompt){
    auto messages=common_json::array();
    messages.push_back({{"role","user"},{"content",prompt}});
    return render_messages(model,messages,prompt);
}
inline std::vector<llama_token> turn_stops(llama_model* model,bool chat_mode){
    std::vector<llama_token> out;
    if(!chat_mode||!spark(model))return out;
    auto* vocab=llama_model_get_vocab(model);
    // Resolve actual single-token boundaries from this vocabulary.
    for(const char* marker:{u8"<\uFF5Cend\u2581of\u2581sentence\uFF5C>",
                           u8"<\uFF5Cstart\u2581of\u2581sentence\uFF5C>",
                           "<|User|>","<|System|>","<|Bot|>"}){
        llama_token ids[16]{};
        int n=llama_tokenize(vocab,marker,int(std::strlen(marker)),ids,16,false,true);
        if(n==1&&piece(vocab,ids[0])==marker&&std::find(out.begin(),out.end(),ids[0])==out.end())
            out.push_back(ids[0]);
    }
    return out;
}
inline bool stop(const llama_vocab* vocab,llama_token id,const std::vector<llama_token>& turns){
    return llama_vocab_is_eog(vocab,id)||std::find(turns.begin(),turns.end(),id)!=turns.end();
}
}
