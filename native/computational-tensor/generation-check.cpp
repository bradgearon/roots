// Free-running diagnostic against the same model in three representations.
// The published package is not modified by this experiment.
#include "rct-executable-shared.h"
namespace generation_check {
static void escaped(const std::string& text){
    for(unsigned char c:text){
        if(c=='\n')std::cout<<"\\n";
        else if(c=='\r')std::cout<<"\\r";
        else if(c=='\t')std::cout<<"\\t";
        else if(c>=32&&c!=127)std::cout<<char(c);
        else std::cout<<"?";
    }
}
static void metadata(llama_model* model,const char* label){
    auto* v=llama_model_get_vocab(model);
    std::cout<<"rct_generation_metadata=yes model="<<label<<" vocab="<<llama_vocab_n_tokens(v)
        <<" bos="<<llama_vocab_bos(v)<<" eos="<<llama_vocab_eos(v)
        <<" eot="<<llama_vocab_eot(v)<<" add_bos="<<llama_vocab_get_add_bos(v)
        <<" add_eos="<<llama_vocab_get_add_eos(v);
    for(const char* key:{"general.name","general.architecture","tokenizer.ggml.model","tokenizer.ggml.pre"}){
        char value[512]{};
        int n=llama_model_meta_val_str(model,key,value,sizeof(value));
        if(n>=0&&n<int(sizeof(value))){std::cout<<" "<<key<<"=\"";escaped(value);std::cout<<"\"";}
    }
    std::cout<<'\n';
    const char* tmpl=llama_model_chat_template(model,nullptr);
    std::cout<<"rct_generation_template model="<<label<<" available="<<(tmpl?"yes":"no");
    if(tmpl){std::cout<<" length="<<std::strlen(tmpl)<<" text=";escaped(std::string(tmpl).substr(0,4096));}
    std::cout<<std::endl;
}
static void test(llama_model* model,Whole* native,const char* label,const std::string& prompt,
                 bool chat,float temp,unsigned limit,const char* condition){
    auto input=runnable::prompt_tokens(model,prompt,chat);
    require(input.size()+limit<=512&&input.size()<=128,"diagnostic context");
    auto ctx=context(model,nullptr);
    auto* vocab=llama_model_get_vocab(model);unsigned nv=llama_vocab_n_tokens(vocab);
    require(nv&&nv<1000000,"diagnostic vocabulary");
    std::unique_ptr<llama_sampler,decltype(&llama_sampler_free)> sampler(llama_sampler_chain_init(llama_sampler_chain_default_params()),llama_sampler_free);
    require(bool(sampler),"diagnostic sampler");
    if(temp==0)llama_sampler_chain_add(sampler.get(),llama_sampler_init_greedy());
    else{
        llama_sampler_chain_add(sampler.get(),llama_sampler_init_top_k(40));
        llama_sampler_chain_add(sampler.get(),llama_sampler_init_top_p(.95f,1));
        llama_sampler_chain_add(sampler.get(),llama_sampler_init_temp(temp));
        llama_sampler_chain_add(sampler.get(),llama_sampler_init_dist(42));
    }
    unsigned expected_pos=0,position_mismatches=0,identical_logits=0,greedy_mismatches=0;
    std::vector<float> previous;
    auto go=[&](std::vector<Token>& batch){
        if(native){
            auto before=native->requests;native->decode(ctx.get(),batch);
            require(native->requests-before==native->entries.size(),"diagnostic projection coverage");
            if(native->audit){for(auto& e:native->entries)require(e.seen==e.s.ops,"diagnostic audit coverage");native->audit=false;}
        }else decode_checked(ctx.get(),batch,nullptr);
        expected_pos+=unsigned(batch.size());
        auto memory=llama_get_memory(ctx.get());
        auto pos=memory?llama_memory_seq_pos_max(memory,0):-1;
        if(pos!=llama_pos(expected_pos-1)){
            ++position_mismatches;
            if(position_mismatches==1)std::cout<<"rct_generation_position_mismatch=yes model="<<label
                <<" condition="<<condition<<" expected="<<expected_pos-1<<" actual="<<pos<<std::endl;
        }
    };
    std::cout<<"rct_generation_input model="<<label<<" condition="<<condition
        <<" prompt_tokens="<<input.size()<<" ids=";
    for(unsigned i=0;i<input.size();++i)std::cout<<(i?",":"")<<input[i];
    std::cout<<'\n';
    go(input);std::vector<Token> ids;std::string text;bool eog=false;
    for(unsigned j=0;j<limit;++j){
        auto* logits=llama_get_logits_ith(ctx.get(),-1);require(logits,"diagnostic logits");
        for(unsigned k=0;k<nv;++k)require(std::isfinite(logits[k]),"diagnostic finite");
        // Check the actual selected token against the unmodified logits.
        // Compare exact consecutive logits to detect a stale output buffer.
        auto argmax=Token(std::max_element(logits,logits+nv)-logits);
        if(!previous.empty()&&std::equal(previous.begin(),previous.end(),logits))++identical_logits;
        previous.assign(logits,logits+nv);
        Token id=llama_sampler_sample(sampler.get(),ctx.get(),-1);
        require(id>=0&&unsigned(id)<nv,"diagnostic token");
        if(temp==0&&id!=argmax)++greedy_mismatches;
        if(j<8)std::cout<<"rct_generation_step model="<<label<<" condition="<<condition
            <<" step="<<j<<" pos="<<expected_pos-1<<" greedy_id="<<argmax<<" selected_id="<<id
            <<" max_logit="<<previous[unsigned(argmax)]<<" selected_logit="<<previous[unsigned(id)]<<'\n';
        if(llama_vocab_is_eog(vocab,id)){eog=true;break;}
        ids.push_back(id);
        std::vector<char> buf(256);
        int n=llama_token_to_piece(vocab,id,buf.data(),int(buf.size()),0,false);
        if(n<0){require(n>=-65536,"diagnostic piece extent");buf.resize(-n);n=llama_token_to_piece(vocab,id,buf.data(),int(buf.size()),0,false);}
        require(n>=0&&std::size_t(n)<=buf.size(),"diagnostic piece");
        text.append(buf.data(),n);
        if(j+1<limit){std::vector<Token> one{id};go(one);}
    }
    std::set<Token> unique(ids.begin(),ids.end());
    std::map<std::array<Token,3>,unsigned> trigrams;
    unsigned max_trigram=0;
    for(unsigned j=2;j<ids.size();++j)max_trigram=std::max(max_trigram,++trigrams[{ids[j-2],ids[j-1],ids[j]}]);
    std::cout<<"rct_generation_case=yes model="<<label<<" condition="<<condition<<" chat="<<chat<<" temperature="<<temp
        <<" tokens="<<ids.size()<<" unique_tokens="<<unique.size()<<" max_repeated_trigram="<<max_trigram
        <<" eog="<<(eog?"yes":"no")<<" text_bytes="<<text.size()
        <<" greedy_argmax_mismatches="<<greedy_mismatches<<" position_mismatches="<<position_mismatches
        <<" identical_consecutive_logits="<<identical_logits<<'\n';
    // Escape newlines/control bytes to preserve a single bounded log entry.
    std::cout<<"rct_generation_text model="<<label<<" condition="<<condition<<" text=";
    escaped(text);std::cout<<std::endl;
}
static void cases(llama_model* m,Whole* native,const char* label){
    metadata(m,label);
    const std::string prompt="Explain why trees need sunlight in two simple sentences.";
    test(m,native,label,prompt,false,0,32,"raw-greedy");
    bool chat=false;
    try{(void)runnable::prompt_tokens(m,prompt,true);chat=true;}
    catch(const std::exception& e){std::cout<<"rct_generation_chat_unavailable=yes model="<<label<<" reason="<<e.what()<<std::endl;}
    const std::string formatted=chat?prompt:"Question: Why do trees need sunlight?\nAnswer:";
    test(m,native,label,formatted,chat,0,64,"formatted-greedy");
    test(m,native,label,formatted,chat,.7f,64,"formatted-sampled");
    test(m,native,label,"The capital of France is",false,0,16,"completion-greedy");
    const std::string arithmetic=chat?"What is 7 plus 5? Answer with the number only.":"Question: What is 7 plus 5?\nAnswer:";
    test(m,native,label,arithmetic,chat,0,24,"arithmetic-greedy");
}
}
int main(int argc,char** argv)try{
    require(argc==3,"usage: rct-generation-check original-q8.gguf package-directory");
    SetConsoleOutputCP(CP_UTF8);
    llama_log_set([](ggml_log_level l,const char* s,void*){if(l==GGML_LOG_LEVEL_WARN||l==GGML_LOG_LEVEL_ERROR)std::fputs(s,stderr);},nullptr);
    llama_backend_init();struct Guard{~Guard(){llama_backend_free();}}guard;
    runnable::Package p(argv[2]);
    {auto m=open_model(argv[1]);generation_check::cases(m.get(),nullptr,"q8");}
    {auto base=p.base.string();auto m=open_model(base.c_str());generation_check::cases(m.get(),nullptr,"q4");}
    {runnable::Generator m(p);generation_check::cases(m.model.get(),m.native.get(),"hybrid");}
    std::cout<<"rct_generation_diagnosis_complete=yes profiles_unchanged=yes reencoded_matrices=0\n";
    return 0;
}catch(const std::exception& e){std::cerr<<"rct-generation-check: "<<e.what()<<'\n';return 1;}
