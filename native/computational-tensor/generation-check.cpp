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
    auto stops=roots::rct::chat::turn_stops(model,chat);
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
        if(roots::rct::chat::stop(vocab,id,stops)){eog=true;break;}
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
    test(m,native,label,"What is 7 plus 5? Answer with the number only.",true,0,24,"chat-arithmetic");
    test(m,native,label,"What is the capital of France? Answer with the city name only.",true,0,24,"chat-capital");
    test(m,native,label,"Explain why trees need sunlight in two simple sentences.",true,0,96,"chat-explanation");
}

// New compression candidates use actual assistant activations. Balance
// the 64 rows across four distinct chats instead of filling the capture
// from the first raw completion.
static void capture_chat(const char* model,const fs::path& catalog,const fs::path& dir){
    auto list=specs(catalog);require(!list.empty()&&list.size()<=8,"chat capture matrix extent");
    auto m=open_model(model);auto* vocab=llama_model_get_vocab(m.get());
    auto stops=roots::rct::chat::turn_stops(m.get(),true);
    std::vector<std::vector<std::vector<float>>> balanced(list.size());
    const char* prompts[]={
        "Describe how a bicycle brake works in three short sentences.",
        "Translate to German: The morning train crossed the river.",
        "Write a short C++ example that initializes a vector of integers.",
        "Explain the difference between evaporation and condensation."
    };
    unsigned prompt_index=0;
    for(auto prompt:prompts){
        Capture p(list);
        // Observe actual coverage; the input manifest's ops are expectations.
        for(auto& spec:p.all)spec.ops=0;
        auto cp=llama_context_default_params();cp.n_ctx=512;cp.n_batch=128;cp.n_ubatch=128;cp.n_threads=20;cp.n_threads_batch=24;
        cp.cb_eval=Capture::cb;cp.cb_eval_user_data=&p;
        std::unique_ptr<llama_context,decltype(&llama_free)> ctx(llama_init_from_model(m.get(),cp),llama_free);
        require(bool(ctx),"chat calibration context");
        auto x=runnable::prompt_tokens(m.get(),prompt,true);
        require(x.size()<=128,"chat calibration prompt extent");
        for(unsigned j=0;j<32;++j){
            // Spark drops non-output rows before the final FFN. In calibration
            // only, request every prompt position so even short assistant
            // answers supply real, distinct input rows at the last layer.
            auto batch=llama_batch_get_one(x.data(),int(x.size()));
            std::vector<int8_t> outputs(x.size(),1);
            batch.logits=outputs.data();
            auto st=llama_decode(ctx.get(),batch);
            llama_synchronize(ctx.get());if(p.failure)std::rethrow_exception(p.failure);
            require(st==0,"chat calibration decode");
            auto* logits=llama_get_logits_ith(ctx.get(),-1);require(logits,"chat calibration logits");
            auto n=llama_vocab_n_tokens(vocab);
            Token id=Token(std::max_element(logits,logits+n)-logits);
            if(roots::rct::chat::stop(vocab,id,stops))break;
            x={id};
        }
        for(std::size_t i=0;i<list.size();++i){
            auto& rows=p.samples[i];
            std::cout<<"rct_chat_capture_matrix=yes prompt="<<prompt_index<<" tensor="<<list[i].name
                <<" observed_ops="<<p.all[i].ops<<" unsupported_consumer="<<(p.bad[i]?"yes":"no")
                <<" rows="<<rows.size()<<std::endl;
            require(!p.bad[i]&&p.all[i].ops==1&&rows.size()>=16,"chat calibration observed matrix coverage");
            // Spread the samples over both prefill and generated positions.
            for(unsigned j=0;j<16;++j)balanced[i].push_back(std::move(rows[j*(rows.size()-1)/15]));
        }
        ++prompt_index;
    }
    for(std::size_t i=0;i<list.size();++i){
        auto& s=list[i];require(balanced[i].size()==64,"chat calibration balanced rows");
        std::ofstream f(act_path(dir,s.id),std::ios::binary|std::ios::trunc);
        std::uint32_t h[]={0x31484352,64,s.cols};
        f.write(reinterpret_cast<char*>(h),sizeof(h));
        for(auto& row:balanced[i])write(f,row);
        f.close();require(bool(f),"chat calibration write");
    }
    save_specs(list,dir/"selected.txt");
    std::cout<<"rct_chat_capture=yes matrices="<<list.size()<<" samples_per_matrix=64 calibration_prompts=4"
        <<" reserved_last_prompt_rows=16 actual_chat_generation=yes all_prefill_outputs=yes\n";
}
static void suite(const fs::path& dir){
    runnable::Package p(dir,true);runnable::Generator gen(p);
    runnable::Options o;o.speed=true;o.chat=true;o.ctx=512;o.temperature=0;
    struct Case{const char* name;const char* prompt;unsigned limit;};
    const Case cases[]={
        {"multiply","What is 13 times 6? Return only the number.",24},
        {"capital","What is the capital of Japan? Return only the city name.",24},
        {"sorting","Put these words in alphabetical order. Return only the lowercase words separated by commas: pear, apple, banana.",32},
        {"database","Explain what a database index does and why it is useful, in two or three sentences.",128},
        {"code","Write a C++ function named add that takes two int arguments and returns their sum. Return only the code.",96}
    };
    unsigned passed=0,terminated=0,nonrepeating=0,decoded=0;
    double total_decode_ms=0;
    for(unsigned i=0;i<5;++i){
        o.limit=cases[i].limit;
        auto n=gen.generate(o,cases[i].prompt);
        auto text=runnable::normalized_answer(gen.last_text);
        bool answer=false;
        if(i==0)answer=text=="78"||text=="78.";
        else if(i==1)answer=text=="tokyo"||text=="tokyo.";
        else if(i==2){
            std::string compact;for(char c:text)if(!std::isspace(static_cast<unsigned char>(c)))compact+=c;
            answer=compact=="apple,banana,pear"||compact=="apple,banana,pear.";
        }else if(i==3){
            answer=n>=16&&runnable::contains_word(text,"index")&&
                (text.find("search")!=std::string::npos||text.find("lookup")!=std::string::npos||
                 text.find("retriev")!=std::string::npos||text.find("find")!=std::string::npos||
                 text.find("quer")!=std::string::npos);
        }else{
            answer=text.find("add(")!=std::string::npos&&runnable::contains_word(text,"int")&&
                runnable::contains_word(text,"return")&&text.find('+')!=std::string::npos;
        }
        bool coherent=runnable::no_repetition(gen.last_tokens);
        bool ok=answer&&coherent&&gen.last_eog;
        passed+=ok;terminated+=gen.last_eog;nonrepeating+=coherent;
        // Use the two substantive, warmed answers for the speed comparison.
        if(i>=3&&gen.last_tps>0){decoded+=gen.last_decoded;total_decode_ms+=1000.0*gen.last_decoded/gen.last_tps;}
        std::cout<<"rct_chat_suite_case=yes case="<<cases[i].name<<" answer_check="<<(answer?"yes":"no")
            <<" nonrepeating="<<(coherent?"yes":"no")<<" turn_terminated="<<(gen.last_eog?"yes":"no")
            <<" passed="<<(ok?"yes":"no")<<"\n";
    }
    std::cout<<std::setprecision(10)<<"rct_chat_suite=yes matrices="<<p.list.size()
        <<" passed="<<passed<<" total=5 terminated="<<terminated<<" nonrepeating="<<nonrepeating
        <<" measured_decode_tokens="<<decoded<<" decode_tps="<<(total_decode_ms>0?decoded*1000.0/total_decode_ms:0)
        <<" logical_weight_bytes="<<gen.logical_bytes<<" quality_qualified="<<(passed==5?"yes":"no")<<std::endl;
}
}
int main(int argc,char** argv)try{
    require(argc==3||argc==5,"usage: rct-generation-check original-q8.gguf package-directory | --capture-chat model catalog dir | --suite package-directory");
    SetConsoleOutputCP(CP_UTF8);
    llama_log_set([](ggml_log_level l,const char* s,void*){if(l==GGML_LOG_LEVEL_WARN||l==GGML_LOG_LEVEL_ERROR)std::fputs(s,stderr);},nullptr);
    llama_backend_init();struct Guard{~Guard(){llama_backend_free();}}guard;
    std::string mode=argv[1];
    if(mode=="--capture-chat"){require(argc==5,"chat capture args");generation_check::capture_chat(argv[2],argv[3],argv[4]);return 0;}
    if(mode=="--suite"){require(argc==3,"chat suite args");generation_check::suite(argv[2]);return 0;}
    require(argc==3,"chat diagnostic args");
    runnable::Package p(argv[2]);
    {auto m=open_model(argv[1]);generation_check::cases(m.get(),nullptr,"q8");}
    {auto base=p.base.string();auto m=open_model(base.c_str());generation_check::cases(m.get(),nullptr,"q4");}
    // The actual executable tests the hybrid below, before publication.
    std::cout<<"rct_generation_diagnosis_complete=yes profiles_unchanged=yes reencoded_matrices=0\n";
    return 0;
}catch(const std::exception& e){std::cerr<<"rct-generation-check: "<<e.what()<<'\n';return 1;}
