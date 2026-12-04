#pragma once
#include "linguistics.hpp"
#include "creative.hpp"

namespace roots::expression {
inline std::vector<std::string> fields(std::string_view line){
    std::vector<std::string> out;
    for(;;){
        auto i=line.find('\t');auto f=line.substr(0,i);
        if(f.size()>512||f.find_first_of("\r\n\0",0,3)!=std::string_view::npos||out.size()>=32)
            throw std::invalid_argument("invalid field");
        out.emplace_back(f);
        if(i==std::string_view::npos)return out;
        line.remove_prefix(i+1);
    }
}
inline int integer(std::string_view s,int lo,int hi){
    int v=0;auto p=std::from_chars(s.data(),s.data()+s.size(),v);
    if(p.ec!=std::errc{}||p.ptr!=s.data()+s.size()||v<lo||v>hi)throw std::invalid_argument("integer out of range");
    return v;
}
inline void valid_field(std::string_view s){
    if(s.size()>512||s.find_first_of("\r\n\t\0",0,4)!=std::string_view::npos)throw std::invalid_argument("invalid field");
}
struct Resources{
    LexicalResources lex;
    std::shared_ptr<const Pronunciations> pronunciation;
};
// Versioned local resource pack. Links can refer only to lexemes in the pack.
// This importer is intended for trusted locally provisioned resource files.
inline LexicalResources read_lexicon(std::istream& in){
    std::string line;
    if(!std::getline(in,line))throw std::invalid_argument("missing lexicon header");
    if(!line.empty()&&line.back()=='\r')line.pop_back();
    auto h=fields(line);
    if(h.size()!=2||h[0]!="RXL1")throw std::invalid_argument("invalid lexicon header");
    auto lex=std::make_shared<Lexicon>(h[1]);std::vector<Link> links;
    for(std::size_t n=0;std::getline(in,line);++n){
        if(n>=1000000||line.size()>4096)throw std::invalid_argument("lexicon input limit");
        if(!line.empty()&&line.back()=='\r')line.pop_back();
        if(line.empty()||line[0]=='#')continue;
        auto f=fields(line);
        if(f[0]=="lexeme"&&f.size()==10){
            if(f[3]!="n"&&f[3]!="v"&&f[3]!="a"&&f[3]!="r")throw std::invalid_argument("invalid part of speech");
            lex->add({f[1],f[2],f[3],f[4],f[5],f[6],f[7],integer(f[8],-1000,1000),integer(f[9],0,1000)});
        }else if(f[0]=="link"&&f.size()==4)links.push_back({f[1],f[2],f[3]});
        else throw std::invalid_argument("invalid lexicon record");
    }
    for(auto& l:links)lex->link(std::move(l));
    return lex;
}
// Portable data-only prefix tree: seq/branch N, join separator, beam width N,
// and allowlisted leaves. No callback, filesystem, executable or network name.
struct Recipe {
    std::string op;
    std::vector<std::string> args;
    std::vector<Recipe> children;
};
inline std::size_t child_count(const Recipe& r){
    if(r.op=="seq"||r.op=="branch"){
        if(r.args.size()!=1)throw std::invalid_argument("invalid composition");
        return static_cast<std::size_t>(integer(r.args[0],1,16));
    }
    if(r.op=="join"){
        if(r.args.size()!=1)throw std::invalid_argument("invalid join");
        return 2;
    }
    if(r.op=="beam"){
        if(r.args.size()!=2)throw std::invalid_argument("invalid beam");
        (void)integer(r.args[0],1,64);
        return static_cast<std::size_t>(integer(r.args[1],1,16));
    }
    if(r.op=="identity"||r.op=="invert"||r.op=="realize"||r.op=="unique"||r.op=="literal_only"){
        if(!r.args.empty())throw std::invalid_argument("unexpected arguments");
    }else if(r.op=="roots"){
        if(!r.args.empty())throw std::invalid_argument("unexpected root extraction arguments");
    }else if(r.op=="grow"){
        if(r.args.size()!=4||(r.args[0]!="subject"&&r.args[0]!="verb"&&r.args[0]!="object")||
            (r.args[1]!="image"&&r.args[1]!="synonym"&&r.args[1]!="associated")||
            (r.args[0]=="verb"&&r.args[1]=="image"))throw std::invalid_argument("invalid creative growth");
        (void)integer(r.args[2],1,6);(void)integer(r.args[3],0,1000000);
    }else if(r.op=="express"){
        if(r.args.size()!=2||(r.args[0]!="metaphor"&&r.args[0]!="personification"&&
            r.args[0]!="contrast"&&r.args[0]!="aphorism"&&r.args[0]!="wit"))throw std::invalid_argument("invalid creative expression");
        (void)integer(r.args[1],0,1000000);
    }else if(r.op=="associate"){
        if(r.args.size()!=3||!is_role(r.args[0])||r.args[1].empty())throw std::invalid_argument("invalid association");
        (void)integer(r.args[2],1,16);
    }else if(r.op=="blend"){
        if(r.args.size()!=2||r.args[0].empty())throw std::invalid_argument("invalid blend");
        (void)integer(r.args[1],1,16);
    }else if(r.op=="det"){
        if(r.args.size()!=2||(r.args[0]!="agent"&&r.args[0]!="patient")||
            (r.args[1]!="none"&&r.args[1]!="the"&&r.args[1]!="a"&&r.args[1]!="an"))
            throw std::invalid_argument("invalid determiner");
    }else if(r.op=="assess"){
        if(r.args.empty()||r.args.size()>12)throw std::invalid_argument("invalid assessment");
    }else if(r.op=="explore"){
        if(r.args.size()!=2)throw std::invalid_argument("invalid exploration");
        (void)integer(r.args[0],1,32);(void)integer(r.args[1],0,1000000);
    }else if(r.op=="best"){
        if(r.args.size()!=1)throw std::invalid_argument("invalid selection");
        (void)integer(r.args[0],1,64);
    }else throw std::invalid_argument("unknown expression operation");
    return 0;
}
inline Recipe parse_recipe(std::string_view input){
    if(input.size()>32768||!input.starts_with("RXR1\n"))throw std::invalid_argument("invalid recipe header");
    input.remove_prefix(5);std::size_t nodes=0;
    std::function<Recipe(unsigned)> next=[&](unsigned depth){
        if(input.empty()||depth>10||++nodes>96)throw std::invalid_argument("recipe structure limit");
        auto end=input.find('\n');auto line=input.substr(0,end);
        if(end==std::string_view::npos)input={};else input.remove_prefix(end+1);
        auto f=fields(line);
        Recipe r{f.front(),{f.begin()+1,f.end()},{}};
        auto n=child_count(r);for(std::size_t i=0;i<n;++i)r.children.push_back(next(depth+1));
        return r;
    };
    auto root=next(0);
    if(!input.empty())throw std::invalid_argument("trailing recipe data");
    return root;
}
inline std::string write_recipe(const Recipe& root){
    std::string out="RXR1\n";std::size_t nodes=0;
    std::function<void(const Recipe&,unsigned)> next=[&](const Recipe& r,unsigned depth){
        if(depth>10||++nodes>96||r.args.size()>31||child_count(r)!=r.children.size())
            throw std::invalid_argument("recipe structure limit");
        valid_field(r.op);out+=r.op;
        for(const auto& a:r.args){valid_field(a);out+='\t';out+=a;}
        out+='\n';
        if(out.size()>32768)throw std::invalid_argument("recipe size limit");
        for(const auto& c:r.children)next(c,depth+1);
    };
    next(root,0);return out;
}
inline EventFrame parse_frame(std::string_view input){
    if(input.size()>4096)throw std::invalid_argument("frame size limit");
    auto f=fields(input);
    if(f.size()!=7||f[0]!="RXF1"||f[1].empty()||f[2].empty()||f[3].empty()||
        (f[4]!="present"&&f[4]!="past")||
        (f[5]!="singular"&&f[5]!="plural")||(f[6]!="singular"&&f[6]!="plural"))
        throw std::invalid_argument("invalid event frame");
    return {f[1],f[2],f[3],f[4],f[5],f[6]};
}
inline std::string write_frame(const EventFrame& f){
    for(const auto* v:{&f.agent,&f.action,&f.patient,&f.tense,&f.agent_number,&f.patient_number})valid_field(*v);
    auto out="RXF1\t"+f.agent+"\t"+f.action+"\t"+f.patient+"\t"+f.tense+"\t"+f.agent_number+"\t"+f.patient_number;
    (void)parse_frame(out);return out;
}
// Aggregate frame-level metrics over the actual leaf fragments, not the stale seed.
inline Metric per_fragment(Metric measure){
    return [measure=std::move(measure)](const Candidate& c){
        int sum=0,count=0;
        std::function<void(const std::string&,unsigned)> visit=[&](const std::string& prefix,unsigned depth){
            if(depth>10)throw std::invalid_argument("fragment nesting limit");
            if(field(c,prefix+"composite")=="true"){
                visit(prefix+"left.",depth+1);visit(prefix+"right.",depth+1);return;
            }
            Candidate leaf;
            for(const auto& key:{"agent","action","patient","source.agent","source.action","source.patient"})
                leaf.slots[key]=field(c,prefix+key);
            sum+=measure(leaf);++count;
        };
        visit("",0);return sum/count;
    };
}
// Penalize repeated adjacent two-word phrases without requiring a language model.
inline int bigram_variety(const Candidate& c){
    const auto w=words(c.text);if(w.size()<2)return w.empty()?0:1000;
    std::set<std::pair<std::string,std::string>> unique;
    for(std::size_t i=1;i<w.size();++i)unique.emplace(w[i-1],w[i]);
    return static_cast<int>(1000ULL*unique.size()/(w.size()-1));
}
inline Metric recipe_metric(const Resources& r,const std::string& id){
    if(id=="bigrams")return bigram_variety;
    if(id=="creative_novelty")return creative_novelty;
    if(id=="root_echo")return creative_echo;
    if(id=="creative_sound")return [p=r.pronunciation](const Candidate& c){return creative_sound(c,p.get());};
    if(id=="anchors")return per_fragment(frame_anchors(r.lex));
    if(id=="imagery")return per_fragment(imagery_score(r.lex));
    if(id=="variety")return lexical_diversity;
    if(id=="adjacent")return adjacent_variety;
    if(id.starts_with("emotion:"))return per_fragment(emotional_target(r.lex,integer(id.substr(8),-1000,1000)));
    if(id.starts_with("length:"))return target_words(static_cast<std::size_t>(integer(id.substr(7),1,512)));
    if(id.starts_with("rhyme:")||id.starts_with("meter:")||id=="alliteration"){
        if(!r.pronunciation)throw std::invalid_argument("pronunciation resource missing");
        auto p=r.pronunciation;
        if(id.starts_with("rhyme:")){
            auto tail=p->tail.find(id.substr(6));if(tail==p->tail.end())throw std::invalid_argument("unknown rhyme word");
            return [p,expected=tail->second](const Candidate& c){
                auto w=words(c.text);if(w.empty())return 0;
                auto i=p->tail.find(w.back());return i!=p->tail.end()&&i->second==expected?1000:0;
            };
        }
        if(id=="alliteration")return [p](const Candidate& c){
            auto w=words(c.text);if(w.size()<2)return 0;std::size_t hits=0;
            for(std::size_t i=1;i<w.size();++i){
                auto a=p->initial.find(w[i-1]),b=p->initial.find(w[i]);
                if(a!=p->initial.end()&&b!=p->initial.end()&&a->second==b->second)++hits;
            }
            return static_cast<int>(1000ULL*hits/(w.size()-1));
        };
        auto pattern=id.substr(6);
        if(pattern.empty()||pattern.size()>256||pattern.find_first_not_of("01")!=std::string::npos)
            throw std::invalid_argument("invalid stress pattern");
        return [p,pattern](const Candidate& c){
            Slots subset;
            for(const auto& w:words(c.text)){
                auto i=p->stress.find(w);if(i==p->stress.end())return 0;
                subset.emplace(*i);
            }
            return meter(pattern,std::move(subset))(c);
        };
    }
    throw std::invalid_argument("unknown assessment metric");
}
inline std::vector<WeightedMetric> recipe_profile(const Resources& r,const Recipe& node){
    std::vector<WeightedMetric> out;
    for(const auto& arg:node.args){
        auto i=arg.rfind('=');if(i==std::string::npos||i==0)throw std::invalid_argument("invalid metric weight");
        auto id=arg.substr(0,i);out.push_back({id,integer(arg.substr(i+1),0,1000),recipe_metric(r,id)});
    }
    return out;
}
struct CompiledRecipe{
    std::string op;
    std::vector<std::string> args;
    std::vector<CompiledRecipe> children;
    Operation leaf;
};
inline CompiledRecipe compile_recipe(const Resources& r,const Recipe& root){
    // Validate even unreachable branches and manually constructed recipes.
    (void)write_recipe(root);
    if(!r.lex)throw std::invalid_argument("missing lexicon");
    std::function<CompiledRecipe(const Recipe&)> compile=[&](const Recipe& n){
        CompiledRecipe c{n.op,n.args,{},{}};
        for(const auto& child:n.children)c.children.push_back(compile(child));
        if(n.op=="identity")c.leaf=identity();
        else if(n.op=="roots")c.leaf=extract_creative_roots(r.lex);
        else if(n.op=="grow")c.leaf=grow_creative_root(r.lex,n.args[0],n.args[1],
            static_cast<std::size_t>(integer(n.args[2],1,6)),static_cast<unsigned>(integer(n.args[3],0,1000000)));
        else if(n.op=="express")c.leaf=express_creative_root(n.args[0],static_cast<unsigned>(integer(n.args[1],0,1000000)));
        else if(n.op=="invert")c.leaf=invert_roles();
        else if(n.op=="realize")c.leaf=realize_event(r.lex);
        else if(n.op=="unique")c.leaf=unique_text();
        else if(n.op=="literal_only")c.leaf=filter([](const Candidate& x){return field(x,"figurative")!="true";});
        else if(n.op=="associate")c.leaf=associate(r.lex,n.args[0],n.args[1],static_cast<std::size_t>(integer(n.args[2],1,16)));
        else if(n.op=="blend")c.leaf=conceptual_blend(r.lex,n.args[0],static_cast<std::size_t>(integer(n.args[1],1,16)));
        else if(n.op=="det")c.leaf=fill(n.args[0]+".det",{n.args[1]});
        else if(n.op=="assess")c.leaf=assess(recipe_profile(r,n));
        else if(n.op=="best")c.leaf=select_best(static_cast<std::size_t>(integer(n.args[0],1,64)));
        else if(n.op=="explore"){
            auto width=static_cast<std::size_t>(integer(n.args[0],1,32));
            auto page=static_cast<std::size_t>(integer(n.args[1],0,1000000));
            c.leaf=[width,page](Batch in,State& state){
                // Rank the entire generated pool first. A serializable page
                // then selects distinct candidates rather than resampling.
                auto ranked=select_best(in.size())(std::move(in),state);
                if(ranked.empty())return ranked;
                const auto n=ranked.size();
                const auto pages=(n+width-1)/width;
                const auto start=(page%pages)*width;
                Batch out;
                for(std::size_t i=start;i<std::min(start+width,n);++i)
                    if(!state.append(out,std::move(ranked[i])))break;
                return out;
            };
        }
        return c;
    };
    return compile(root);
}
struct RecipeLimits{
    Limits output{64,2048};
    std::size_t work=20000;
};
struct RecipeResult{
    Result result;
    std::size_t work_used;
    std::string resource_version;
};
struct Execution{
    State state;
    std::size_t remaining, used=0;
    void charge(std::size_t n){
        if(n>remaining)throw std::runtime_error("expression work budget exhausted");
        remaining-=n;used+=n;
    }
    Batch evaluate(const CompiledRecipe& node,Batch in){
        charge(1+in.size());
        auto& s=state;
        if(in.empty())return {};
        if(node.leaf){
            // Event transforms belong before fragment combination.
            if(node.op=="associate"||node.op=="blend"||node.op=="invert"||node.op=="det"||node.op=="realize")
                for(const auto& c:in)if(field(c,"composite")=="true")throw std::invalid_argument("transform fragments before joining");
            // Conservative charge for bounded leaf expansion and scoring.
            charge(in.size()*(1+node.args.size())*17);
            return s.bound(node.leaf(std::move(in),s));
        }
        if(node.op=="seq"){
            for(const auto& child:node.children)in=evaluate(child,std::move(in));
            return in;
        }
        if(node.op=="branch"){
            Batch out;
            for(const auto& child:node.children){
                auto b=evaluate(child,in);
                for(auto& c:b)if(!s.append(out,std::move(c)))return out;
            }
            return out;
        }
        if(node.op=="join"){
            Operation left=[&](Batch b,State&){return evaluate(node.children[0],std::move(b));};
            Operation right=[&](Batch b,State&){return evaluate(node.children[1],std::move(b));};
            // Each join call checks the shared work budget; bound intermediate batches.
            auto out=join(std::move(left),std::move(right),node.args[0])(std::move(in),s);
            for(auto& c:out){
                c.slots["composite"]="true";
                if(field(c,"left.figurative")=="true"||field(c,"right.figurative")=="true")c.slots["figurative"]="true";
            }
            return out;
        }
        if(node.op=="beam"){
            const auto width=std::min(s.limits.candidates,static_cast<std::size_t>(integer(node.args[0],1,64)));
            for(const auto& stage:node.children){
                Batch best;
                // Rank each parent's children before merging them into the bounded global beam.
                for(const auto& seed:in){
                    auto expanded=evaluate(stage,{seed});
                    for(auto& c:expanded){
                        charge(1);
                        if(!c.score)throw std::invalid_argument("beam stage requires scored candidates");
                        best.push_back(std::move(c));
                    }
                    std::stable_sort(best.begin(),best.end(),[](const Candidate& a,const Candidate& b){return *a.score>*b.score;});
                    // Identical semantic slots and surface text are redundant search states.
                    std::set<std::pair<Slots,std::string>> seen;
                    std::erase_if(best,[&](const Candidate& c){return !seen.emplace(c.slots,c.text).second;});
                    if(best.size()>width)best.resize(width);
                }
                in=std::move(best);
            }
            return in;
        }
        throw std::logic_error("uncompiled recipe node");
    }
};
struct UnknownFrameRole : std::invalid_argument {
    int status;
    explicit UnknownFrameRole(int code):std::invalid_argument("unknown frame concept"),status(code){}
};
inline RecipeResult execute_recipe(const Resources& resources,const Recipe& recipe,const EventFrame& frame,RecipeLimits limits={}){
    if(!resources.lex||!limits.output.candidates||limits.output.candidates>64||
        !limits.output.text_bytes||limits.output.text_bytes>8192||!limits.work||limits.work>100000)
        throw std::invalid_argument("invalid recipe limits");
    (void)write_frame(frame);
    EventFrame resolved=frame;
    auto resolve=[&](const std::string& word,const std::string& pos,int status){
        auto* e=resources.lex->resolve(word,pos);
        if(!e)throw UnknownFrameRole(status);
        return e->id;
    };
    resolved.agent=resolve(frame.agent,"n",4);
    resolved.action=resolve(frame.action,"v",5);
    resolved.patient=resolve(frame.patient,"n",6);
    auto compiled=compile_recipe(resources,recipe);
    Execution exec{{limits.output},limits.work};
    auto out=exec.evaluate(compiled,{resolved.candidate()});
    return {{std::move(out),exec.state.truncated,exec.state.oversized},exec.used,resources.lex->version};
}
// Text input may be assessed directly or grown into creative lexical roots.
// Frame-only operations remain forbidden; root extraction is a lexical
// hypothesis and does not pretend to be a complete semantic parser.
inline void validate_text_recipe(const Recipe& node){
    if(node.op=="assess"){
        for(const auto& arg:node.args){
            auto i=arg.rfind('=');
            auto id=arg.substr(0,i);
            if(id=="anchors"||id=="imagery"||id.starts_with("emotion:"))
                throw std::invalid_argument("semantic metric requires a frame");
        }
    }else if(node.op!="seq"&&node.op!="branch"&&node.op!="identity"&&node.op!="unique"&&node.op!="best"&&
             node.op!="roots"&&node.op!="grow"&&node.op!="express")
        throw std::invalid_argument("operation requires a frame");
    for(const auto& child:node.children)validate_text_recipe(child);
}
inline RecipeResult execute_text_recipe(const Resources& resources,const Recipe& recipe,std::string_view text,RecipeLimits limits={}){
    if(!resources.lex||!limits.output.candidates||limits.output.candidates>64||
        !limits.output.text_bytes||limits.output.text_bytes>8192||!limits.work||limits.work>100000||
        text.empty()||text.size()>limits.output.text_bytes||text.find('\0')!=std::string_view::npos)
        throw std::invalid_argument("invalid text analysis");
    (void)write_recipe(recipe);validate_text_recipe(recipe);
    auto compiled=compile_recipe(resources,recipe);
    Candidate c;c.text=std::string(text);c.trace.push_back("text_input");
    Execution exec{{limits.output},limits.work};
    auto out=exec.evaluate(compiled,{std::move(c)});
    return {{std::move(out),exec.state.truncated,exec.state.oversized},exec.used,resources.lex->version};
}
// An explicit pairwise preference update. This is a small deterministic
// learning primitive for Honey; it does not infer taste from unlabelled text.
class PreferenceProfile{
    std::map<std::string,int> weights_;
public:
    explicit PreferenceProfile(std::map<std::string,int> weights):weights_(std::move(weights)){
        if(weights_.empty()||weights_.size()>12)throw std::invalid_argument("invalid preference profile");
        for(const auto& [id,w]:weights_){valid_field(id);if(id.empty()||w<1||w>1000)throw std::invalid_argument("invalid preference weight");}
    }
    void prefer(const Candidate& liked,const Candidate& rejected,int step=1){
        if(step<1||step>50)throw std::invalid_argument("invalid learning rate");
        for(const auto& [id,w]:weights_){
            (void)w;
            auto a=liked.metrics.find(id),b=rejected.metrics.find(id);
            if(a==liked.metrics.end()||b==rejected.metrics.end()||a->second<0||a->second>1000||b->second<0||b->second>1000)
                throw std::invalid_argument("missing comparable metrics");
        }
        for(auto& [id,w]:weights_){
            int delta=liked.metrics.at(id)-rejected.metrics.at(id);
            w=std::clamp(w+(delta>0?step:delta<0?-step:0),1,1000);
        }
    }
    const std::map<std::string,int>& weights()const{return weights_;}
    Recipe assessment()const{
        Recipe r{"assess",{},{}};
        for(const auto& [id,w]:weights_)r.args.push_back(id+"="+std::to_string(w));
        return r;
    }
};
} // namespace roots::expression
