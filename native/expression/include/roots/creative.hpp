#pragma once
#include "linguistics.hpp"

namespace roots::expression {
// Creative roots are lexical hypotheses, not a dependency parse. Keep the
// source concepts separate from every derived concept and from surface text.
inline bool root_stop(const std::string& w){
    static const std::set<std::string> stop={"a","an","the","i","me","my","mine","we","us","our","ours","you","your","yours","he","she","it","they","them","his","her","their","this","that","these","those","who","what","which","when","where","why","how","and","or","but","not","no","of","to","in","on","at","for","from","with","by","as","if","then","than","so","too","very","just","really","only","all","some","any","more","most","there","here","do","does","did","can","could","will","would","shall","should","may","might","must","am","is","are","was","were","be","been","being","have","has","had","http","https","www","com","rt","s","t"};
    return w.size()<2||stop.contains(w);
}
inline bool simple_word(const std::string& w){
    return w.size()>=2&&w.size()<=30&&std::all_of(w.begin(),w.end(),[](unsigned char c){return c>='a'&&c<='z';});
}
inline const Lexeme* surface_root(const Lexicon& lex,const std::string& word,const std::string& pos){
    // Consult explicit inflections before accepting a coincidentally valid
    // shorter stem. Candidate forms must match the observed surface form.
    if(auto* e=lex.resolve(word,pos))return e;
    std::vector<std::string> stems;
    auto strip=[&](std::size_t n){return word.substr(0,word.size()-n);};
    if(word.size()>3&&word.ends_with("ies"))stems.push_back(strip(3)+"y");
    if(word.size()>3&&word.ends_with("es"))stems.push_back(strip(2));
    if(word.size()>2&&word.ends_with("s"))stems.push_back(strip(1));
    if(pos=="v"){
        if(word.size()>3&&word.ends_with("ied"))stems.push_back(strip(3)+"y");
        if(word.size()>3&&word.ends_with("ed")){stems.push_back(strip(1));stems.push_back(strip(2));}
        if(word.size()>4&&word.ends_with("ing")){
            auto stem=strip(3);stems.push_back(stem);stems.push_back(stem+"e");
            if(stem.size()>2&&stem.back()==stem[stem.size()-2])stems.push_back(stem.substr(0,stem.size()-1));
        }
        static const std::map<std::string,std::string> irregular={{"went","go"},{"came","come"},{"saw","see"},{"made","make"},{"took","take"},{"felt","feel"},{"found","find"},{"thought","think"},{"said","say"},{"hid","hide"},{"held","hold"},{"wrote","write"},{"ran","run"},{"brought","bring"},{"spoke","speak"},{"knew","know"},{"gave","give"},{"lost","lose"},{"stood","stand"},{"left","leave"},{"fell","fall"},{"rose","rise"},{"sang","sing"},{"swam","swim"},{"broke","break"},{"ate","eat"},{"drank","drink"},{"forgot","forget"},{"chose","choose"}};
        if(auto i=irregular.find(word);i!=irregular.end())stems.insert(stems.begin(),i->second);
    }else{
        static const std::map<std::string,std::string> irregular={{"children","child"},{"men","man"},{"women","woman"},{"people","person"},{"feet","foot"},{"teeth","tooth"},{"mice","mouse"},{"geese","goose"},{"leaves","leaf"}};
        if(auto i=irregular.find(word);i!=irregular.end())stems.insert(stems.begin(),i->second);
    }
    for(const auto& stem:stems)if(auto* e=lex.resolve(stem,pos)){
        if(pos=="n"&&e->plural==word)return e;
        if(pos=="v"&&(e->third==word||e->past==word||word.ends_with("ing")))return e;
    }
    return nullptr;
}
inline Operation extract_creative_roots(LexicalResources lex){
    if(!lex)throw std::invalid_argument("missing lexical resources");
    return [lex=std::move(lex)](Batch in,State& state){
        Batch out;
        for(const auto& seed:in){
            const auto source=seed.text;
            auto tokens=words(source);
            if(tokens.size()>96)tokens.resize(96);
            std::vector<const Lexeme*> nouns(tokens.size(),nullptr),verbs(tokens.size(),nullptr);
            for(std::size_t i=0;i<tokens.size();++i){
                if(root_stop(tokens[i])||!simple_word(tokens[i]))continue;
                nouns[i]=surface_root(*lex,tokens[i],"n");verbs[i]=surface_root(*lex,tokens[i],"v");
            }
            int best=-1;std::size_t vi=0,ni=0,oi=0;bool has_object=false,theme=false;
            for(std::size_t v=0;v<tokens.size();++v){
                if(!verbs[v])continue;
                // An article directly before a token is strong noun evidence.
                if(v&& (tokens[v-1]=="a"||tokens[v-1]=="an"||tokens[v-1]=="the"))continue;
                std::size_t before=tokens.size(),after=tokens.size();
                for(std::size_t n=v;n>0;--n)if(nouns[n-1]){before=n-1;break;}
                for(std::size_t n=v+1;n<tokens.size();++n)if(nouns[n]){after=n;break;}
                if(before==tokens.size()&&after==tokens.size())continue;
                const auto noun=before!=tokens.size()?before:after;
                int score=10+(before!=tokens.size()?8:0)+(after!=tokens.size()?5:0);
                if(tokens[v]!=verbs[v]->lemma)score+=6;
                if(!nouns[v])score+=3;
                if(v&& (tokens[v-1]=="to"||tokens[v-1]=="can"||tokens[v-1]=="will"||tokens[v-1]=="would"))score+=5;
                if(v&& (tokens[v-1]=="i"||tokens[v-1]=="we"||tokens[v-1]=="you"||tokens[v-1]=="they"))score+=5;
                score-=static_cast<int>(std::min<std::size_t>(8,noun>v?noun-v:v-noun));
                if(score>best){best=score;vi=v;ni=noun;oi=after;theme=before==tokens.size();has_object=after<tokens.size()&&after!=noun;}
            }
            if(best<0)continue;
            Candidate c;
            c.slots={{"root.subject",nouns[ni]->lemma},{"root.subject.id",nouns[ni]->id},
                {"root.verb",verbs[vi]->lemma},{"root.verb.id",verbs[vi]->id},
                {"root.subject_role",theme?"theme":"subject-hypothesis"},
                {"root.source",source},{"figurative","true"}};
            if(has_object){c.slots["root.object"]=nouns[oi]->lemma;c.slots["root.object.id"]=nouns[oi]->id;}
            c.trace.push_back("extract_creative_roots:lexical-hypothesis");
            if(!state.append(out,std::move(c)))break;
        }
        return out;
    };
}
inline std::uint64_t root_hash(const std::string& text){
    std::uint64_t h=14695981039346656037ULL;
    for(unsigned char c:text){h^=c;h*=1099511628211ULL;}
    return h;
}
inline bool rooted(const Candidate& c){return !field(c,"root.subject.id").empty()&&!field(c,"root.verb.id").empty();}
inline std::string cap_first(std::string s){if(!s.empty()&&s[0]>='a'&&s[0]<='z')s[0]=static_cast<char>(s[0]-'a'+'A');return s;}
inline std::string indefinite(const std::string& word){return std::string(!word.empty()&&std::string("aeiou").find(word.front())!=std::string::npos?"an ":"a ")+word;}
// A separately composable growth operation. "image" crosses into a small
// explicitly authored imagery palette; "associated"/"synonym" traverse
// real lexical edges. Image choices are not asserted to be WordNet links.
inline Operation grow_creative_root(LexicalResources lex,std::string role,std::string relation,std::size_t count,unsigned variation){
    if(!lex||(role!="subject"&&role!="verb"&&role!="object")||
        (relation!="image"&&relation!="associated"&&relation!="synonym")||!count||count>6||
        (relation=="image"&&role=="verb"))throw std::invalid_argument("invalid creative growth");
    return [lex=std::move(lex),role=std::move(role),relation=std::move(relation),count,variation](Batch in,State& state){
        Batch out;
        static const std::vector<std::string> motifs={"lantern","compass","clock","seed","mirror","anchor","bridge","door","candle","kite","river","bell","window","thread","shell","key","map","nest","harbor","shadow","stone","wheel","book","spark"};
        for(const auto& seed:in){
            if(!rooted(seed))continue;
            auto id=field(seed,"root."+role+".id");
            auto base=field(seed,"root."+role);
            std::vector<std::pair<std::string,std::string>> values;
            if(relation=="image"){
                const auto offset=(root_hash(field(seed,"root.subject")+":"+field(seed,"root.verb"))+variation*7ULL)%motifs.size();
                for(std::size_t i=0;i<motifs.size()&&values.size()<count;++i){
                    const auto& word=motifs[(offset+i)%motifs.size()];
                    if(word!=field(seed,"root.subject")&&word!=field(seed,"root.object")&&word!=field(seed,"root.image"))
                        values.emplace_back(word,"palette");
                }
            }else{
                auto adjacent=lex->neighbors(id,relation,32);
                if(!adjacent.empty()){
                    for(std::size_t i=0;i<adjacent.size()&&values.size()<count;++i){
                        const auto* e=lex->find(adjacent[(variation+i)%adjacent.size()]);
                        if(e&&e->pos==(role=="verb"?"v":"n")&&e->lemma!=base&&simple_word(e->lemma))
                            values.emplace_back(e->lemma,e->id);
                    }
                }
                // No relationship available: retain the root so other
                // elements can still be applied, without inventing an edge.
                if(values.empty()&&!base.empty())values.emplace_back(base,id);
            }
            if(values.empty()){if(!state.append(out,seed))return out;continue;}
            for(const auto& [word,evidence]:values){
                Candidate c=seed;
                auto slot=relation=="image"?"root.image":"growth."+role;
                c.slots[slot]=word;c.slots[slot+".evidence"]=evidence;
                changed(c,"grow:"+role+":"+relation+":"+word);
                if(!state.append(out,std::move(c)))return out;
            }
        }
        return out;
    };
}
inline std::string action_phrase(const Candidate& c,bool alternate=false){
    auto verb=alternate?field(c,"growth.verb",field(c,"root.verb")):field(c,"root.verb");
    auto object=field(c,"root.object");
    return verb+(object.empty()?"":" the "+object);
}
// Rhetorical realization composes small clauses from grown roots. It is not
// a set of fixed example outputs and does not assert literal factual claims.
inline Operation express_creative_root(std::string style,unsigned variation){
    if(style!="metaphor"&&style!="personification"&&style!="contrast"&&style!="aphorism"&&style!="wit")
        throw std::invalid_argument("unknown creative expression");
    return [style=std::move(style),variation](Batch in,State& state){
        Batch out;
        for(auto& c:in){
            if(!rooted(c))continue;
            auto subject=field(c,"root.subject"),image=field(c,"root.image");
            auto grown=field(c,"growth.subject",subject);
            auto verb=action_phrase(c),other=action_phrase(c,true);
            auto theme="the "+subject;
            if(image.empty())image=grown==subject?"mirror":grown;
            auto picture=indefinite(image);
            auto alternative=variation%2;
            if(style=="metaphor"){
                c.text=alternative?"In the language of "+theme+", "+picture+" is another way to "+verb+"."
                    : "To "+verb+" is to turn "+theme+" into "+picture+" that no longer needs a name.";
            }else if(style=="personification"){
                c.text=alternative?cap_first(theme)+" whispered to "+picture+": Teach me how to "+verb+"."
                    :"If "+theme+" could speak, it would ask "+picture+" how to "+verb+".";
            }else if(style=="contrast"){
                auto opposed=grown==subject?"the "+image:"the "+grown;
                c.text=alternative?"To "+verb+" is one thing; to become "+picture+" is another. "+cap_first(theme)+" stands between them."
                    :cap_first(theme)+" knows how to "+verb+"; "+opposed+" knows the price of it.";
            }else if(style=="aphorism"){
                c.text=alternative?"The art of "+subject+" is not knowing what to call "+theme+", but knowing when to "+verb+"."
                    : "Perhaps we understand "+theme+" only when we learn to "+verb+" without becoming "+picture+".";
                if(other!=verb)c.text=alternative?"To "+verb+" is not always to "+other+". That is the quiet lesson of "+theme+"."
                    :"Between learning to "+verb+" and learning to "+other+" lies an understanding of "+theme+".";
            }else{
                c.text=alternative?cap_first(theme)+" tried to "+verb+". "+cap_first(picture)+" has requested a meeting."
                    :"If "+theme+" could "+verb+" on command, "+picture+" would be out of a job.";
            }
            // Exclude a verbatim source even for an adversarially chosen input.
            if(lexical_key(c.text)==lexical_key(field(c,"root.source")))continue;
            c.slots["expression.style"]=style;c.invalidate();c.trace.push_back("express:"+style);
            if(!state.append(out,std::move(c)))break;
        }
        return out;
    };
}
inline int creative_novelty(const Candidate& c){
    if(!rooted(c))return 0;
    auto a=words(field(c,"root.source")),b=words(c.text);
    std::set<std::string> source(a.begin(),a.end()),novel;
    std::size_t content=0;
    for(const auto& w:b)if(!root_stop(w)){++content;if(!source.contains(w))novel.insert(w);}
    return content?static_cast<int>(1000ULL*novel.size()/content):0;
}
inline int creative_echo(const Candidate& c){
    if(!rooted(c))return 0;
    const auto surface=words(c.text);std::set<std::string> present(surface.begin(),surface.end());
    int n=0;
    for(auto role:{"root.subject","root.verb"})if(present.contains(field(c,role)))n+=500;
    return n;
}
inline int creative_sound(const Candidate& c,const Pronunciations* p){
    if(!p)return 0;
    auto w=words(c.text);std::string prior;int count=0,hits=0;
    for(const auto& word:w){
        if(root_stop(word))continue;
        auto i=p->initial.find(word);
        if(i==p->initial.end()){prior.clear();continue;}
        if(!prior.empty()){++count;if(prior==i->second)++hits;}
        prior=i->second;
    }
    return count?1000*hits/count:0;
}
} // namespace roots::expression
