#pragma once
#include "expression.hpp"
#include <charconv>
#include <cstdlib>
#include <istream>
#include <memory>
#include <sstream>
#include <string_view>

namespace roots::expression {
struct Lexeme {
    std::string id, lemma, pos, plural, third, past, domain;
    int emotion=0, imagery=0; // emotion [-1000,1000]; imagery [0,1000]
};
struct Link {
    std::string from, relation, to;
};
// Normalize ordinary English lookup without requiring callers to know IDs.
inline std::string lexical_key(std::string_view text){
    std::string out;
    bool pending_space=false;
    for(unsigned char c:text){
        if(c==' '||c=='_'||c=='\t'||c=='\r'||c=='\n'){
            pending_space=!out.empty();continue;
        }
        if(pending_space){out+=' ';pending_space=false;}
        out+=static_cast<char>(c>='A'&&c<='Z'?c-'A'+'a':c);
    }
    return out;
}
class Lexicon {
    std::map<std::string,Lexeme> entries_;
    std::map<std::pair<std::string,std::string>,std::string> lemmas_;
    // Vector-backed adjacency keeps the bounded mobile graph compact.
    std::map<std::pair<std::string,std::string>,std::vector<std::string>> edges_;
public:
    std::string version;
    explicit Lexicon(std::string v):version(std::move(v)) {
        if(version.empty()) throw std::invalid_argument("resource version required");
    }
    void add(Lexeme e) {
        if(e.id.empty()||e.lemma.empty()||e.emotion<-1000||e.emotion>1000||e.imagery<0||e.imagery>1000)
            throw std::invalid_argument("invalid lexeme");
        auto id=e.id;
        auto key=std::make_pair(e.pos,lexical_key(e.lemma));
        if(!entries_.emplace(id,std::move(e)).second) throw std::invalid_argument("duplicate lexeme");
        // When a custom pack has several senses, its input order chooses
        // the default. An exact explicit sense ID is always supported.
        lemmas_.try_emplace(std::move(key),std::move(id));
    }
    void set_inflections(const std::string& id,std::string plural,std::string third,std::string past){
        auto i=entries_.find(id);if(i==entries_.end())throw std::invalid_argument("unknown lexeme");
        i->second.plural=std::move(plural);i->second.third=std::move(third);i->second.past=std::move(past);
    }
    const Lexeme* find(const std::string& id) const {
        auto i=entries_.find(id); return i==entries_.end()?nullptr:&i->second;
    }
    const Lexeme* resolve(const std::string& text,const std::string& pos) const {
        if(const auto* e=find(text);e&&e->pos==pos)return e;
        auto i=lemmas_.find({pos,lexical_key(text)});
        return i==lemmas_.end()?nullptr:find(i->second);
    }
    void link(Link e) {
        if(e.relation.empty()||!find(e.from)||!find(e.to)) throw std::invalid_argument("invalid relation");
        auto& targets=edges_[{e.from,e.relation}];
        auto at=std::lower_bound(targets.begin(),targets.end(),e.to);
        if(at==targets.end()||*at!=e.to)targets.insert(at,std::move(e.to));
    }
    std::vector<std::string> neighbors(const std::string& id,const std::string& relation,std::size_t limit=32) const {
        std::vector<std::string> out; auto i=edges_.find({id,relation});
        if(i!=edges_.end()) for(const auto& s:i->second){if(out.size()==limit)break;out.push_back(s);}
        return out;
    }
    bool related(const std::string& a,const std::string& relation,const std::string& b) const {
        auto i=edges_.find({a,relation});return i!=edges_.end()&&std::binary_search(i->second.begin(),i->second.end(),b);
    }
    std::size_t size() const {return entries_.size();}
};
using LexicalResources=std::shared_ptr<const Lexicon>;
inline std::string field(const Candidate& c,const std::string& key,const std::string& fallback={}) {
    auto i=c.slots.find(key);return i==c.slots.end()?fallback:i->second;
}
struct EventFrame {
    std::string agent, action, patient, tense="present", agent_number="singular", patient_number="singular";
    Candidate candidate() const {
        Candidate c;
        c.slots={{"agent",agent},{"action",action},{"patient",patient},{"tense",tense},
                 {"agent.number",agent_number},{"patient.number",patient_number},
                 {"source.agent",agent},{"source.action",action},{"source.patient",patient},
                 {"figurative","false"}};
        return c;
    }
};
inline bool is_role(const std::string& s){return s=="agent"||s=="action"||s=="patient";}
inline std::string role_pos(const std::string& role){return role=="action"?"v":"n";}
inline Operation associate(LexicalResources lex,std::string role,std::string relation,std::size_t limit=16,bool retain=true) {
    if(!lex||!is_role(role)||relation.empty()||!limit||limit>64)throw std::invalid_argument("invalid association");
    return [lex=std::move(lex),role=std::move(role),relation=std::move(relation),limit,retain](Batch in,State& s){
        Batch out;
        for(const auto& seed:in){
            if(retain&&!s.append(out,seed))return out;
            const auto old=field(seed,role);
            for(const auto& id:lex->neighbors(old,relation,limit)){
                const auto* e=lex->find(id);
                if(!e||e->pos!=role_pos(role)||id==old)continue;
                auto c=seed;c.slots[role]=id;
                if(relation!="synonym")c.slots["figurative"]="true";
                changed(c,"associate:"+role+":"+relation+":"+old+"->"+id);
                if(!s.append(out,std::move(c)))return out;
            }
        }
        return out;
    };
}
// Inversion is explicitly figurative: it does not assert the inverse event as fact.
inline Operation invert_roles(){
    return [](Batch in,State& s){
        Batch out;
        for(auto& c:in){
            auto a=field(c,"agent"),p=field(c,"patient");
            if(a.empty()||p.empty())continue;
            c.slots["agent"]=p;c.slots["patient"]=a;
            auto an=field(c,"agent.number","singular"),pn=field(c,"patient.number","singular");
            c.slots["agent.number"]=pn;c.slots["patient.number"]=an;
            c.slots["figurative"]="true";changed(c,"invert_roles");
            if(!s.append(out,std::move(c)))break;
        }
        return out;
    };
}
// Replace a predicate using a typed mapping while retaining the event participants.
inline Operation conceptual_blend(LexicalResources lex,std::string relation,std::size_t limit=16){
    return associate(std::move(lex),"action",std::move(relation),limit,false);
}
inline std::string noun_phrase(const Lexeme& n,const std::string& number,const std::string& det){
    if(n.pos!="n"||(number!="singular"&&number!="plural"))return {};
    auto body=number=="plural"?n.plural:n.lemma;
    if(body.empty())return {};
    if(det=="none")return body;
    if(det=="the")return "the "+body;
    // Indefinite articles are deliberately lexically controlled, not inferred from spelling.
    if((det=="a"||det=="an")&&number=="singular")return det+" "+body;
    return {};
}
inline Operation realize_event(LexicalResources lex){
    if(!lex)throw std::invalid_argument("missing lexical resources");
    return [lex=std::move(lex)](Batch in,State& s){
        Batch out;
        for(auto& c:in){
            const auto* a=lex->find(field(c,"agent"));const auto* v=lex->find(field(c,"action"));const auto* p=lex->find(field(c,"patient"));
            if(!a||!v||!p||v->pos!="v")continue;
            auto an=field(c,"agent.number","singular");
            auto subj=noun_phrase(*a,an,field(c,"agent.det","the"));
            auto obj=noun_phrase(*p,field(c,"patient.number","singular"),field(c,"patient.det","the"));
            auto tense=field(c,"tense","present");
            auto verb=tense=="past"?v->past:tense=="present"?(an=="plural"?v->lemma:v->third):std::string{};
            if(v->lemma=="be"&&an=="plural"){
                if(tense=="past")verb="were";
                else if(tense=="present")verb="are";
            }
            if(subj.empty()||verb.empty()||obj.empty())continue;
            if(subj[0]>='a'&&subj[0]<='z')subj[0]=static_cast<char>(subj[0]-'a'+'A');
            c.text=subj+" "+verb+" "+obj+".";c.invalidate();c.trace.push_back("realize_event:"+lex->version);
            if(!s.append(out,std::move(c)))break;
        }
        return out;
    };
}
inline Metric frame_anchors(LexicalResources lex){
    if(!lex)throw std::invalid_argument("missing lexical resources");
    return [lex=std::move(lex)](const Candidate& c){
        int points=0;
        for(const auto& r:{"agent","action","patient"}){
            auto now=field(c,r),before=field(c,std::string("source.")+r);
            if(!now.empty()&&now==before)points+=1000;
            else if(lex->related(before,"synonym",now))points+=750;
        }
        return points/3;
    };
}
inline Metric imagery_score(LexicalResources lex){
    if(!lex)throw std::invalid_argument("missing lexical resources");
    return [lex=std::move(lex)](const Candidate& c){
        int sum=0;for(const auto& r:{"agent","action","patient"})if(auto* e=lex->find(field(c,r)))sum+=e->imagery;
        return sum/3;
    };
}
inline Metric emotional_target(LexicalResources lex,int target){
    if(!lex||target<-1000||target>1000)throw std::invalid_argument("invalid emotion target");
    return [lex=std::move(lex),target](const Candidate& c){
        int sum=0,count=0;
        for(const auto& r:{"agent","action","patient"})if(auto* e=lex->find(field(c,r))){sum+=e->emotion;++count;}
        if(count!=3)return 0;
        return 1000-std::abs(sum/3-target)/2;
    };
}
struct Pronunciations {
    Slots initial,tail,stress;
};
// CMUdict format: WORD[(n)] PHONEME ... . First encountered pronunciation wins.
// Stress: 0,1,2; primary/secondary are normalized to 1 for binary meter matching.
inline Pronunciations read_cmudict(std::istream& in,std::size_t max_lines=250000){
    Pronunciations out;std::string line;
    for(std::size_t n=0;std::getline(in,line);++n){
        if(n>=max_lines||line.size()>4096)throw std::invalid_argument("CMUdict input limit");
        if(line.empty()||line.starts_with(";;;")||line[0]=='#')continue;
        std::istringstream row(line);std::string word,phone;row>>word;
        auto variant=word.find('(');if(variant!=std::string::npos)word.resize(variant);
        for(char& c:word)if(c>='A'&&c<='Z')c=static_cast<char>(c-'A'+'a');
        if(word.empty()||out.initial.contains(word))continue;
        std::vector<std::string> phones;std::string stress;std::size_t vowel=0;bool found=false;
        while(row>>phone){
            if(phone[0]=='#')break;
            if(!phone.empty()&&phone.back()>='0'&&phone.back()<='2'){
                char s=phone.back();stress+=s=='0'?'0':'1';phone.pop_back();
                if(s!='0'||!found){vowel=phones.size();found=true;}
            }
            if(!phone.empty())phones.push_back(phone);
        }
        if(phones.empty()||stress.empty())continue;
        std::string tail;
        for(std::size_t i=vowel;i<phones.size();++i){if(i!=vowel)tail+=' ';tail+=phones[i];}
        out.initial.emplace(word,phones.front());out.tail.emplace(word,std::move(tail));out.stress.emplace(word,std::move(stress));
    }
    return out;
}
// Import Princeton WordNet data.noun/data.verb/data.adj/data.adv synset membership.
// Sense IDs retain the POS, offset and lemma; only within-synset synonym edges are imported.
// WordNet does not supply inflected forms here. Caller must provide those separately.
inline std::size_t import_wordnet_synsets(std::istream& in,Lexicon& lex,std::size_t max_lines=150000){
    std::size_t imported=0;std::string line;
    for(std::size_t n=0;std::getline(in,line);++n){
        if(n>=max_lines||line.size()>16384)throw std::invalid_argument("WordNet input limit");
        if(line.empty()||line[0]<'0'||line[0]>'9')continue; // license/header rows
        std::istringstream row(line);std::string offset,file,pos,count;
        if(!(row>>offset>>file>>pos>>count)||offset.size()!=8||pos.size()!=1||
            std::string("nvasr").find(pos)==std::string::npos)throw std::invalid_argument("invalid synset");
        unsigned words=0;auto parsed=std::from_chars(count.data(),count.data()+count.size(),words,16);
        if(parsed.ec!=std::errc{}||parsed.ptr!=count.data()+count.size()||!words||words>255)
            throw std::invalid_argument("invalid synset size");
        std::vector<std::string> ids;ids.reserve(words);
        for(unsigned i=0;i<words;++i){
            std::string lemma,lex_id;if(!(row>>lemma>>lex_id))throw std::invalid_argument("truncated synset");
            auto id="wn:"+pos+":"+offset+":"+lemma;
            if(lex.find(id))id+=":"+lex_id;
            std::replace(lemma.begin(),lemma.end(),'_',' ');
            lex.add({id,lemma,pos=="s"?"a":pos,"","","","wordnet",0,0});ids.push_back(std::move(id));++imported;
        }
        for(const auto& a:ids)for(const auto& b:ids)if(a!=b)lex.link({a,"synonym",b});
    }
    return imported;
}
// Small hand-authored demonstration pack, not a substitute for WordNet.
inline LexicalResources sample_lexicon(){
    auto l=std::make_shared<Lexicon>("roots-demo-en/1");
    for(auto e:std::vector<Lexeme>{
        {"sun","sun","n","suns","","","sky",250,900},{"star","star","n","stars","","","sky",300,900},
        {"cloud","cloud","n","clouds","","","sky",-50,800},{"shadow","shadow","n","shadows","","","light",-200,900},
        {"light","light","n","lights","","","light",300,850},{"carry","carry","v","","carries","carried","movement",150,600},
        {"hide","hide","v","","hides","hid","movement",-100,500},{"swallow","swallow","v","","swallows","swallowed","body",-300,900},
        {"embrace","embrace","v","","embraces","embraced","human",550,800},{"conceal","conceal","v","","conceals","concealed","movement",-100,650}})
        l->add(std::move(e));
    for(auto e:std::vector<Link>{{"sun","associated","star"},{"cloud","associated","shadow"},{"hide","synonym","conceal"},
        {"conceal","synonym","hide"},{"hide","metaphor","swallow"},{"hide","metaphor","embrace"},{"carry","metaphor","embrace"}})l->link(std::move(e));
    return l;
}
} // namespace roots::expression
