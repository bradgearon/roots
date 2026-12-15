#pragma once
// PLaMo 3 scored unigram tokenization from GGUF metadata; no frontend,
// tokenizer library or inference engine dependency. UTF-8 pieces are literal.
#include "roots/gguf.hpp"
#include <unordered_map>
#include <string_view>
namespace roots::runtime {
class PlamoTokenizer {
    std::vector<std::string> pieces_;
    std::vector<int32_t> costs_,types_;
    std::unordered_map<std::string_view,uint32_t> ids_;
    std::array<uint32_t,256> byte_{};
    std::vector<std::pair<std::string_view,uint32_t>> specials_;
    uint32_t bos_=1,eos_=2,tag_=UINT32_MAX;
    size_t longest_=0;
    bool add_bos_=true;
    static void need(bool b,const char* m){if(!b)throw std::invalid_argument(m);}
    static int hex(char c){return c>='0'&&c<='9'?c-'0':c>='A'&&c<='F'?c-'A'+10:c>='a'&&c<='f'?c-'a'+10:-1;}
    static int byte_piece(std::string_view s){
        if(s.size()!=6||!s.starts_with("<0x")||s.back()!='>')return -1;
        int a=hex(s[3]),b=hex(s[4]);return a<0||b<0?-1:16*a+b;
    }
    struct Codepoint{uint32_t cp;size_t at;};
    static std::vector<Codepoint> utf8(std::string_view s){
        std::vector<Codepoint> out;
        for(size_t i=0;i<s.size();){
            auto at=i;uint32_t c=uint8_t(s[i++]);unsigned n=0;uint32_t min=0;
            if(c>=0xf0&&c<=0xf4){c&=7;n=3;min=0x10000;}
            else if(c>=0xe0&&c<=0xef){c&=15;n=2;min=0x800;}
            else if(c>=0xc2&&c<=0xdf){c&=31;n=1;min=0x80;}
            else need(c<0x80,"invalid UTF-8 lead byte");
            for(unsigned j=0;j<n;++j){need(i<s.size()&&(uint8_t(s[i])&0xc0)==0x80,"invalid UTF-8 continuation");c=(c<<6)|(uint8_t(s[i++])&63);}
            need(c>=min&&c<=0x10ffff&&!(c>=0xd800&&c<=0xdfff),"invalid UTF-8 codepoint");
            out.push_back({c,at});
        }
        out.push_back({0,s.size()});return out;
    }
    static bool whitespace(uint32_t c){
        return c==32||(c>=9&&c<=13)||(c>=0x1c&&c<=0x1f)||c==0x85||c==0xa0||c==0x1680||
            (c>=0x2000&&c<=0x200a)||c==0x2028||c==0x2029||c==0x202f||c==0x205f||c==0x3000;
    }
    void segment(std::string_view text,const std::vector<Codepoint>& u,size_t a,size_t b,std::vector<uint32_t>& out)const{
        if(a>=b)return;
        constexpr int64_t inf=INT64_C(1)<<60;
        struct Step{int64_t cost;size_t next;uint32_t id;};
        std::vector<Step> best(b-a+1,{inf,0,UINT32_MAX});best.back().cost=0;
        for(size_t pos=b;pos-->a;){
            auto& cur=best[pos-a];
            const size_t at=u[pos].at;
            size_t end=pos+1;while(end<=b&&u[end].at-at<=longest_)++end;
            // Longest first, then strict improvement matches the unigram
            // tie-breaking order. Unknown is one Unicode codepoint with
            // one shared penalty and UTF-8 byte fallback.
            for(size_t j=end;j-->pos+1;){
                auto it=ids_.find(text.substr(at,u[j].at-at));
                if(it==ids_.end())continue;
                auto id=it->second;if(types_[id]==6||costs_[id]<=-20000000)continue;
                auto cost=best[j-a].cost-costs_[id];
                if(cost<cur.cost)cur={cost,j,id};
            }
            auto unknown=best[pos+1-a].cost+10000000;
            if(unknown<cur.cost)cur={unknown,pos+1,UINT32_MAX};
        }
        for(size_t pos=a;pos<b;){
            const auto& step=best[pos-a];need(step.next>pos&&step.next<=b,"tokenizer path");
            if(step.id!=UINT32_MAX)out.push_back(step.id);
            else for(size_t at=u[pos].at;at<u[pos+1].at;++at)out.push_back(byte_[uint8_t(text[at])]);
            pos=step.next;
        }
    }
    void ordinary(std::string_view text,std::vector<uint32_t>& out)const{
        auto u=utf8(text);size_t n=u.size()-1;
        std::vector<bool> cut(n+1);
        constexpr std::string_view prefix="<|plamo:";
        for(size_t i=0;i<n;++i){
            if(!text.substr(u[i].at).starts_with(prefix))continue;
            size_t j=i+prefix.size();
            if(j>n)continue;
            while(j<n&&j-i-prefix.size()<64&&u[j].cp!='|'&&!whitespace(u[j].cp))++j;
            if(j+1<n&&u[j].cp=='|'&&u[j+1].cp=='>'){cut[i]=cut[j+2]=true;i=j+1;}
        }
        for(size_t i=0;i<n;){
            size_t j=i+1;while(j<n&&!cut[j]&&u[j].cp==u[i].cp)++j;
            if((u[i].cp!='\n'&&j-i>=4)||(u[i].cp==' '&&j-i>=2))cut[i]=cut[j]=true;
            i=j;
        }
        size_t begin=0;
        for(size_t i=0;i<=n;++i){
            bool boundary=i<n&&u[i].cp==0xee00;
            if(i==n||cut[i]||boundary){segment(text,u,begin,i,out);begin=i+(boundary?1:0);}
        }
    }
    uint32_t special_id(const gguf_context* g,const char* name,uint32_t def)const{
        auto i=gguf_find_key(g,name);if(i<0)return def;
        need(gguf_get_kv_type(g,i)==GGUF_TYPE_UINT32,"tokenizer special id type");
        auto id=gguf_get_val_u32(g,i);need(id<pieces_.size(),"tokenizer special id");return id;
    }
public:
    explicit PlamoTokenizer(const GgufDirectory& model){
        auto* g=model.metadata();auto key=gguf_find_key(g,"tokenizer.ggml.model");
        need(key>=0&&gguf_get_kv_type(g,key)==GGUF_TYPE_STRING&&std::string_view(gguf_get_val_str(g,key))=="plamo3","PLaMo 3 tokenizer required");
        auto tokens=gguf_find_key(g,"tokenizer.ggml.tokens"),scores=gguf_find_key(g,"tokenizer.ggml.scores"),types=gguf_find_key(g,"tokenizer.ggml.token_type");
        need(tokens>=0&&scores>=0&&types>=0&&gguf_get_kv_type(g,tokens)==GGUF_TYPE_ARRAY&&gguf_get_arr_type(g,tokens)==GGUF_TYPE_STRING&&
             gguf_get_kv_type(g,scores)==GGUF_TYPE_ARRAY&&gguf_get_arr_type(g,scores)==GGUF_TYPE_FLOAT32&&
             gguf_get_kv_type(g,types)==GGUF_TYPE_ARRAY&&gguf_get_arr_type(g,types)==GGUF_TYPE_INT32,"PLaMo tokenizer metadata");
        size_t n=gguf_get_arr_n(g,tokens);need(n>=256&&n<=262144&&gguf_get_arr_n(g,scores)==n&&gguf_get_arr_n(g,types)==n,"tokenizer vocabulary extent");
        const auto* sc=static_cast<const float*>(gguf_get_arr_data(g,scores));
        const auto* ty=static_cast<const int32_t*>(gguf_get_arr_data(g,types));
        pieces_.reserve(n);costs_.resize(n);types_.assign(ty,ty+n);byte_.fill(UINT32_MAX);
        for(size_t i=0;i<n;++i){
            pieces_.emplace_back(gguf_get_arr_str(g,tokens,i));
            need(pieces_.back().size()<=4096,"token piece extent");
            auto score=sc[i];costs_[i]=std::isfinite(score)&&score>-2000.f&&score<2000.f?int32_t(std::round(score*1e4f)):-20000000;
        }
        ids_.reserve(n);
        for(uint32_t i=0;i<n;++i){
            std::string_view s=pieces_[i];if(s.empty())continue;
            if(types_[i]==6){int b=byte_piece(s);if(b>=0)byte_[b]=i;continue;}
            ids_[s]=i;longest_=std::max(longest_,s.size());
            if(types_[i]==2||types_[i]==3||types_[i]==4)specials_.emplace_back(s,i);
        }
        for(auto id:byte_)need(id!=UINT32_MAX,"PLaMo byte fallback incomplete");
        std::sort(specials_.begin(),specials_.end(),[](const auto& a,const auto& b){return a.first.size()>b.first.size();});
        bos_=special_id(g,"tokenizer.ggml.bos_token_id",1);eos_=special_id(g,"tokenizer.ggml.eos_token_id",2);
        auto it=ids_.find("<|plamo:tag|>");need(it!=ids_.end(),"PFML3 tag missing");tag_=it->second;
        auto ab=gguf_find_key(g,"tokenizer.ggml.add_bos_token");if(ab>=0){need(gguf_get_kv_type(g,ab)==GGUF_TYPE_BOOL,"BOS flag");add_bos_=gguf_get_val_bool(g,ab);}
    }
    PlamoTokenizer(const PlamoTokenizer&)=delete;PlamoTokenizer& operator=(const PlamoTokenizer&)=delete;
    size_t size()const{return pieces_.size();}
    uint32_t bos()const{return bos_;}
    bool stop(uint32_t id)const{return id==bos_||id==eos_||id==tag_;}
    std::string piece(uint32_t id)const{
        need(id<pieces_.size(),"token id");if(types_[id]==6){int b=byte_piece(pieces_[id]);need(b>=0,"invalid byte token");return std::string(1,char(b));}
        return pieces_[id];
    }
    std::vector<uint32_t> encode(std::string_view text,bool add_bos=true,bool parse_special=true)const{
        need(text.size()<=262144,"prompt byte extent");std::vector<uint32_t> out;
        size_t begin=0,i=0;
        if(parse_special)while(i<text.size()){
            const std::pair<std::string_view,uint32_t>* found=nullptr;
            // PLaMo control markers and user-defined vocabulary pieces are
            // matched by their exact bytes before ordinary unigram scoring.
            for(auto& s:specials_)if(text.substr(i).starts_with(s.first)){found=&s;break;}
            if(!found){++i;continue;}
            ordinary(text.substr(begin,i-begin),out);out.push_back(found->second);i+=found->first.size();begin=i;
        }
        ordinary(text.substr(begin),out);
        if(add_bos&&add_bos_&&(out.empty()||out.front()!=bos_))out.insert(out.begin(),bos_);
        return out;
    }
};
}
