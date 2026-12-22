#pragma once
// Remembers which token followed each exact context in earlier answers.
// The operation memo is exact, so it can only serve an answer while it is
// still word for word the start of an earlier one. This is the map of
// where those paths go. It is a sampling hint: it stores no text, model
// state or results, and a wrong entry can never change the arithmetic.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <system_error>
#include <unordered_map>
#include <utility>
#include <vector>
namespace roots::rax2::paths {
struct Next{std::int32_t token=0;std::uint32_t turn=0;};
using Children=std::vector<Next>;
inline bool contains(const Children* c,std::int32_t token)noexcept{
    return c&&std::any_of(c->begin(),c->end(),[&](const Next& n){return n.token==token;});
}
class Memory {
    struct Stored{std::uint64_t context=0;std::int32_t token=0;std::uint32_t turn=0;};
    static_assert(sizeof(Stored)==16);
    using Header=std::array<std::uint64_t,4>; // magic, count, turn, checksum
    static constexpr std::uint64_t magic=0x3148544150584152ull,start=0x9e3779b97f4a7c15ull;
    static constexpr std::size_t max_children=16;
    std::filesystem::path file_;
    std::size_t limit_,size_=0;
    std::unordered_map<std::uint64_t,Children> next_;
    std::uint64_t at_=start;
    std::uint32_t turn_=1;
    bool dirty_=false;
    static std::uint64_t step(std::uint64_t h,std::int32_t token)noexcept{
        h^=std::uint32_t(token)+0x9e3779b97f4a7c15ull+(h<<6)+(h>>2);
        h=(h^(h>>30))*0xbf58476d1ce4e5b9ull;h=(h^(h>>27))*0x94d049bb133111ebull;return h^(h>>31);
    }
    static std::uint64_t checksum(const std::vector<Stored>& all)noexcept{
        std::uint64_t h=start;
        for(const auto& e:all){h=step(h^e.context,e.token);h=step(h,std::int32_t(e.turn));}
        return h;
    }
    void load(){
        std::ifstream in(file_,std::ios::binary);Header h{};
        if(!in.read(reinterpret_cast<char*>(h.data()),sizeof(h))||h[0]!=magic||h[1]>limit_||h[2]>=UINT32_MAX)return;
        std::vector<Stored> all(static_cast<std::size_t>(h[1]));
        if(!all.empty()&&!in.read(reinterpret_cast<char*>(all.data()),std::streamsize(all.size()*sizeof(Stored))))return;
        if(checksum(all)!=h[3])return; // disposable hint: start empty
        for(const auto& e:all)next_[e.context].push_back({e.token,e.turn});
        size_=all.size();turn_=std::uint32_t(h[2])+1;
    }
public:
    explicit Memory(std::filesystem::path file={},std::size_t limit=65536):
        file_(std::move(file)),limit_(std::max<std::size_t>(4,limit)){if(!file_.empty())load();}
    std::size_t size()const noexcept{return size_;}
    // Every decoded token counts: the same words after a different prompt
    // are a different context, for this map and for the operation memo.
    template<class Token> void begin(const std::vector<Token>& context){
        at_=start;for(auto t:context)at_=step(at_,std::int32_t(t));
    }
    const Children* known()const noexcept{
        const auto i=next_.find(at_);return i==next_.end()?nullptr:&i->second;
    }
    // Call after the token was decoded, so its results are in the memo.
    void follow(std::int32_t token){
        auto& c=next_[at_];
        const auto i=std::find_if(c.begin(),c.end(),[&](const Next& n){return n.token==token;});
        if(i!=c.end())i->turn=turn_;
        else if(c.size()<max_children){c.push_back({token,turn_});++size_;}
        else *std::min_element(c.begin(),c.end(),[](const Next& a,const Next& b){return a.turn<b.turn;})={token,turn_};
        dirty_=true;at_=step(at_,token);
    }
    // One answer is finished. Drop the least recently followed paths
    // when full; write a new file, then replace the old one.
    bool save(){
        if(!dirty_)return true;
        std::vector<Stored> all;all.reserve(size_);
        for(const auto& [context,c]:next_)for(const auto& n:c)all.push_back({context,n.token,n.turn});
        if(all.size()>limit_){
            const auto keep=limit_-limit_/4;
            std::nth_element(all.begin(),all.begin()+std::ptrdiff_t(keep),all.end(),[](const Stored& a,const Stored& b){return a.turn>b.turn;});
            all.resize(keep);next_.clear();
            for(const auto& e:all)next_[e.context].push_back({e.token,e.turn});
            size_=all.size();
        }
        dirty_=false;const auto turn=turn_;
        if(turn_<UINT32_MAX-1)++turn_;
        if(file_.empty())return true;
        std::error_code ec;std::filesystem::create_directories(file_.parent_path(),ec);
        auto temp=file_;temp+=".tmp";
        {
            std::ofstream out(temp,std::ios::binary|std::ios::trunc);
            const Header h{magic,all.size(),turn,checksum(all)};
            out.write(reinterpret_cast<const char*>(h.data()),sizeof(h));
            out.write(reinterpret_cast<const char*>(all.data()),std::streamsize(all.size()*sizeof(Stored)));
            if(!out.flush())return false;
        }
        std::filesystem::rename(temp,file_,ec);return !ec;
    }
};
// Known words must already hold this much of the model's own probability.
// Below it, staying on the path would force a word the model doubts.
inline constexpr double plausible_mass=0.05;
// The model has sampled `selected` from `count` candidates. If that would
// leave every known path, then in `strength` of such cases draw again
// among the known candidates, by the model's own relative odds. Nothing
// outside the normal top-k/top-p candidates can ever be chosen.
template<class Probability,class Known> std::size_t stay(std::size_t count,std::size_t selected,
        Probability&& p,Known&& known,double strength,double decide,double draw){
    if(!(strength>0)||decide>=strength||known(selected))return selected;
    double mass=0;for(std::size_t i=0;i<count;++i)if(known(i))mass+=p(i);
    if(mass<plausible_mass)return selected;
    double at=draw*mass;std::size_t last=selected;
    for(std::size_t i=0;i<count;++i)if(known(i)&&p(i)>0){last=i;if((at-=p(i))<0)break;}
    return last;
}
} // namespace roots::rax2::paths
