#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>
#include <list>
#include <stdexcept>

namespace roots::rax2::prompt {
// How much of a live sequence survives when the conversation changed
// after `common` tokens (live steering, web evidence, a different token
// split). One token must stay live for logits. A sliding-window cache
// only holds recent rows: the first evaluated token at `keep` attends to
// positions after keep-window, so those must still be present.
inline std::size_t reusable_prefix(std::size_t common,std::size_t input,std::int64_t oldest,std::int64_t window)noexcept{
    if(input<2||!common||oldest<0)return 0;
    const auto keep=std::min(common,input-1);
    const bool complete=oldest==0||(window>0&&oldest<=std::int64_t(keep)-window+1);
    return complete?keep:0;
}
// One model/context-local checkpoint. All keys are exact token sequences;
// no hashes, addresses, sampled tokens or answer bodies are cached.
class Memo {
    std::size_t limit_;
    std::vector<std::int32_t> prefix_;
    std::vector<std::uint8_t> state_;
    bool valid_=false;
    std::uint64_t revision_=0;
public:
    explicit Memo(std::size_t limit):limit_(limit){}
    std::size_t limit()const noexcept{return limit_;}
    std::uint64_t revision()const noexcept{return revision_;}
    std::size_t bytes()const noexcept{return valid_?state_.size()+prefix_.size()*sizeof(std::int32_t):0;}
    std::size_t allocated_bytes()const noexcept{return state_.capacity()+prefix_.capacity()*sizeof(std::int32_t);}
    const std::vector<std::int32_t>& prefix()const noexcept{return prefix_;}
    std::size_t prefix_size()const noexcept{return valid_?prefix_.size():0;}
    void clear()noexcept{
        valid_=false;revision_=0;
        std::vector<std::int32_t>().swap(prefix_);
        std::vector<std::uint8_t>().swap(state_);
    }
    std::size_t match(const std::vector<std::int32_t>& input,bool allow_equal=false)const noexcept{
        // Always leave at least one live input token to regenerate logits.
        return valid_&&(allow_equal?prefix_.size()<=input.size():prefix_.size()<input.size())&&
            std::equal(prefix_.begin(),prefix_.end(),input.begin())?prefix_.size():0;
    }
    bool prepare(const std::vector<std::int32_t>& input,std::size_t count,std::size_t bytes,bool allow_equal=false){
        clear();
        if(!count||(allow_equal?count>input.size():count>=input.size())||count>limit_/sizeof(std::int32_t)||!bytes||
            bytes>limit_-count*sizeof(std::int32_t))return false;
        prefix_.assign(input.begin(),input.begin()+count);
        state_.resize(bytes);
        if(prefix_.capacity()>limit_/sizeof(std::int32_t)||
            state_.capacity()>limit_-prefix_.capacity()*sizeof(std::int32_t)){
            clear();return false;
        }
        return true;
    }
    std::uint8_t* write_data()noexcept{return state_.data();}
    const std::uint8_t* data()const noexcept{return state_.data();}
    std::size_t state_size()const noexcept{return state_.size();}
    bool commit(std::size_t actual,std::uint64_t revision=0)noexcept{
        if(prefix_.empty()||!actual||actual!=state_.size()){clear();return false;}
        valid_=true;revision_=revision;return true;
    }
};
// Bounded in-process LRU of independent full sequence snapshots.
// Matching is longest exact token prefix, never text similarity or hash.
// Payloads are opaque model state; the enclosing owner controls persistence.
class MultiMemo {
    std::size_t limit_;
    std::list<Memo> entries_; // most recently used first
    Memo* selected_=nullptr;
    bool pending_=false;
    std::uint64_t evictions_=0;
    std::size_t allocated()const noexcept{
        std::size_t n=0;for(const auto& e:entries_)n+=e.allocated_bytes();return n;
    }
    void abandon()noexcept{
        if(pending_){entries_.pop_front();pending_=false;}
        selected_=nullptr;
    }
    void evict()noexcept{entries_.pop_back();++evictions_;}
public:
    explicit MultiMemo(std::size_t limit):limit_(limit){}
    std::size_t limit()const noexcept{return limit_;}
    std::size_t bytes()const noexcept{
        std::size_t n=0;for(const auto& e:entries_)n+=e.bytes();return n;
    }
    std::size_t entry_count()const noexcept{return entries_.size()-(pending_?1u:0u);}
    std::uint64_t evictions()const noexcept{return evictions_;}
    const Memo* selected()const noexcept{return pending_?nullptr:selected_;}
    template<class F> void visit(F&& fn)const{
        for(const auto& entry:entries_)if(entry.prefix_size())fn(entry);
    }
    void clear()noexcept{selected_=nullptr;pending_=false;entries_.clear();}
    std::size_t match(const std::vector<std::int32_t>& input,bool allow_equal=false)noexcept{
        abandon();
        auto best=entries_.end();std::size_t count=0;
        for(auto i=entries_.begin();i!=entries_.end();++i){
            const auto n=i->match(input,allow_equal);if(n>count){count=n;best=i;}
        }
        if(best!=entries_.end()){
            entries_.splice(entries_.begin(),entries_,best);
            selected_=&entries_.front();
        }
        return count;
    }
    // Select a usable subprefix of a longer cached state. The caller
    // supplies the model-specific KV retention rule (e.g. sliding rings).
    // A complete match wins naturally; a sliced state cannot reuse logits.
    template<class F> std::size_t match_shared(const std::vector<std::int32_t>& input,bool allow_equal,F&& usable)noexcept{
        abandon();
        auto best=entries_.end();std::size_t count=0;
        for(auto i=entries_.begin();i!=entries_.end();++i){
            auto stored=i->prefix_size();if(!stored)continue;
            const auto& prefix=i->prefix();
            const auto end=std::min(stored,input.size());
            std::size_t n=0;
            while(n<end&&prefix[n]==input[n])++n;
            if(n==input.size()&&(!allow_equal||n!=stored)&&n)--n;
            if(n>count&&usable(stored,n)){count=n;best=i;}
        }
        if(best!=entries_.end()){
            entries_.splice(entries_.begin(),entries_,best);
            selected_=&entries_.front();
        }
        return count;
    }
    // Don't insert a duplicate shared header/checkpoint and evict useful
    // recent history. Identity remains the full exact token prefix.
    bool touch_exact(const std::vector<std::int32_t>& input,std::size_t count,std::size_t bytes)noexcept{
        abandon();
        if(!count||count>input.size())return false;
        for(auto i=entries_.begin();i!=entries_.end();++i)
            if(i->prefix_size()==count&&i->state_size()==bytes&&
               std::equal(i->prefix().begin(),i->prefix().end(),input.begin())){
                entries_.splice(entries_.begin(),entries_,i);selected_=&entries_.front();return true;
            }
        return false;
    }
    bool prepare(const std::vector<std::int32_t>& input,std::size_t count,std::size_t bytes,bool allow_equal=false){
        abandon();
        if(!count||(allow_equal?count>input.size():count>=input.size())||count>limit_/sizeof(std::int32_t)||!bytes||
            bytes>limit_-count*sizeof(std::int32_t))return false;
        const auto required=bytes+count*sizeof(std::int32_t);
        // Reserve before allocating, rather than exceeding the payload
        // budget and evicting afterward. Account actual vector capacities.
        while(!entries_.empty()&&(allocated()>limit_-required))evict();
        const auto available=limit_-allocated();
        entries_.emplace_front(available);
        pending_=true;selected_=&entries_.front();
        if(!selected_->prepare(input,count,bytes,allow_equal)){abandon();return false;}
        return true;
    }
    std::uint8_t* write_data()noexcept{return pending_?selected_->write_data():nullptr;}
    const std::uint8_t* data()const noexcept{return selected_?selected_->data():nullptr;}
    std::size_t state_size()const noexcept{return selected_?selected_->state_size():0;}
    bool commit(std::size_t actual,std::uint64_t revision=0)noexcept{
        if(!pending_||!selected_)return false;
        if(!selected_->commit(actual,revision)){abandon();return false;}
        pending_=false;return true;
    }
};
} // namespace roots::rax2::prompt
