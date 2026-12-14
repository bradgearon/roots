#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>
#include <stdexcept>

namespace roots::rax2::prompt {
// One model/context-local checkpoint. All keys are exact token sequences;
// no hashes, addresses, sampled tokens or answer bodies are cached.
class Memo {
    std::size_t limit_;
    std::vector<std::int32_t> prefix_;
    std::vector<std::uint8_t> state_;
    bool valid_=false;
public:
    explicit Memo(std::size_t limit):limit_(limit){}
    std::size_t limit()const noexcept{return limit_;}
    std::size_t bytes()const noexcept{return valid_?state_.size()+prefix_.size()*sizeof(std::int32_t):0;}
    std::size_t prefix_size()const noexcept{return valid_?prefix_.size():0;}
    void clear()noexcept{
        valid_=false;
        std::vector<std::int32_t>().swap(prefix_);
        std::vector<std::uint8_t>().swap(state_);
    }
    std::size_t match(const std::vector<std::int32_t>& input)const noexcept{
        // Always leave at least one live input token to regenerate logits.
        return valid_&&prefix_.size()<input.size()&&
            std::equal(prefix_.begin(),prefix_.end(),input.begin())?prefix_.size():0;
    }
    bool prepare(const std::vector<std::int32_t>& input,std::size_t count,std::size_t bytes){
        clear();
        if(!count||count>=input.size()||count>limit_/sizeof(std::int32_t)||!bytes||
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
    bool commit(std::size_t actual)noexcept{
        if(prefix_.empty()||!actual||actual!=state_.size()){clear();return false;}
        valid_=true;return true;
    }
};
} // namespace roots::rax2::prompt
