#pragma once
#include "memory-fabric.h"
#include <list>
#include <iterator>
namespace roots::memory {
struct arena_usage {bytes reserved,live,budget;std::size_t slabs;};
namespace arena_detail {
struct block {bytes offset,size;bool free=true;};
struct slab {
    std::shared_ptr<provider> owner;
    std::unique_ptr<allocation> data;
    std::mutex mutex;
    std::list<block> blocks;
    bytes capacity;
    slab(std::shared_ptr<provider> p,bytes n):owner(std::move(p)),data(owner->allocate(n)),capacity(n) {
        if(!data)throw std::runtime_error("arena backing allocation failed");
        blocks.push_back({0,n,true});
    }
};
}
class arena_slice final : public allocation {
    using iterator=std::list<arena_detail::block>::iterator;
    std::shared_ptr<arena_detail::slab> slab_;
    iterator block_;
    const bytes offset_,size_;
    friend class arena_provider;
    arena_slice(std::shared_ptr<arena_detail::slab> s,iterator b,bytes n):slab_(std::move(s)),block_(b),offset_(b->offset),size_(n){}
public:
    ~arena_slice() override {
        std::lock_guard<std::mutex> lock(slab_->mutex);
        auto& list=slab_->blocks;block_->free=true;
        auto next=std::next(block_);
        if(next!=list.end()&&next->free){block_->size+=next->size;list.erase(next);}
        if(block_!=list.begin()){auto prev=std::prev(block_);if(prev->free){prev->size+=block_->size;list.erase(block_);}}
    }
    arena_slice(const arena_slice&)=delete;
    arena_slice& operator=(const arena_slice&)=delete;
    void read(bytes o,void* p,std::size_t n) override {
        check_range(size_,o,n);std::lock_guard<std::mutex> lock(slab_->mutex);slab_->data->read(offset_+o,p,n);
    }
    void write(bytes o,const void* p,std::size_t n) override {
        check_range(size_,o,n);std::lock_guard<std::mutex> lock(slab_->mutex);slab_->data->write(offset_+o,p,n);
    }
    bool copy_from(allocation& a,bytes src,bytes dst,bytes n) override {
        auto* s=dynamic_cast<arena_slice*>(&a);if(!s)return false;
        check_range(s->size_,src,n);check_range(size_,dst,n);
        if(slab_==s->slab_){std::lock_guard<std::mutex> lock(slab_->mutex);return slab_->data->copy_from(*slab_->data,s->offset_+src,offset_+dst,n);}
        std::scoped_lock lock(slab_->mutex,s->slab_->mutex);
        return slab_->data->copy_from(*s->slab_->data,s->offset_+src,offset_+dst,n);
    }
    // Trusted caller owns this slice exclusively until native work ends.
    void* mapped_write(bytes o,bytes n) override {check_range(size_,o,n);return slab_->data->mapped_write(offset_+o,n);}
    void finish_mapped_write() noexcept override {slab_->data->finish_mapped_write();}
    allocation& backing() noexcept {return *slab_->data;}
    bytes base_offset() const noexcept {return offset_;}
};
class arena_provider final : public provider {
    std::shared_ptr<provider> backing_;
    bytes slab_size_,budget_,alignment_,reserved_=0;
    mutable std::mutex mutex_;
    std::vector<std::shared_ptr<arena_detail::slab>> slabs_;
    bytes aligned(bytes n) const {
        if(!n||n>UINT64_MAX-(alignment_-1))throw std::length_error("arena size");
        return ((n+alignment_-1)/alignment_)*alignment_;
    }
    std::unique_ptr<allocation> take(const std::shared_ptr<arena_detail::slab>& s,bytes n,bytes padded) {
        std::lock_guard<std::mutex> lock(s->mutex);
        for(auto i=s->blocks.begin();i!=s->blocks.end();++i){
            if(!i->free||i->size<padded)continue;
            if(i->size>padded){s->blocks.insert(std::next(i),{i->offset+padded,i->size-padded,true});i->size=padded;}
            try {
                auto a=std::unique_ptr<allocation>(new arena_slice(s,i,n));
                i->free=false;return a;
            } catch(...) {
                auto next=std::next(i);if(next!=s->blocks.end()&&next->free){i->size+=next->size;s->blocks.erase(next);}throw;
            }
        }
        return {};
    }
public:
    arena_provider(std::shared_ptr<provider> p,bytes slab_size,bytes budget,bytes alignment=4096)
        :backing_(std::move(p)),slab_size_(slab_size),budget_(budget),alignment_(alignment){
        if(!backing_||!alignment_||!slab_size_||slab_size_%alignment_||budget_<slab_size_)throw std::invalid_argument("arena configuration");
    }
    address_space space() const noexcept override{return backing_->space();}
    std::unique_ptr<allocation> allocate(bytes n) override {
        std::lock_guard<std::mutex> lock(mutex_);const auto padded=aligned(n);
        for(auto& s:slabs_)if(auto a=take(s,n,padded))return a;
        auto cap=std::max(slab_size_,padded);if(cap>budget_-reserved_)throw std::length_error("arena reserved budget");
        auto s=std::make_shared<arena_detail::slab>(backing_,cap);slabs_.push_back(s);reserved_+=cap;
        return take(s,n,padded);
    }
    arena_usage stats() const {
        std::lock_guard<std::mutex> lock(mutex_);bytes live=0;
        for(auto& s:slabs_){std::lock_guard<std::mutex> inner(s->mutex);for(auto& b:s->blocks)if(!b.free)live+=b.size;}
        return {reserved_,live,budget_,slabs_.size()};
    }
    bytes trim() override {
        std::lock_guard<std::mutex> lock(mutex_);bytes released=0;
        for(auto i=slabs_.begin();i!=slabs_.end();){
            auto s=*i;bool empty;{std::lock_guard<std::mutex> inner(s->mutex);empty=std::all_of(s->blocks.begin(),s->blocks.end(),[](const auto& b){return b.free;});}
            if(empty){released+=s->capacity;i=slabs_.erase(i);}else ++i;
        }
        reserved_-=released;return released;
    }
};
inline allocation& backing_allocation(allocation& a,bytes& offset) {
    if(auto* s=dynamic_cast<arena_slice*>(&a)){offset+=s->base_offset();return backing_allocation(s->backing(),offset);}
    return a;
}
}
