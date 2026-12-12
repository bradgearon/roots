#pragma once
#include "memory-fabric.h"

namespace roots::memory {
// One logical address, multiple independently allocated backing regions.
// Segments need not be physically adjacent. Native consumers must use
// visit_spans, never assume a single GPU buffer or virtual pointer.
class segmented_allocation final : public allocation {
    std::shared_ptr<provider> owner_;
    bytes size_,segment_;
    std::vector<std::unique_ptr<allocation>> parts_;
public:
    segmented_allocation(std::shared_ptr<provider> p,bytes n,bytes segment)
        :owner_(std::move(p)),size_(n),segment_(segment){
        if(!owner_||!n||!segment_)throw std::invalid_argument("segment configuration");
        const bytes count=1+(n-1)/segment_;
        if(count>65536)throw std::length_error("too many segments");
        parts_.reserve(host_size(count));
        for(bytes at=0;at<n;){
            const auto k=std::min(segment_,n-at);
            auto a=owner_->allocate(k);if(!a)throw std::runtime_error("segment allocation failed");
            parts_.push_back(std::move(a));at+=k;
        }
    }
    segmented_allocation(const segmented_allocation&)=delete;
    segmented_allocation& operator=(const segmented_allocation&)=delete;
    std::size_t segment_count() const noexcept{return parts_.size();}
    void visit_spans(bytes o,bytes n,const span_visitor& visit) override {
        check_range(size_,o,n);
        while(n){
            const auto i=host_size(o/segment_),within=o%segment_;
            const auto k=std::min(n,segment_-within);
            parts_[i]->visit_spans(within,k,visit);o+=k;n-=k;
        }
    }
    void read(bytes o,void* dst,std::size_t n) override {
        auto* p=static_cast<unsigned char*>(dst);
        visit_spans(o,n,[&](allocation& a,bytes at,bytes k){a.read(at,p,host_size(k));p+=host_size(k);});
    }
    void write(bytes o,const void* src,std::size_t n) override {
        auto* p=static_cast<const unsigned char*>(src);
        visit_spans(o,n,[&](allocation& a,bytes at,bytes k){a.write(at,p,host_size(k));p+=host_size(k);});
    }
    // A pointer is only valid within a single backing segment. No mapping
    // of a logical cross-segment range is possible.
    void* mapped_write(bytes o,bytes n) override {
        check_range(size_,o,n);
        if(!n||n>segment_-o%segment_)return nullptr;
        return parts_[host_size(o/segment_)]->mapped_write(o%segment_,n);
    }
    void finish_mapped_write() noexcept override {
        for(auto& a:parts_)a->finish_mapped_write();
    }
    // Default copy_from=false: fabric handles bounded staging and
    // backwards overlapping copies across logical boundaries correctly.
};
class segmented_provider final : public provider {
    std::shared_ptr<provider> backing_;
    bytes segment_;
public:
    explicit segmented_provider(std::shared_ptr<provider> p,bytes segment=1ull<<30)
        :backing_(std::move(p)),segment_(segment){
        if(!backing_||!segment_)throw std::invalid_argument("segment configuration");
    }
    address_space space() const noexcept override{return backing_->space();}
    std::unique_ptr<allocation> allocate(bytes n) override {
        return std::make_unique<segmented_allocation>(backing_,n,segment_);
    }
    bytes trim() override{return backing_->trim();}
};
}
