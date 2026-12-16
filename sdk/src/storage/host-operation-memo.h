#pragma once
// Exact memo for deterministic host-visible operations (e.g. graph boundary,
// text projection). Same RAX record header, archive and reuse semantics as
// the device adapter; never a whole request/response cache.
#include "projection-archive.h"
#include "../../../native/rax-reference/generic-operation-memo.h"
#include "../../../native/rax-reference/operation-memo-layout.h"
#include <map>
#include <limits>
namespace roots::rax2::projection {
class HostOperationMemo {
    struct Record {std::vector<std::uint32_t> words;unsigned score=1;};
    struct Table {unsigned nx,ny;fs::path path;std::vector<std::unique_ptr<Record>> records;};
    using Shape=std::pair<unsigned,unsigned>;
    fs::path dir_;
    std::size_t budget_,used_=0;
    std::map<Shape,Table> tables_;
    ProjectionArchive archive_;
    std::uint64_t lookups_=0,hits_=0,restored_=0,slots_=0;
    static constexpr unsigned tensor=1,op=3;
    static unsigned hash(const std::uint32_t* x,unsigned nx,unsigned ny){
        unsigned h=0;for(unsigned i=0;i<nx;++i)h^=operation_memo::mix(x[i],i);
        h^=operation_memo::mix(tensor,nx)^operation_memo::mix(op,nx+1)^
            operation_memo::mix(ny,nx+2)^operation_memo::mix(nx,nx+3);
        return h?h:1;
    }
    static std::size_t words(unsigned nx,unsigned ny){
        return std::size_t(generic_memo::header_words)+nx+ny;
    }
    static bool valid(const std::uint32_t* r,unsigned nx,unsigned ny){
        return r[0]&&r[1]==tensor&&r[2]==op&&r[3]==nx&&r[4]==ny&&
               r[0]==hash(r+generic_memo::header_words,nx,ny);
    }
    Table& table(unsigned nx,unsigned ny){
        if(!nx||!ny||words(nx,ny)>persist::IndexedArchive::max_payload/4)
            throw std::invalid_argument("RAX host operation extent");
        Shape key{nx,ny};
        auto at=tables_.find(key);if(at!=tables_.end())return at->second;
        Table t{nx,ny,dir_/(std::to_string(nx)+"-"+std::to_string(ny)+".rax"),{}};
        const auto extent=words(nx,ny);
        archive_.restore(t.path,unsigned(extent),[&](std::uint64_t index,const persist::Bytes& raw){
            const auto n=extent*4;
            if(n>budget_-used_)return false;
            auto rec=std::make_unique<Record>();rec->words.resize(extent);
            std::memcpy(rec->words.data(),raw.data(),n);
            if(valid(rec->words.data(),nx,ny)){
                if(t.records.size()<=index)t.records.resize(std::size_t(index)+1);
                t.records[std::size_t(index)]=std::move(rec);used_+=n;++restored_;++slots_;
            }
            return true;
        });
        return tables_.emplace(key,std::move(t)).first->second;
    }
public:
    HostOperationMemo(fs::path dir,std::string identity,std::size_t budget):
        dir_(std::move(dir)),budget_(budget),archive_(std::move(identity)){
        fs::create_directories(dir_);
    }
    bool lookup(const std::vector<std::uint32_t>& input,unsigned ny,std::vector<std::uint32_t>& output){
        const auto nx=unsigned(input.size());auto& t=table(nx,ny);const auto fp=hash(input.data(),nx,ny);++lookups_;
        for(auto& rec:t.records)if(rec&&rec->words[0]==fp&&
           std::equal(input.begin(),input.end(),rec->words.begin()+generic_memo::header_words)){
            if(rec->score<15)++rec->score;
            const auto at=rec->words.begin()+generic_memo::header_words+nx;
            output.assign(at,at+ny);++hits_;return true;
        }
        return false;
    }
    void save(const std::vector<std::uint32_t>& input,const std::vector<std::uint32_t>& output){
        const auto nx=unsigned(input.size()),ny=unsigned(output.size());
        auto& t=table(nx,ny);const auto extent=words(nx,ny),n=extent*4;
        const auto fp=hash(input.data(),nx,ny);
        unsigned slot=ProjectionArchive::max_slots,empty=slot;
        for(unsigned i=0;i<t.records.size();++i){
            const auto& rec=t.records[i];
            if(!rec){if(empty==ProjectionArchive::max_slots)empty=i;continue;}
            if(rec->words[0]==fp&&std::equal(input.begin(),input.end(),rec->words.begin()+generic_memo::header_words))
                return;
            if(slot==ProjectionArchive::max_slots||rec->score<t.records[slot]->score)slot=i;
        }
        // Allocate only actual records. Capacity grows until byte pressure;
        // when full, decay frequency and replace the least reused operation.
        if(n<=budget_-used_&&(empty!=ProjectionArchive::max_slots||t.records.size()<ProjectionArchive::max_slots)){
            slot=empty!=ProjectionArchive::max_slots?empty:unsigned(t.records.size());
            if(slot==t.records.size())t.records.emplace_back();
            used_+=n;++slots_;
        }else{
            if(slot==ProjectionArchive::max_slots)return;
            for(auto& rec:t.records)if(rec&&rec->score)--rec->score;
        }
        auto rec=std::make_unique<Record>();rec->words.resize(extent);
        rec->words[0]=fp;rec->words[1]=tensor;rec->words[2]=op;rec->words[3]=nx;rec->words[4]=ny;
        auto at=std::copy(input.begin(),input.end(),rec->words.begin()+generic_memo::header_words);
        std::copy(output.begin(),output.end(),at);
        ProjectionArchive::Batch batch;batch.path=t.path;batch.words=unsigned(extent);
        batch.slots.push_back(slot);batch.records.resize(n);
        std::memcpy(batch.records.data(),rec->words.data(),n);
        archive_.submit(std::move(batch));t.records[slot]=std::move(rec);
    }
    std::array<std::uint64_t,8> stats()const{
        archive_.ensure_healthy();
        return {lookups_,hits_,used_,slots_,restored_,archive_.saved(),tables_.size(),budget_};
    }
};
} // namespace roots::rax2::projection
