#pragma once
#include "kv-mesh-memo-record.h"
#include "persistent-memo.h"
#include "portable-sha256.h"
#include <cuda_runtime_api.h>
#include <vector>
#include <cmath>
#include <cstddef>
#include <memory>
namespace roots::rax2::kv_mesh::memo {
class Archive {
    Record* records_=nullptr;Stats* stats_=nullptr;
    unsigned slots_=0,cursor_=0;
    std::unique_ptr<persist::Store> store_;
    std::uint64_t restored_=0,queued_=0;
    static void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
    static unsigned bucket(const Digest& d,unsigned n){return ((d.words[0]^d.words[3]^d.words[7])%(n/ways))*ways;}
    static bool belongs(const Digest& d,unsigned n,unsigned slot){return bucket(d,n)==slot/ways*ways;}
    static bool valid(const Record& r){
        if(r.valid!=1||r.lock||r.dirty||!r.group||r.group>max_group||!r.width||r.width>max_width)return false;
        for(unsigned h=0;h<r.group;++h){
            const auto* s=r.state[h];
            if(!std::isfinite(s[1])||s[1]<0||s[1]>max_rows*1.0001f)return false;
            if(s[1]>0&&!std::isfinite(s[0]))return false;
            for(unsigned j=0;j<r.width;++j)if(!std::isfinite(s[2+j]))return false;
        }
        return true;
    }
    void release()noexcept{if(records_)cudaFree(records_);if(stats_)cudaFree(stats_);records_=nullptr;stats_=nullptr;}
public:
    Archive(const std::filesystem::path& root,const std::string& model,std::size_t budget){
        slots_=unsigned(std::min<std::size_t>(UINT32_MAX,budget/sizeof(Record)));
        slots_=slots_/ways*ways;
        if(!slots_)throw std::invalid_argument("native segment memo budget");
        const auto key=model+"|native-tma-recursive-v2-tree-4way|"+std::to_string(slots_)+"|"+std::to_string(sizeof(Record));
        roots::mobile::Sha256 sha;sha.add(key.data(),key.size());const auto id=sha.finish();
        try{
            check(cudaMalloc(reinterpret_cast<void**>(&records_),std::size_t(slots_)*sizeof(Record)));
            check(cudaMalloc(reinterpret_cast<void**>(&stats_),sizeof(Stats)));
            check(cudaMemset(stats_,0,sizeof(Stats)));
            std::vector<Record> records(slots_);
            store_=std::make_unique<persist::Store>(root/id,slots_,sizeof(Record),0,0,id,0);
            store_->visit_operations([&](std::uint64_t slot,const persist::Bytes& bytes){
                if(slot>=slots_||bytes.size()!=sizeof(Record))return true;
                Record r{};std::memcpy(&r,bytes.data(),sizeof(r));
                if(valid(r)&&belongs(r.key,slots_,unsigned(slot))){records[std::size_t(slot)]=r;++restored_;}
                return true;
            });
            check(cudaMemcpy(records_,records.data(),records.size()*sizeof(Record),cudaMemcpyHostToDevice));
            std::cout<<"rax_native_segment_memo=ready slots="<<slots_<<" bytes="<<std::size_t(slots_)*sizeof(Record)
                <<" restored="<<restored_<<" archive="<<(root/id).string()<<std::endl;
        }catch(...){release();throw;}
    }
    ~Archive(){try{checkpoint(true);}catch(...){}release();}
    Archive(const Archive&)=delete;Archive& operator=(const Archive&)=delete;
    Table table()const noexcept{return {records_,slots_,stats_};}
    Stats stats()const{Stats s{};check(cudaMemcpy(&s,stats_,sizeof(s),cudaMemcpyDeviceToHost));return s;}
    std::uint64_t restored()const noexcept{return restored_;}
    std::uint64_t queued()const noexcept{return queued_;}
    bool healthy()const noexcept{return store_&&!store_->failed();}
    void checkpoint(bool drain=false){
        if(!healthy()||!records_)return;
        check(cudaDeviceSynchronize());
        std::vector<unsigned> dirty(slots_);
        auto* flags=reinterpret_cast<unsigned char*>(records_)+offsetof(Record,dirty);
        check(cudaMemcpy2D(dirty.data(),sizeof(unsigned),flags,sizeof(Record),sizeof(unsigned),slots_,cudaMemcpyDeviceToHost));
        std::size_t budget=drain?SIZE_MAX:8ull*1024*1024;
        // Coalesce adjacent dirty records into bounded transfers, retaining
        // the cursor and dirty flags if persistence applies backpressure.
        constexpr unsigned max_run=64;
        std::vector<Record> batch;
        unsigned visited=0;
        bool blocked=false;
        while(visited<slots_&&budget>=sizeof(Record)&&!blocked){
            const auto slot=cursor_;
            if(!dirty[slot]){cursor_=(slot+1)%slots_;++visited;continue;}
            unsigned run=1;
            while(run<max_run&&run<slots_-visited&&slot+run<slots_&&dirty[slot+run]&&
                std::size_t(run+1)<=budget/sizeof(Record))++run;
            batch.resize(run);
            check(cudaMemcpy(batch.data(),records_+slot,std::size_t(run)*sizeof(Record),cudaMemcpyDeviceToHost));
            for(unsigned i=0;i<run;++i){
                auto& record=batch[i];const auto at=slot+i;record.dirty=0;
                if(valid(record)&&belongs(record.key,slots_,at)){
                    if(!store_->operation(at,&record,drain)){blocked=true;break;}
                    dirty[at]=0;++queued_;budget-=sizeof(Record);
                }
                cursor_=(at+1)%slots_;++visited;
            }
        }
        check(cudaMemcpy2D(flags,sizeof(Record),dirty.data(),sizeof(unsigned),sizeof(unsigned),slots_,cudaMemcpyHostToDevice));
    }
};
}
