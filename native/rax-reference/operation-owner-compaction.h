#pragma once
#include "persistent-memo.h"
#include "operation-memo-layout.h"
#include <tuple>
namespace roots::rax2::persist {
// Caller owns the exclusive model owner lock. Create a smaller sibling
// and publish only after all checksum-verified records have been written.
// Never remove or modify the source archive.
inline OperationOwnerRef compact_operation_owner(const fs::path& root,
        const OperationOwnerRef& source,unsigned slots,std::size_t projections,
        std::size_t stride,const std::vector<std::pair<unsigned,unsigned>>& geometry,std::uint64_t profile_bytes,
        std::uint64_t source_bytes,unsigned keep=UINT32_MAX){
    // `keep` leaves room for new work after an automatic trim. Records
    // are taken in reuse order: repeated first, then recent, then the
    // ones that had to fetch an expert from RAM, then the rest.
    namespace om=roots::rax2::operation_memo;
    if(!keep||!source||!slots||slots>=source.slots||!projections||!stride||stride%4||
        geometry.size()!=projections||projections>SIZE_MAX/source.slots||slots>SIZE_MAX/stride||
        projections>SIZE_MAX/8/slots)
        throw std::invalid_argument("RAX compact geometry");
    OperationOwnerRef result{source.identity,slots,source.compatibility};
    const auto old_path=operation_archive_path(root,source);
    const auto new_path=operation_archive_path(root,result);
    if(fs::exists(new_path)){
        // A previous migration may have published its complete archive
        // but not yet switched the locator (e.g. interrupted startup).
        IndexedArchive existing(new_path,projections*std::uint64_t(slots),stride,0,profile_bytes,
            source.identity,source_bytes);
        if(existing.packaged())throw std::runtime_error("compact destination is packaged");
        bool found=false;
        existing.visit_operations([&](std::uint64_t,const Bytes&){found=true;return false;});
        if(!found)throw std::runtime_error("compact destination has no valid operations");
        std::cout<<"rax_operation_compact_reuse=yes path="<<new_path<<std::endl;
        return result;
    }
    fs::create_directories(new_path.parent_path());
    auto temp=new_path;temp+=".compacting";
    if(fs::exists(temp))throw std::runtime_error("unfinished compact archive exists; inspect or remove it before retry");
    struct Cleanup{fs::path p;~Cleanup(){std::error_code ec;fs::remove(p,ec);}} cleanup{temp};
    const auto old_count=projections*std::size_t(source.slots);
    std::vector<std::uint32_t> heat;
    if(old_count<=SIZE_MAX/8){
        auto hp=old_path;hp+=".heat";std::ifstream f(hp,std::ios::binary);
        std::array<std::uint64_t,2> hdr{};
        if(f.read(reinterpret_cast<char*>(hdr.data()),sizeof(hdr))&&
            hdr[0]==0x3154414548584152ull&&hdr[1]==old_count){
            heat.resize(old_count*2);
            if(!f.read(reinterpret_cast<char*>(heat.data()),std::streamsize(heat.size()*4)))heat.clear();
        }
    }
    std::uint64_t imported=0,inspected=0;
    const auto new_count=projections*std::size_t(slots);
    std::vector<std::uint32_t> new_heat(new_count*2,0);
    {
        IndexedArchive old(old_path,old_count,stride,0,profile_bytes,source.identity,source_bytes);
        IndexedArchive target(temp,new_count,stride,0,profile_bytes,result.identity,source_bytes);
        if(old.packaged())throw std::runtime_error("cannot compact packaged RAX archives");
        Bytes data;
        std::vector<std::uint32_t> record(stride/4),table(std::size_t(slots)*(stride/4));
        std::vector<unsigned> order(source.slots);
        for(std::size_t layer=0;layer<projections;++layer){
            std::fill(table.begin(),table.end(),0);
            for(unsigned i=0;i<source.slots;++i)order[i]=i;
            if(!heat.empty())std::stable_sort(order.begin(),order.end(),[&](unsigned a,unsigned b){
                const auto rank=[&](unsigned i){
                    const auto s=heat[layer*source.slots+i];
                    return std::tuple{(s&om::repeat_bit)!=0,
                        (s&om::priority_mask)?(4u-((s&om::age_mask)>>28)):0u,(s&om::costly_bit)!=0};
                };
                return rank(a)>rank(b);
            });
            unsigned added=0;
            for(auto slot:order){
                if(added==std::min(slots,keep))break;
                const auto at=layer*source.slots+slot;++inspected;
                if(!old.read_operation(at,data))continue;
                std::memcpy(record.data(),data.data(),stride);
                unsigned inserted=0;
                if(!om::import_record(table.data(),slots,stride/4,record.data(),geometry[layer].first,
                    geometry[layer].second,inserted,om::adaptive_admission))continue;
                const auto dest=layer*slots+inserted;
                target.operation(dest,data);++added;++imported;
                new_heat[new_count+dest]=record[0];
                new_heat[dest]=!heat.empty()&&heat[old_count+at]==record[0]?
                    heat[at]&~om::observed_bit:om::key_priority(record[0]);
            }
        }
        if(!imported)throw std::runtime_error("compact source contains no usable exact records");
        if(auto profile=old.restore_profile(profile_bytes);!profile.empty())target.profile(profile);
        target.flush();
    }
    fs::rename(temp,new_path);
    // The sidecar is advisory; archive validity does not depend on it.
    try{
        auto hp=new_path;hp+=".heat";std::ofstream f(hp,std::ios::binary|std::ios::trunc);
        const std::array<std::uint64_t,2> hdr{0x3154414548584152ull,new_count};
        f.write(reinterpret_cast<const char*>(hdr.data()),sizeof(hdr));
        f.write(reinterpret_cast<const char*>(new_heat.data()),std::streamsize(new_heat.size()*4));
    }catch(...){}
    std::cout<<"rax_operation_compacted=yes source_slots="<<source.slots<<" target_slots="<<slots
        <<" imported="<<imported<<" inspected="<<inspected<<" source_retained=yes old_path="<<old_path
        <<" new_path="<<new_path<<std::endl;
    return result;
}

// A growth migration is deliberately lossless. Rehash every validated
// source record into a new sibling using the same exact key geometry.
// The original remains untouched; the caller pins the new owner only
// after this function has published the completed archive.
inline OperationOwnerRef grow_operation_owner(const fs::path& root,
        const OperationOwnerRef& source,unsigned slots,std::size_t projections,
        std::size_t stride,const std::vector<std::pair<unsigned,unsigned>>& geometry,
        std::uint64_t profile_bytes,std::uint64_t source_bytes){
    namespace om=roots::rax2::operation_memo;
    if(!source||slots<=source.slots||!projections||!stride||stride%4||
        geometry.size()!=projections||projections>SIZE_MAX/source.slots||
        projections>SIZE_MAX/8/slots||projections>SIZE_MAX/8/source.slots||slots>SIZE_MAX/stride)
        throw std::invalid_argument("RAX growth geometry");
    const OperationOwnerRef result{source.identity,slots,source.compatibility};
    const auto old_path=operation_archive_path(root,source);
    const auto new_path=operation_archive_path(root,result);
    if(!fs::is_regular_file(old_path)||fs::exists(new_path))
        throw std::runtime_error("RAX growth source missing or destination already exists");
    fs::create_directories(new_path.parent_path());
    auto temp=new_path;temp+=".growing";
    if(fs::exists(temp))throw std::runtime_error("unfinished RAX growth archive exists");
    struct Cleanup{fs::path p;~Cleanup(){std::error_code ec;fs::remove(p,ec);}} cleanup{temp};
    const auto old_count=projections*std::size_t(source.slots);
    const auto new_count=projections*std::size_t(slots);
    std::vector<std::uint32_t> old_heat,new_heat(new_count*2,0);
    {
        auto hp=old_path;hp+=".heat";std::ifstream f(hp,std::ios::binary);
        std::array<std::uint64_t,2> header{};
        if(f.read(reinterpret_cast<char*>(header.data()),sizeof(header))&&
            header[0]==0x3154414548584152ull&&header[1]==old_count){
            old_heat.resize(old_count*2);
            if(!f.read(reinterpret_cast<char*>(old_heat.data()),std::streamsize(old_heat.size()*4)))old_heat.clear();
        }
    }
    const bool aligned=source.slots%om::max_ways==0&&slots%source.slots==0;
    std::uint64_t imported=0;
    {
        IndexedArchive old(old_path,projections*std::uint64_t(source.slots),stride,0,
            profile_bytes,source.identity,source_bytes);
        if(old.packaged())throw std::runtime_error("cannot grow packaged RAX archive");
        IndexedArchive target(temp,projections*std::uint64_t(slots),stride,0,
            profile_bytes,result.identity,source_bytes);
        const auto words=stride/4;
        // Bound migration scratch to one projection, never a second
        // whole-model mapped table. Flush each projection in slot order.
        std::vector<std::uint32_t> table(std::size_t(slots)*words),record(words);
        std::size_t layer=0;
        std::vector<unsigned> occupied;
        occupied.reserve(source.slots);
        const auto flush_layer=[&]{
            std::vector<Bytes> payloads;
            std::vector<IndexedArchive::OperationWrite> batch;
            payloads.reserve(occupied.size());batch.reserve(occupied.size());
            for(auto at:occupied){
                const auto* p=reinterpret_cast<const std::uint8_t*>(table.data()+std::size_t(at)*words);
                payloads.emplace_back(p,p+stride);
                batch.push_back({layer*std::uint64_t(slots)+at,&payloads.back()});
            }
            target.operations(batch);
            occupied.clear();std::fill(table.begin(),table.end(),0);
        };
        IndexedArchive::RestoreReport report{};
        const auto validated=old.visit_operations([&](std::uint64_t index,const Bytes& data){
            const auto next=std::size_t(index/source.slots);
            if(next!=layer){flush_layer();layer=next;}
            std::memcpy(record.data(),data.data(),stride);
            const auto [nx,ni]=geometry[layer];
            if(!nx||!ni||std::uint64_t(nx)+ni+1>=words||
                record[0]!=om::fingerprint(record.data()+1,nx,record.data()+1+nx,ni))
                throw std::runtime_error("RAX growth key geometry mismatch at source record "+std::to_string(index));
            unsigned dest=slots;
            if(aligned){
                std::uint32_t hash=0;
                for(unsigned j=0;j<nx+ni;++j)hash^=om::mix(record[1+j],j);
                dest=om::aligned_growth_slot(hash,unsigned(index%source.slots),source.slots,slots);
                if(dest<slots&&!table[std::size_t(dest)*words]){
                    std::memcpy(table.data()+std::size_t(dest)*words,record.data(),stride);
                }else{
                    throw std::runtime_error("RAX growth invalid source neighborhood at record "+std::to_string(index));
                }
            }else if(!om::import_record(table.data(),slots,words,record.data(),nx,ni,dest,om::preserve_admission)){
                throw std::runtime_error("RAX growth could not retain exact record "+std::to_string(index)+"; source preserved");
            }
            const auto at=layer*std::size_t(slots)+dest;
            new_heat[new_count+at]=record[0];
            new_heat[at]=!old_heat.empty()&&old_heat[old_count+std::size_t(index)]==record[0]?
                old_heat[std::size_t(index)]&~om::observed_bit:om::key_priority(record[0]);
            occupied.push_back(dest);++imported;return true;
        },&report);
        flush_layer();
        if(!imported||imported!=validated||imported!=report.indexed||
            report.rejected||report.unreadable_index_words)
            throw std::runtime_error("RAX growth incomplete source inventory; source preserved");
        if(auto profile=old.restore_profile(profile_bytes);!profile.empty())target.profile(profile);
        target.flush();
    }
    fs::rename(temp,new_path);
    // Preserve observed reuse information across capacity changes.
    // Heat remains advisory and is bound to each exact record fingerprint.
    try{
        auto hp=new_path;hp+=".heat";std::ofstream f(hp,std::ios::binary|std::ios::trunc);
        const std::array<std::uint64_t,2> header{0x3154414548584152ull,new_count};
        f.write(reinterpret_cast<const char*>(header.data()),sizeof(header));
        f.write(reinterpret_cast<const char*>(new_heat.data()),std::streamsize(new_heat.size()*4));
    }catch(...){}
    std::cout<<"rax_operation_grown=yes source_slots="<<source.slots<<" target_slots="<<slots
        <<" imported="<<imported<<" dropped=0 source_retained=yes relocation="<<(aligned?"aligned_neighborhood":"rehash")
        <<" old_path="<<old_path
        <<" new_path="<<new_path<<std::endl;
    return result;
}
}
