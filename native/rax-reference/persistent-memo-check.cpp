#include "persistent-memo.h"
#include "projection-archive.h"
#include "operation-memo-layout.h"
#include "operation-owner-compaction.h"
#include "prompt-memo.h"
#include "ready-groups.h"
#include <set>
#include <chrono>
#include <iostream>
#include <source_location>
using namespace roots::rax2;
static void need(bool ok,const std::source_location& at=std::source_location::current()){
    if(!ok)throw std::runtime_error(std::string(at.file_name())+":"+std::to_string(at.line())+": cache regression");
}
int main()try{
    namespace fs=std::filesystem;
    const auto dir=fs::temp_directory_path()/("rax-persistence-check-"+std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count()));
    struct Cleanup{fs::path path;~Cleanup(){std::error_code e;fs::remove_all(path,e);}}cleanup{dir};
    constexpr std::size_t stride=64,slots=8;
    std::array<std::uint8_t,stride> one{},two{},three{};
    one.fill(17);two.fill(29);three.fill(43);
    const std::vector<std::int32_t> tokens{1,2,3},tokens2{7,8,9};
    const std::vector<std::uint8_t> kv{42,33,19,11},kv2{1,3,5,7,9};
    ready::Groups learner(2,true);
    std::uint32_t from[]={0,1,2,3,4,5,6,7},to[]={40,41,42,43,44,45,46,47};
    learner.begin();
    for(unsigned t=0;t<12;++t){learner.observe(0,from,8);learner.observe(1,to,8);}
    learner.finish();
    {
        persist::Store writer(dir,slots,stride,1024,learner.profile_bytes());
        need(writer.operation(0,one.data())&&writer.operation(5,two.data()));
        need(writer.operation(0,three.data())); // latest version wins
        need(writer.op_submitted()==3);
        need(writer.kv(tokens,kv.data(),kv.size())&&writer.kv(tokens2,kv2.data(),kv2.size()));
        need(writer.profile(learner.profile()));
        // A new mapped epoch can restore the same table while its owner
        // remains alive, without waiting for Store destruction.
        std::array<std::uint8_t,slots*stride> live_restore{};
        writer.restore_operations(live_restore.data());
        need(writer.op_restored()==2&&writer.op_saved()==3);
        need(std::equal(three.begin(),three.end(),live_restore.begin()));
        need(std::equal(two.begin(),two.end(),live_restore.begin()+5*stride));
    } // flush and close before reopening
    {
        persist::Store reader(dir,slots,stride,1024,learner.profile_bytes());
        std::array<std::uint8_t,slots*stride> restored{};
        reader.restore_operations(restored.data());
        need(reader.op_restored()==2);
        need(reader.operation_restore_report().indexed==2&&reader.operation_restore_report().rejected==0);
        need(std::equal(three.begin(),three.end(),restored.begin()));
        need(std::equal(two.begin(),two.end(),restored.begin()+5*stride));
        need(restored[stride]==0);
        prompt::MultiMemo memo(1024);
        reader.restore_kv(32,128,[&](const auto& input,std::size_t count,const auto* data,std::size_t n){
            if(!memo.prepare(input,count,n))return false;
            std::memcpy(memo.write_data(),data,n);return memo.commit(n);
        });
        need(reader.kv_restored()==2&&memo.entry_count()==2);
        need(memo.match({1,2,3,4})==3&&memo.state_size()==kv.size()&&memo.data()[0]==42);
        need(memo.match({7,8,9,10})==3&&memo.state_size()==kv2.size()&&memo.data()[0]==1);
        ready::Groups restored_profile(2,true);
        need(restored_profile.restore_profile(reader.restore_profile(restored_profile.profile_bytes())));
        need(restored_profile.heat()==learner.heat());
        restored_profile.begin();restored_profile.observe(0,from,8);restored_profile.observe(1,to,8);
        need(restored_profile.predict()[128+40]>0&&restored_profile.predict()[128+39]==0);
        restored_profile.finish();
    }
    // Restore a densely populated archive in large contiguous runs.
    // Empty slots must be cleared even when destination RAM is dirty.
    {
        constexpr std::size_t count=2048,record_bytes=4096;
        const auto root=dir/"bulk";
        std::vector<std::uint8_t> expected(count*record_bytes,0);
        std::size_t occupied=0;
        {
            persist::Store writer(root,count,record_bytes,0,0);
            for(std::size_t i=0;i<count;++i){
                if(i%101==0)continue;
                auto* row=expected.data()+i*record_bytes;
                std::fill(row,row+record_bytes,std::uint8_t(1+i%251));
                need(writer.operation(i,row,true));++occupied;
            }
            need(writer.op_submitted()==occupied);
        }
        {
            persist::Store reader(root,count,record_bytes,0,0);
            std::vector<std::uint8_t> actual(expected.size(),0xcc);
            reader.restore_operations(actual.data());
            const auto& report=reader.operation_restore_report();
            need(reader.op_restored()==occupied&&report.indexed==occupied&&report.rejected==0);
            // An empty slot only guarantees a cleared header; its body is
            // never read, so restore does not spend time zeroing it.
            for(std::size_t i=0;i<count;++i){
                const auto* a=actual.data()+i*record_bytes;const auto* e=expected.data()+i*record_bytes;
                need(std::equal(a,a+(i%101==0?4:record_bytes),e));
            }
            need(report.read_calls<occupied/10&&report.payload_read_bytes<=expected.size());
        }
    }
    // Runtime capacity changes must choose and pin the populated
    // compatible archive, not create a new sibling at the latest size.
    {
        const auto root=dir/"owners";
        const std::string id(64,'a');
        const auto rich=persist::operation_archive_path(root,{id,8});
        const auto sparse=persist::operation_archive_path(root,{id,16});
        {
            persist::Store writer(rich.parent_path(),8,stride,0,0,id,1234);
            need(writer.operation(0,one.data())&&writer.operation(5,two.data()));
        }
        {
            persist::Store writer(sparse.parent_path(),16,stride,0,0,id,1234);
            need(writer.operation(0,three.data()));
        }
        auto selected=persist::find_operation_owner(root,id,16,1234,1,stride,0);
        selected.compatibility=std::string(64,'b');
        need(selected&&selected.slots==8&&selected.identity==id);
        const auto locator=root/"owner.raxref";
        {
            persist::OperationOwner owner(locator);
            need(!owner.read());
            owner.pin(selected);
            bool refused=false;
            try{owner.pin({id,16,selected.compatibility});}catch(const std::exception&){refused=true;}
            need(refused&&owner.read().slots==8);
            owner.pin({id,8,std::string(64,'c')});
            need(owner.read().compatibility==std::string(64,'c')&&owner.read().identity==id&&owner.read().slots==8);
        }
        {
            persist::OperationOwner owner(locator);
            const auto pinned=owner.read();
            need(pinned.slots==8&&persist::operation_archive_path(root,pinned)==rich);
            persist::Store reader(rich.parent_path(),8,stride,0,0,id,1234);
            std::array<std::uint8_t,8*stride> restored{};
            reader.restore_operations(restored.data());
            need(reader.op_restored()==2&&restored[0]==17&&restored[5*stride]==29);
        }
    }
    // A legacy archive is only a read-only candidate stream. Geometry
    // mismatch is rejected; the caller decides numerical admission.
    {
        persist::LegacyOperations old(dir/"model.rax",0,slots,stride);
        need(bool(old));std::uint64_t compared=0;
        const auto inventory=old.inventory(0,slots);
        need(inventory.indexed==2&&inventory.readable==slots);
        const auto subset=old.inventory(1,slots);
        need(subset.indexed==1&&subset.readable==slots-1);
        need(old.inventory(slots,1).readable==0);
        need(old.visit([&](auto index,const auto& bytes){
            ++compared;return index==5&&std::equal(bytes.begin(),bytes.end(),two.begin());
        })==1&&compared==2);
        persist::LegacyOperations wrong(dir/"model.rax",1,slots,stride);need(!wrong);
    }
    // Simulate a torn write: corrupt payload while preserving header.
    {
        std::fstream f(dir/"model.rax",std::ios::binary|std::ios::in|std::ios::out);
        persist::IndexedArchive::Header header{};
        f.read(reinterpret_cast<char*>(header.data()),sizeof(header));
        need(bool(f)&&header[0]==persist::IndexedArchive::magic);
        f.seekp(std::streamoff(header[7]+4));char bad=0;f.write(&bad,1);need(bool(f));
    }
    {
        persist::Store reader(dir,slots,stride,1024,learner.profile_bytes());
        std::array<std::uint8_t,slots*stride> restored{};
        reader.restore_operations(restored.data());
        need(reader.op_restored()==1&&restored[0]==0&&restored[5*stride]==29);
        need(reader.operation_restore_report().indexed==2&&reader.operation_restore_report().rejected==1);
    }
    // Force several bounded restore blocks, contiguous runs, sparse slots
    // and corrupt records. Compare the pipelined restore to the serial
    // visitor and verify rejected records never overwrite the destination.
    {
        const auto folder=dir/"parallel";fs::create_directories(folder);
        const auto path=folder/"model.rax";
        constexpr std::size_t records=9000,record_bytes=64;
        const persist::Bytes good(record_bytes,23),invalid(record_bytes,0);
        const std::vector<std::uint64_t> occupied={0,1,2,4094,4095,4096,4097,8191,8192,8999};
        {
            persist::IndexedArchive archive(path,records,record_bytes,0,0);
            for(auto i:occupied)archive.operation(i,good);
            archive.operation(100,invalid); // checksum valid, validity word zero
            archive.flush();
        }
        {
            std::fstream f(path,std::ios::binary|std::ios::in|std::ios::out);
            persist::IndexedArchive::Header header{};
            f.read(reinterpret_cast<char*>(header.data()),sizeof(header));
            f.seekp(std::streamoff(header[7]+4096*record_bytes+4));
            char bad=0;f.write(&bad,1);need(bool(f));
        }
        {
            persist::IndexedArchive archive(path,records,record_bytes,0,0);
            persist::Bytes expected(records*record_bytes,0x5a),actual=expected;
            persist::IndexedArchive::RestoreReport serial{},parallel{};
            const auto visited=archive.visit_operations([&](auto i,const auto& bytes){
                std::memcpy(expected.data()+i*record_bytes,bytes.data(),bytes.size());return true;
            },&serial);
            const auto restored=archive.restore_operations(actual.data(),&parallel);
            need(visited==occupied.size()-1&&restored==visited);
            // Restore reads straight into the slab. Valid records must be
            // exact; every empty or rejected slot must read as invalid.
            for(std::size_t i=0;i<records;++i){
                const auto* a=actual.data()+i*record_bytes;
                const bool valid=i!=4096&&std::find(occupied.begin(),occupied.end(),i)!=occupied.end();
                std::uint32_t header=1;std::memcpy(&header,a,4);
                need(valid?std::equal(a,a+record_bytes,expected.data()+i*record_bytes):header==0);
            }
            need(parallel.indexed==occupied.size()+1&&parallel.rejected==2);
            need(serial.indexed==parallel.indexed&&serial.rejected==parallel.rejected&&
                serial.unreadable_index_words==parallel.unreadable_index_words);
        }
        std::cout<<"rax_parallel_operation_restore=validated sparse_and_corrupt_slots=yes exact_bytes=yes\n";
    }
    // Exercise variable-length bank rollover and bounded disk extent.
    {
        auto path=dir/"rollover.rax";
        {
            persist::IndexedArchive a(path,0,0,256,32,std::string(64,'a'),1234);
            for(unsigned i=1;i<=20;++i)a.kv(i,persist::Bytes(48,std::uint8_t(i)));
            a.profile(persist::Bytes(12,9));a.profile(persist::Bytes(12,10));a.flush();
            need(a.size()<=a.bound()&&a.kv_entries()==2);
        }
        {
            persist::IndexedArchive a(path,0,0,256,32,std::string(64,'a'),1234);
            std::vector<unsigned> values;
            a.visit_kv([&](const auto& x){values.push_back(x[0]);});
            need(values==std::vector<unsigned>({19,20}));
            need(a.restore_profile(32)==persist::Bytes(12,10));
        }
        bool rejected=false;
        try{persist::IndexedArchive wrong(path,0,0,256,32,std::string(64,'b'),1234);}
        catch(const std::runtime_error&){rejected=true;}
        need(rejected);
    }
    // Fresh sparse archive has no index allocation, which is normal.
    {
        const auto path=dir/"empty.rax";
        persist::IndexedArchive fresh(path,693888,64,0,0);
        persist::IndexedArchive::RestoreReport report{};
        need(fresh.visit_operations([](auto,const auto&){return true;},&report)==0);
        need(report.indexed==0&&report.rejected==0&&report.unreadable_index_words==0);
    }
    fs::remove(dir/"empty.rax");
    // Legacy hint import uses no exact records and checks source size,
    // geometry, payload checksum and nonempty routing heat.
    {
        const auto legacy=dir/"legacy"/"model.rax";
        fs::create_directories(legacy.parent_path());
        {
            persist::IndexedArchive a(legacy,8,64,0,learner.profile_bytes(),std::string(64,'c'),12345);
            a.profile(learner.profile());a.flush();
        }
        need(persist::legacy_routing_profile(legacy,12345,learner.profile_bytes())==learner.profile());
        need(persist::legacy_routing_profile(legacy,12346,learner.profile_bytes()).empty());
        auto old=persist::recover_legacy_routing(dir,12345,learner.profile_bytes());
        need(old.path==legacy&&old.data==learner.profile());
        // Reopen independent profile archive with no operation geometry.
        auto routing=dir/"routing-v2"/"profile";
        {
            persist::Store w(routing,0,0,0,learner.profile_bytes(),std::string(64,'d'),12345);
            need(w.profile(old.data,true));
        }
        {
            persist::Store r(routing,0,0,0,learner.profile_bytes(),std::string(64,'d'),12345);
            need(r.restore_profile(learner.profile_bytes())==learner.profile());
        }
    }
    // Persist actual operation ABI records, not just arbitrary bytes.
    {
        namespace om=roots::rax2::operation_memo;
        constexpr unsigned nx=8,ni=2,ny=4,count=7;
        const auto words=om::record_words(nx,ni,ny),bytes=words*4;
        std::vector<std::uint32_t> record(words),live(count*words),restored(count*words);
        const std::uint32_t x[nx]={0x80000000u,1,2,3,4,5,6,7},ids[ni]={2,1};
        record[0]=om::fingerprint(x,nx,ids,ni);
        for(unsigned i=0;i<nx+ni;++i)record[i+1]=om::key_word(x,nx,ids,i);
        for(unsigned i=0;i<ny;++i)record[1+nx+ni+i]=0x3f800000u+i;
        unsigned at=count;
        need(om::import_record(live.data(),count,words,record.data(),nx,ni,at));
        const auto cache=dir/"exact";
        {
            persist::Store w(cache,count,bytes,0,0);
            need(w.operation(at,live.data()+at*words,true));
            live[at*words+1]=0; // queued snapshot must remain immutable
        }
        {
            persist::Store r(cache,count,bytes,0,0);
            r.restore_operations(restored.data());
            need(r.op_restored()==1&&r.operation_restore_report().rejected==0);
            need(std::equal(record.begin(),record.end(),restored.begin()+at*words));
        }
        std::vector<std::uint32_t> metadata(count*2,0xffffffffu);
        om::restore_metadata(reinterpret_cast<const std::uint8_t*>(restored.data()),count,bytes,metadata.data());
        for(unsigned i=0;i<count;++i){
            need(metadata[count+i]==(i==at?record[0]:0));
            need(metadata[i]==(i==at?om::key_priority(record[0]):0));
        }
        std::vector<std::uint32_t> resized(13*words);
        unsigned dest=13;
        need(om::import_record(resized.data(),13,words,restored.data()+at*words,nx,ni,dest));
        need(std::equal(record.begin(),record.end(),resized.begin()+dest*words));
        need(!om::import_record(resized.data(),13,words,record.data(),nx,ni,dest));
        std::cout<<"rax_exact_archive=validated immutable_snapshot=yes directory_restore=yes capacity_import=yes\n";
    }
    // Grow a saturated persistent owner without losing any old key,
    // changing its model identity, or mutating the source archive.
    {
        namespace om=roots::rax2::operation_memo;
        constexpr unsigned nx=8,ni=2,ny=4,old_slots=556,new_slots=2224,layers=2;
        const auto words=om::record_words(nx,ni,ny),stride=words*4;
        const auto root=dir/"owner-growth";
        const persist::OperationOwnerRef source{std::string(64,'e'),old_slots,std::string(64,'f')};
        const auto old_path=persist::operation_archive_path(root,source);
        fs::create_directories(old_path.parent_path());
        std::vector<std::vector<std::uint32_t>> expected;
        {
            persist::IndexedArchive old(old_path,layers*old_slots,stride,0,0,source.identity,1234);
            for(unsigned layer=0;layer<layers;++layer){
                std::vector<std::uint32_t> table(old_slots*words);
                unsigned inserted=0;
                for(unsigned k=0;inserted<old_slots&&k<old_slots*100;++k){
                    std::uint32_t x[nx]={k,layer,2,3,4,5,6,7},ids[ni]={1,2};
                    std::vector<std::uint32_t> record(words);
                    record[0]=om::fingerprint(x,nx,ids,ni);
                    for(unsigned i=0;i<nx+ni;++i)record[i+1]=om::key_word(x,nx,ids,i);
                    for(unsigned i=0;i<ny;++i)record[1+nx+ni+i]=layer*100+k*4+i;
                    unsigned dest=0;
                    if(!om::import_record(table.data(),old_slots,words,record.data(),nx,ni,dest,om::preserve_admission))continue;
                    persist::Bytes data(stride);std::memcpy(data.data(),record.data(),stride);
                    old.operation(layer*old_slots+dest,data);
                    expected.push_back(std::move(record));++inserted;
                }
                need(inserted==old_slots);
            }
            old.flush();
            const auto inventory=old.operation_inventory();
            need(inventory.indexed==layers*old_slots&&inventory.readable==layers*old_slots);
        }
        const std::vector<std::pair<unsigned,unsigned>> geometry(layers,{nx,ni});
        const auto grown=persist::grow_operation_owner(root,source,new_slots,layers,stride,geometry,0,1234);
        need(grown.identity==source.identity&&grown.slots==new_slots&&fs::is_regular_file(old_path));
        {
            persist::IndexedArchive target(persist::operation_archive_path(root,grown),layers*new_slots,stride,0,0,grown.identity,1234);
            std::vector<std::uint32_t> actual(layers*new_slots*words);
            need(target.restore_operations(actual.data())==expected.size());
            for(const auto& record:expected){
                const auto layer=record[2];
                unsigned dest=0;
                // Reimport must find the same exact key already present.
                need(!om::import_record(actual.data()+layer*new_slots*words,new_slots,words,record.data(),
                    nx,ni,dest,om::preserve_admission));
                bool found=false;
                for(unsigned i=0;i<new_slots;++i)
                    if(std::equal(record.begin(),record.end(),actual.begin()+(layer*new_slots+i)*words))found=true;
                need(found);
            }
        }
        {
            persist::IndexedArchive old(old_path,layers*old_slots,stride,0,0,source.identity,1234);
            need(old.visit_operations([](auto,const auto&){return true;})==expected.size());
        }
        std::cout<<"rax_operation_growth=validated exact_records_retained=yes source_retained=yes\n";
        // Automatic trim: reused records survive first, the table keeps
        // room for new work, and the larger source is left untouched.
        {
            const auto count=std::size_t(layers)*old_slots;
            std::vector<std::uint32_t> heat(count*2);
            std::set<std::pair<unsigned,unsigned>> reused;
            {
                persist::IndexedArchive old(old_path,count,stride,0,0,source.identity,1234);
                persist::Bytes data;std::vector<std::uint32_t> record(words);
                for(std::size_t i=0;i<count;++i){
                    need(old.read_operation(i,data));std::memcpy(record.data(),data.data(),stride);
                    heat[count+i]=record[0];
                    if(i%7==0){heat[i]=om::repeat_bit|om::key_priority(record[0]);reused.insert({record[2],record[1]});}
                }
            }
            {
                auto hp=old_path;hp+=".heat";std::ofstream f(hp,std::ios::binary|std::ios::trunc);
                const std::array<std::uint64_t,2> header{0x3154414548584152ull,count};
                f.write(reinterpret_cast<const char*>(header.data()),sizeof(header));
                f.write(reinterpret_cast<const char*>(heat.data()),std::streamsize(heat.size()*4));
            }
            constexpr unsigned small=280,keep=168;
            const auto trimmed=persist::compact_operation_owner(root,source,small,layers,stride,geometry,0,1234,keep);
            need(trimmed.slots==small&&trimmed.identity==source.identity&&fs::is_regular_file(old_path));
            persist::IndexedArchive target(persist::operation_archive_path(root,trimmed),layers*small,stride,0,0,trimmed.identity,1234);
            std::array<unsigned,layers> kept{};
            target.visit_operations([&](std::uint64_t index,const auto& data){
                std::vector<std::uint32_t> record(words);std::memcpy(record.data(),data.data(),stride);
                need(index/small==record[2]);++kept[record[2]];reused.erase({record[2],record[1]});return true;
            });
            need(kept[0]==keep&&kept[1]==keep&&reused.empty());
            std::cout<<"rax_operation_trim=validated reused_retained=yes headroom=yes source_retained=yes\n";
        }
    }
    // A logical reference store crosses the old 4096-slot archive boundary
    // without invalidating legacy shard zero or requiring a format migration.
    {
        const auto folder=dir/"projection-shards";fs::create_directories(folder);
        const auto path=folder/"tensor.rax";const std::string identity(64,'a');
        const unsigned boundary=projection::ProjectionArchive::max_slots;
        {
            projection::ProjectionArchive archive(identity);
            projection::ProjectionArchive::Batch batch;
            batch.path=path;batch.words=4;batch.slots={0,boundary-1,boundary,2*boundary+9};
            for(unsigned slot:batch.slots)for(unsigned i=0;i<16;++i)batch.records.push_back(std::uint8_t(slot+i));
            archive.submit(std::move(batch));
        }
        {
            projection::ProjectionArchive archive(identity);
            std::vector<std::uint64_t> seen;
            archive.restore(path,4,[&](std::uint64_t slot,const auto& bytes){
                need(bytes.size()==16);
                for(unsigned i=0;i<16;++i)need(bytes[i]==std::uint8_t(slot+i));
                seen.push_back(slot);return true;
            });
            std::sort(seen.begin(),seen.end());
            need(seen==std::vector<std::uint64_t>{0,boundary-1,boundary,2*boundary+9});
        }
        std::cout<<"rax_projection_archive_shards=passed legacy_and_extended_slots=yes\n";
    }
    std::size_t files=0;
    for(const auto& entry:fs::directory_iterator(dir))if(entry.is_regular_file())++files;
    need(files==2); // model.rax plus independent rollover test archive; no sidecars
    std::cout<<"rax_persistent_memo_validated=yes restart=yes exact_bytes=yes torn_record_rejected=yes profile=yes\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
