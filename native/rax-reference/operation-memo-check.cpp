#include "operation-memo-layout.h"
#include <algorithm>
#include <iostream>
#include <source_location>
#include <stdexcept>
#include <vector>
#include <utility>
using namespace roots::rax2::operation_memo;
static void need(bool ok,const std::source_location& at=std::source_location::current()){
    if(!ok)throw std::runtime_error(std::string(at.file_name())+":"+std::to_string(at.line())+": cache regression");
}
int main()try{
    constexpr unsigned nx=8,ni=2,ny=4;
    const auto words=record_words(nx,ni,ny);
    need(words==15&&slots_for(30*words*4*128,30,words)==128&&slots_for(0,30,words)==0);
    need(!record_words(0,ni,ny)&&record_words(nx,1025,ny)==1+nx+1025+ny);
    need(!record_words(UINT32_MAX,1,1)&&!record_words(1,UINT32_MAX,1));
    need(slots_for(30ull*words*4*8192,30,words)==8192);
    for(unsigned projections:{78u,128u,256u,513u,1024u,4096u}){
        const auto stride=record_words(2048,8,8*512);
        const auto budget=256ull*1024*1024;
        const auto slots=slots_for(budget,projections,stride);
        need(slots>0&&std::uint64_t(slots)*projections*stride*4<=budget);
        const auto planned=context_capacity(budget,budget,projections,stride,8192,true);
        need(planned.slots==slots&&!planned.pressure_limited);
    }
    need(slots_for(256ull*1024*1024,257,words)>0);
    need(slots_for(256ull*1024*1024,SIZE_MAX,words)==0);
    need(slots_for(UINT64_MAX,1,SIZE_MAX)==0);
    {
        const auto unit=std::uint64_t(78)*words*4;
        const auto a=context_capacity(128*unit,16384*unit,78,words,8192,true);
        need(a.slots==128&&a.target_slots==128&&!a.pressure_limited);
        const auto b=context_capacity(128*unit,4100*unit,78,words,131072,true);
        need(b.slots==128&&!b.pressure_limited);
        const auto c=context_capacity(128*unit,4097*unit,78,words,8192,true);
        need(c.slots==b.slots);
        const auto real=context_capacity(256ull*1024*1024,32ull*1024*1024*1024,78,6145,8192,true);
        need(real.slots>0&&std::uint64_t(real.slots)*78*6145*4<=256ull*1024*1024);
        const auto adaptive=context_capacity(128*unit,4097*unit,78,words,8192,false);
        need(adaptive.slots==4096&&adaptive.target_slots==16384&&adaptive.pressure_limited);
        const auto complete=context_capacity(128*unit,16384*unit,78,words,8192,false);
        need(complete.slots==16384&&complete.target_slots==16384&&!complete.pressure_limited);
        const auto fixed=context_capacity(128*unit,16384*unit,78,words,8192,true);
        need(fixed.slots==128&&!fixed.pressure_limited);
        need(context_capacity(128*unit,64*unit,78,words,8192,true).slots==128);
        need(!use_exact_memo(false,true,true)&&!use_exact_memo(true,false,false));
        need(use_exact_memo(true,false,true));
        // A 32k response, misses included, has no admission cutoff.
        for(unsigned token=0;token<32768;++token)need(use_exact_memo(true,true,false));
    }
    for(unsigned count:{1u,2u,3u,4u,5u,7u,158u,4096u,UINT32_MAX}){
        for(std::uint32_t h:{0u,1u,17u,UINT32_MAX}){
            const auto b=bucket(h,count);
            need(b.width&&b.width<=4&&b.first<count&&b.width<=count-b.first);
            const auto v=victim(h,b);need(v>=b.first&&v-b.first<b.width);
        }
    }
    {
        std::uint32_t scores[4]={0,0,0,0};
        for(unsigned i=0;i<8;++i)reward(scores,0);
        const Bucket b{0,4};
        for(unsigned i=0;i<4;++i){
            need(retained_victim(i,b,scores)!=0);
            need(scores[0]==7-i);
        }
        for(unsigned i=0;i<4;++i)retained_victim(i,b,scores);
        need(scores[0]==0);
    }
    {
        std::vector<std::uint32_t> source(words),dest(32*words);
        std::uint32_t x[nx]={4,7,11},ids[ni]={2,1};
        source[0]=fingerprint(x,nx,ids,ni);
        for(unsigned i=0;i<nx+ni;++i)source[1+i]=key_word(x,nx,ids,i);
        for(unsigned i=0;i<ny;++i)source[1+nx+ni+i]=17+i;
        unsigned at=0;need(import_record(dest.data(),32,words,source.data(),nx,ni,at));
        std::uint32_t h=0;for(unsigned i=0;i<nx+ni;++i)h^=mix(key_word(x,nx,ids,i),i);
        const auto b=bucket(h,32);
        need(at>=b.first&&at-b.first<b.width&&std::equal(source.begin(),source.end(),dest.begin()+at*words));
        need(!import_record(dest.data(),32,words,source.data(),nx,ni,at));
        source[0]^=1;need(!import_record(dest.data(),32,words,source.data(),nx,ni,at));
    }
    {
        // Actual production probe and admission helpers. A long novel
        // scan must not erase every exact candidate of a previous scan.
        constexpr unsigned slots=139;
        std::vector<unsigned> keys(slots),scores(slots);
        auto run=[&](unsigned base,unsigned length){
            unsigned hits=0;
            for(unsigned i=0;i<length;++i){
                const auto key=base+i+1, hash=mix(key,0);
                const auto priority=key_priority(hash);
                const auto bucket_=bucket(hash,slots);
                const auto width=probe_width(bucket_,slots,live_admission_mode(true));
                unsigned found=slots,empty=slots;
                for(unsigned way=0;way<width;++way){
                    const auto at=probe_slot(bucket_,way,slots);
                    if(keys[at]==key){found=at;break;}
                    if(!keys[at]&&empty==slots)empty=at;
                }
                if(found<slots){priority_reward(scores.data(),found,priority);++hits;continue;}
                const auto at=split_slot(bucket_,width,slots,empty,scores.data(),priority);
                if(at<slots){keys[at]=key;scores[at]=admitted_priority(priority);}
            }
            for(auto& score:scores)score=retire_priority(score);
            return hits;
        };
        need(run(0,1288)==0&&run(10000,1986)==0);
        const auto first=run(0,1288),second=run(10000,1986);
        need(first>=30&&second>=30);
        std::cout<<"rax_production_admission_replay=yes first_hits="<<first
            <<" second_hits="<<second<<'\n';
    }
    {
        // A saturated table must still learn most of a new prompt at once.
        constexpr unsigned slots=632;
        std::vector<unsigned> keys(slots),scores(slots);
        auto run=[&](unsigned base,unsigned length){
            unsigned hits=0;
            for(unsigned i=0;i<length;++i){
                const auto key=base+i+1,hash=mix(key,0),priority=key_priority(hash);
                const auto home=bucket(hash,slots);
                const auto width=probe_width(home,slots,live_admission_mode(true));
                unsigned found=slots,empty=slots;
                for(unsigned way=0;way<width;++way){
                    const auto at=probe_slot(home,way,slots);
                    if(keys[at]==key){found=at;break;}
                    if(!keys[at]&&empty==slots)empty=at;
                }
                if(found<slots){priority_reward(scores.data(),found,priority);++hits;continue;}
                const auto at=split_slot(home,width,slots,empty,scores.data(),priority);
                if(at<slots){keys[at]=key;scores[at]=admitted_priority(priority);}
            }
            for(auto& score:scores)score=retire_priority(score);
            return hits;
        };
        for(unsigned i=0;i<4;++i)need(run(100000*(i+1),900)==0);
        need(run(900000,350)==0);
        const auto replay=run(900000,350);
        need(replay>=175);
        std::cout<<"rax_saturated_admission_replay=yes hits="<<replay<<"/350\n";
    }
    {
        // Repeated long responses must retain decode candidates beyond
        // the initial prefix, even across alternating requests and a
        // restart. Use the exact production retention helpers.
        constexpr unsigned slots=139;
        std::vector<std::uint32_t> rank(slots),key(slots);
        auto access=[&](unsigned k){
            const auto hash=mix(k,0);const auto b=bucket(hash,slots);
            const auto priority=key_priority(hash);
            for(unsigned j=0;j<b.width;++j){
                const auto at=b.first+j;
                if(key[at]==k){priority_reward(rank.data(),at,priority);return true;}
            }
            unsigned at=slots;
            for(unsigned j=0;j<b.width;++j)if(!key[b.first+j]){at=b.first+j;break;}
            if(at==slots)at=admission_slot(hash,b,rank.data(),priority,slots);
            if(at<slots){key[at]=k;rank[at]=admitted_priority(priority);}
            return false;
        };
        auto run=[&](unsigned base,unsigned length){
            unsigned hits=0,late=0;
            for(unsigned i=0;i<length;++i)if(access(base+i+1)){++hits;if(i>=64)++late;}
            for(auto& score:rank)score=retire_priority(score);
            return std::pair<unsigned,unsigned>{hits,late};
        };
        need(run(0,1288).first==0&&run(10000,1986).first==0);
        const auto a=run(0,1288),b=run(10000,1986);
        need(a.second>=30&&b.second>=30);
        // Simulate exact record restore: score directory is reconstructed
        // from stable fingerprints, not request position or RAM capacity.
        for(unsigned i=0;i<slots;++i)rank[i]=key[i]?key_priority(mix(key[i],0)):0;
        const auto ar=run(0,1288),br=run(10000,1986);
        need(ar.second>=30&&br.second>=30);
        auto score=retire_priority(admitted_priority(key_priority(17)));
        need(score!=0);
        for(unsigned i=0;i<4;++i)score=retire_priority(score);
        need(score==0);
        auto hot=retire_priority(repeat_bit|observed_bit|key_priority(17));
        for(unsigned i=0;i<3;++i){hot=retire_priority(hot);need((hot&repeat_bit)!=0);}
        need(retire_priority(hot)==0);
        {
            const Bucket b{0,4};std::uint32_t scores[4]={age_step|20,age_step|21,age_step|22,age_step|23};
            need(adaptive_slot(b,4,4,4,scores,10)==4);
            need(adaptive_slot(b,4,4,4,scores,25)==0);
            scores[0]=repeat_bit|age_step|20;
            need(adaptive_slot(b,4,4,4,scores,25)==1);
            unsigned admitted=0;
            for(unsigned h=0;h<4096;++h){
                const auto selected=sampled_decode_slot(b,4,4,4,scores,25,h);
                need(selected==1||selected==4);admitted+=selected==1;
                need(sampled_decode_slot(b,4,4,2,scores,25,h)==2);
            }
            need(admitted>350&&admitted<700);
            need(probe_width(b,64,scan_resistant_admission)==32);
            // The production policy never switches to lookup-only.
            // Saturated neighborhoods retain stable key priority.
            need(live_admission_mode(false)==0);
            for(unsigned token=0;token<8192;++token)
                need(live_admission_mode(true)==adaptive_admission);
            // Same admission for prompt and decode; no hash-priority
            // gate for a cold replacement, but actual repeated/observed
            // work cannot be evicted.
            need(adaptive_slot(b,4,4,3,scores,1,true)==3);
            need(adaptive_slot(b,4,4,4,scores,1,true)==1);
            for(auto& score:scores)score=observed_bit|1;
            need(adaptive_slot(b,4,4,4,scores,1,true)==4);
            scores[2]=age_step|20;
            need(adaptive_slot(b,4,4,4,scores,1,true)==2);
            // Grow on measured occupancy, preserving RAM headroom.
            need(growth_slots(556,4000,43368,43368)==1112);
            need(growth_slots(556,1500,43368,43368)==1112);
            need(growth_slots(556,900,43368,43368)==900);
            // Every possible probe displacement stays reachable and
            // congruent with the source position after 556 -> 2224.
            for(unsigned hash=0;hash<556*4;++hash){
                const auto home=bucket(hash,556),next=bucket(hash,2224);
                for(unsigned way=0;way<probe_width(home,556,preserve_admission);++way){
                    const auto old=probe_slot(home,way,556);
                    const auto dest=aligned_growth_slot(hash,old,556,2224);
                    need(dest==probe_slot(next,way,2224)&&dest%556==old);
                }
            }
            need(aligned_growth_slot(0,33,556,2224)==2224);
            need(growth_slots(556,4000,32525,43368)==556);
            need(growth_slots(556,4000,32526,43368)==1112);
            need(growth_slots(556,555,43368,43368)==556);
            // Gemma 26B gate/up geometry: 30 projections, 56356 bytes.
            // The automatic limit must hold a full table and stop there.
            const auto top=slots_for(automatic_table_bytes,30,56356/4);
            need(top==2540&&growth_slots(top,top,top*30ull,top*30ull)==top);
            // A full neighborhood gives up cheap results before ones that
            // had to fetch an expert from RAM; those still expire unused.
            std::uint32_t full[32];
            for(unsigned i=0;i<32;++i)full[i]=i%2?mark_costly(100+i):100+i;
            for(unsigned round=0;round<16;++round){
                const auto at=split_slot({0,4},32,32,32,full,key_priority(round+1));
                need(at<32&&!(full[at]&costly_bit));full[at]=observed_bit|0x07ffffffu;
            }
            auto held=mark_costly(admitted_priority(key_priority(9)));
            held=retire_priority(held);need(held&costly_bit);
            for(unsigned i=0;i<4;++i)held=retire_priority(held);
            need(held==0&&mark_costly(0)==0&&!(key_priority(12345)&costly_bit));
        }
        std::cout<<"rax_scan_resistance=yes decode_replay="<<a.second+b.second
            <<" restored_decode_replay="<<ar.second+br.second<<" idle_aging=yes\n";
    }
    // Production preserve mode: fill the original bucket, spill into
    // neighbors, reject further collisions without altering any keys.
    // Simulate a restart by retaining only the table, not scores.
    {
        constexpr unsigned count=37;
        std::vector<std::uint32_t> table(count);
        const auto b=bucket(9,count); // partial final primary bucket
        auto access=[&](std::uint32_t key){
            unsigned empty=count;
            for(unsigned way=0;way<probe_width(b,count,preserve_admission);++way){
                const auto at=probe_slot(b,way,count);
                if(table[at]==key)return true;
                if(!table[at]&&empty==count)empty=at;
            }
            const auto at=miss_admission(preserve_admission,empty,count);
            if(at<count){need(!table[at]);table[at]=key;}
            return false;
        };
        for(unsigned k=1;k<=preserve_ways;++k)need(!access(k));
        const auto retained=table;
        for(unsigned k=100;k<1000;++k)need(!access(k));
        need(table==retained);
        for(unsigned k=1;k<=preserve_ways;++k)need(access(k));
        need(std::count_if(table.begin(),table.end(),[](auto x){return x!=0;})==preserve_ways);
        for(unsigned n:{1u,4u,7u,31u,32u,37u,2224u,UINT32_MAX}){
            const auto primary=bucket(UINT32_MAX,n);
            std::vector<unsigned> visited;
            for(unsigned w=0;w<probe_width(primary,n,preserve_admission);++w){
                const auto at=probe_slot(primary,w,n);need(at<n);
                need(std::find(visited.begin(),visited.end(),at)==visited.end());visited.push_back(at);
                if(w<primary.width)need(at==primary.first+w);
            }
        }
        std::cout<<"rax_preserve_admission=yes overflow_ways=32 destructive_replacements=0\n";
    }
    // Four independent keys in one bucket must coexist. A forced
    // fingerprint match must still reject an unequal exact key.
    {
        std::vector<std::uint32_t> table(4*words);
        std::uint32_t ids[ni]={1,2};
        for(unsigned k=0;k<4;++k){
            std::uint32_t x[nx]={k+1};
            auto* rec=table.data()+k*words;
            rec[0]=fingerprint(x,nx,ids,ni);
            for(unsigned i=0;i<nx+ni;++i)rec[1+i]=key_word(x,nx,ids,i);
        }
        for(unsigned k=0;k<4;++k){
            std::uint32_t x[nx]={k+1};unsigned hits=0;
            for(unsigned way=0;way<4;++way){
                const auto* rec=table.data()+way*words;
                bool equal=rec[0]==fingerprint(x,nx,ids,ni);
                for(unsigned i=0;i<nx+ni;++i)equal=equal&&equal_word(rec,x,nx,ids,i);
                hits+=equal;need(equal==(k==way));
            }
            need(hits==1);
        }
    }
    std::uint64_t cases=0,collisions=0;
    for(unsigned count:{1u,2u,3u,7u,32u,128u}){
        std::vector<std::uint32_t> data(count*words,0);
        for(unsigned a=0;a<256;++a){
            std::uint32_t x[nx],ids[ni]={a%128,(a+1)%128};
            for(unsigned i=0;i<nx;++i)x[i]=(a<<i)^0x3f800000u;
            auto slot=[&](const std::uint32_t* q,const std::uint32_t* r){
                std::uint32_t h=0;for(unsigned i=0;i<nx+ni;++i)h^=mix(key_word(q,nx,r,i),i);
                return h%count;
            };
            auto* record=data.data()+slot(x,ids)*words;
            record[0]=valid_word;
            for(unsigned i=0;i<nx+ni;++i)record[1+i]=key_word(x,nx,ids,i);
            for(unsigned i=0;i<ny;++i)record[1+nx+ni+i]=a+i;
            for(unsigned b=0;b<256;++b){
                std::uint32_t q[nx],r[ni]={b%128,(b+1)%128};
                for(unsigned i=0;i<nx;++i)q[i]=(b<<i)^0x3f800000u;
                if(slot(q,r)!=slot(x,ids))continue;
                bool equal=record[0]==valid_word;
                for(unsigned i=0;i<nx+ni;++i)equal=equal&&equal_word(record,q,nx,r,i);
                need(equal==(a==b));if(a!=b)++collisions;
                ++cases;
            }
            std::swap(ids[0],ids[1]);need(!equal_word(record,x,nx,ids,nx));
            std::swap(ids[0],ids[1]);x[0]^=0x80000000u;need(!equal_word(record,x,nx,ids,0));
        }
    }
    need(collisions>0);
    std::cout<<"rax_operation_memo_validated=yes exact_key_cases="<<cases<<" collision_rejections="<<collisions
        <<" ordered_ids=yes bitwise_activations=yes\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
