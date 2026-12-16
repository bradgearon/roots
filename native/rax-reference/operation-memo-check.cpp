#include "operation-memo-layout.h"
#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <vector>
using namespace roots::rax2::operation_memo;
static void need(bool ok){if(!ok)throw std::runtime_error("operation memo regression");}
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
        // Reproduce the old working prefix followed by a much longer
        // one-pass response, at exactly the user's 139-slot geometry.
        constexpr unsigned slots=139;
        std::vector<std::uint32_t> rank(slots),key(slots);
        auto access=[&](unsigned k,unsigned pos){
            const auto hash=mix(k,0);const auto b=bucket(hash,slots);const auto priority=prefix_priority(pos);
            for(unsigned j=0;j<b.width;++j){const auto at=b.first+j;if(key[at]==k){priority_reward(rank.data(),at,priority);return true;}}
            unsigned at=slots;
            for(unsigned j=0;j<b.width;++j)if(!key[b.first+j]){at=b.first+j;break;}
            if(at==slots)at=admission_slot(hash,b,rank.data(),priority,slots);
            if(at<slots){key[at]=k;rank[at]=priority;}
            return false;
        };
        for(unsigned i=0;i<4096;++i)need(!access(i+1,i));
        unsigned retained=0;
        for(unsigned i=0;i<64;++i)retained+=access(i+1,i);
        need(retained>=48);
        for(auto& score:rank)score=retire_priority(score);
        for(unsigned i=0;i<4096;++i)access(10000+i,i);
        for(auto& score:rank)score=retire_priority(score);
        unsigned repeated=0;
        for(unsigned i=0;i<64;++i)repeated+=access(i+1,i);
        need(repeated>=retained);
        std::cout<<"rax_scan_resistance=yes retained_prefix="<<retained<<"/64 after_intervening_request="<<repeated<<"/64\n";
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
