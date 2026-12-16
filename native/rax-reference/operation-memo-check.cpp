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
        need(replay_window(slots)>0&&replay_window(slots)<=slots);
    }
    need(slots_for(256ull*1024*1024,257,words)>0);
    need(slots_for(256ull*1024*1024,SIZE_MAX,words)==0);
    need(slots_for(UINT64_MAX,1,SIZE_MAX)==0);
    {
        RequestProbe probe;
        probe.reset();
        for(unsigned i=0;i<4;++i){need(probe.enabled(128));probe.observe(false);}
        need(!probe.enabled(128));
        for(unsigned i=0;i<RequestProbe::probe_interval;++i){
            need(!probe.enabled(128));probe.skipped();
        }
        need(probe.enabled(128));probe.observe(true);
        for(unsigned i=0;i<4;++i){need(probe.enabled(128));probe.observe(false);}
        need(!probe.enabled(128));probe.answer_boundary();need(probe.enabled(128));
        probe.reset();
        for(unsigned i=0;i<64;++i){need(probe.enabled(64));probe.observe(i%4==3);}
        need(!probe.enabled(64));
        probe.reset(true);
        for(unsigned i=0;i<16;++i){need(probe.enabled(16));probe.observe(false);}
        need(!probe.enabled(16));
        probe.reset();need(probe.enabled(1));probe.observe(true);need(!probe.enabled(1));
    }
    need(replay_window(0)==0&&replay_window(1)==1&&replay_window(100)==50&&replay_window(4096)==128);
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
