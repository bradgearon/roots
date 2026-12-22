#include "prompt-memo.h"
#include <iostream>
using roots::rax2::prompt::Memo;
static void need(bool ok){if(!ok)throw std::runtime_error("prompt memo regression");}
int main()try{
    std::size_t cases=0;
    {
        using roots::rax2::prompt::reusable_prefix;
        // Full cache: everything up to the change, but one live token.
        need(reusable_prefix(500,700,0,1024)==500&&reusable_prefix(700,700,0,1024)==699&&reusable_prefix(90,40,0,1024)==39);
        need(reusable_prefix(0,700,0,1024)==0&&reusable_prefix(5,1,0,1024)==0&&reusable_prefix(500,700,-1,1024)==0);
        // A pruned window must still hold what the next token attends to.
        need(reusable_prefix(2000,2100,977,1024)==2000&&reusable_prefix(2000,2100,978,1024)==0);
        need(reusable_prefix(2000,2100,1,0)==0);
    }
    // Exhaustively compare exact matching against a separate scalar oracle.
    for(unsigned key=0;key<256;++key)for(unsigned n=1;n<=8;++n){
        std::vector<std::int32_t> input(n+1);
        for(unsigned i=0;i<n;++i)input[i]=(key>>i)&1;
        input[n]=2;
        Memo memo(128);
        need(memo.prepare(input,n,32));
        need(memo.match(input)==0); // never publish incomplete snapshot
        need(memo.commit(32));
        for(unsigned query=0;query<256;++query){
            auto q=input;for(unsigned i=0;i<n;++i)q[i]=(query>>i)&1;
            bool equal=true;for(unsigned i=0;i<n;++i)equal=equal&&(q[i]==input[i]);
            need(memo.match(q)==(equal?n:0));
            q.resize(n);need(memo.match(q)==0); // no cached logits
            ++cases;
        }
        need(memo.bytes()<=memo.limit());
        need(!memo.prepare(input,n,128));need(!memo.bytes());
        need(memo.prepare(input,n,16));need(!memo.commit(15));need(!memo.match(input));
        need(memo.prepare(input,n,16));need(memo.commit(16));memo.clear();need(!memo.bytes());
    }
    // Cycle multiple unrelated prompts, retain longest matching prefix,
    // never expose partial snapshots, and enforce bounded LRU.
    {
        roots::rax2::prompt::MultiMemo cache(120);
        std::vector<std::int32_t> a{1,2,3,4},b{5,6,7,8},c{1,2,9,10},d{11,12,13,14};
        auto save=[&](const auto& input,std::size_t n,std::uint8_t value){
            need(cache.prepare(input,n,24));
            std::fill_n(cache.write_data(),24,value);
            need(cache.commit(24));need(cache.bytes()<=cache.limit());
        };
        save(a,2,10);save(b,3,20);save(a,3,30);
        need(cache.entry_count()==3);
        need(cache.match(a)==3&&cache.data()[0]==30);
        need(cache.match(c)==2&&cache.data()[0]==10);
        need(cache.match(b)==3&&cache.data()[0]==20);
        save(d,3,40); // evicts least recently used longer a
        need(cache.entry_count()==3&&cache.evictions()==1);
        need(cache.match(a)==2&&cache.data()[0]==10);
        need(cache.match(b)==3&&cache.data()[0]==20);
        need(!cache.prepare(a,3,120));need(cache.match(b)==3);
        need(cache.prepare(a,3,24));need(!cache.commit(23));
        need(cache.match(a)!=3);
        cache.clear();need(!cache.bytes()&&!cache.entry_count());
        for(int i=0;i<80;++i){
            std::vector<std::int32_t> x{i,0};save(x,1,42);
            need(cache.match(x)==1&&cache.data()[0]==42);
        }
    }
    std::cout<<"rax_prompt_memo_validated=yes cases="<<cases<<" exact_tokens=yes bounded=yes incomplete_state_rejected=yes\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
