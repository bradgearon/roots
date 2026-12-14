#include "prompt-memo.h"
#include <iostream>
using roots::rax2::prompt::Memo;
static void need(bool ok){if(!ok)throw std::runtime_error("prompt memo regression");}
int main()try{
    std::size_t cases=0;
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
    std::cout<<"rax_prompt_memo_validated=yes cases="<<cases<<" exact_tokens=yes bounded=yes incomplete_state_rejected=yes\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
