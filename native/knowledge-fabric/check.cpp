#include "runtime.h"
#include "../memory-fabric/transfer-compression/affine-assembly.h"
#include <iostream>
#include <sstream>
namespace k=roots::knowledge;
namespace a=roots::memory::affine;
static void require(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
template<class F>static void reject(F f){bool bad=false;try{f();}catch(const std::invalid_argument&){bad=true;}catch(const std::out_of_range&){bad=true;}require(bad,"expected rejection");}
int main()try{
    k::identity model{},tokenizer{},other{};model[0]=1;tokenizer[0]=2;other[0]=3;
    std::stringstream store(std::ios::in|std::ios::out|std::ios::binary);
    for(k::word t:{7,8,9,40,41,42,43,99})k::write_le(store,t,4);
    k::index original(tokenizer,{{1,3,0,0x01},{2,4,3,0x07},{3,1,7,0xff}},k::token_store_words(store));
    std::stringstream binary(std::ios::in|std::ios::out|std::ios::binary);original.save(binary);
    require(binary.str().size()==112,"index footprint");
    binary.seekg(0);auto idx=k::index::load(binary,8,tokenizer);
    require(idx.nearest(0x06,2)==std::vector<k::word>({2,1}),"rank candidates");
    require(k::resolve(store,idx,2,4,128)==std::vector<k::word>({40,41,42,43}),"range resolve");
    reject([&]{k::resolve(store,idx,2,3,128);});
    reject([&]{k::resolve(store,idx,2,4,40);});
    reject([&]{k::resolve(store,idx,9,4,128);});
    reject([&]{k::index bad(tokenizer,{{1,3,7,0}},8);});
    reject([&]{k::index bad(tokenizer,{{2,1,0,0},{2,1,1,0}},8);});
    std::istringstream wrong(binary.str());reject([&]{k::index::load(wrong,8,other);});
    std::istringstream truncated(binary.str().substr(0,80));reject([&]{k::index::load(truncated,8,tokenizer);});
    std::istringstream extra(binary.str()+"x");reject([&]{k::index::load(extra,8,tokenizer);});
    k::broker q({k::source_bit(k::source::local)|k::source_bit(k::source::mesh),2,6,4,128});
    reject([&]{q.submit(k::parse_query("QUERY INTERNET 9"));});
    reject([&]{k::parse_query("QUERY LOCAL 1\nQUERY SQL 4");});
    reject([&]{k::parse_query("QUERY LOCAL -1");});
    auto local=q.submit(k::parse_query("QUERY LOCAL 2")),mesh=q.submit(k::parse_query("QUERY MESH 3"));
    auto l=q.claim(),m=q.claim();require(l&&m&&l->ticket==local&&m->ticket==mesh&&!q.claim(),"dispatch ordering");
    // The mesh request may be outstanding while local work completes.
    require(q.poll(mesh)==k::query_state::running,"nonblocking poll");
    require(q.complete(local,{k::source::local,2,"fixture:index:2",k::resolve(store,idx,2,l->token_limit,128)}),"local completion");
    auto evidence=q.take(local);require(evidence.tokens.size()==4,"evidence handoff");
    q.cancel(mesh);auto next=q.submit({k::source::local,1});
    reject([&]{q.submit({k::source::local,1});});
    require(!q.complete(mesh,{k::source::mesh,3,"late",{99}}),"canceled retirement");
    require(q.claim()->ticket==next,"next dispatch");
    require(!q.complete(next,{k::source::sql,1,"wrong provider",{7}})&&q.poll(next)==k::query_state::failed,"source binding");
    q.cancel(next);
    auto oversize=q.submit({k::source::local,1});q.claim();
    require(!q.complete(oversize,{k::source::local,1,"oversize",{1,2,3,4,5}}),"response limit");q.cancel(oversize);
    auto failed=q.submit({k::source::local,1});q.claim();q.fail(failed);
    require(q.poll(failed)==k::query_state::failed,"provider failure");q.cancel(failed);
    auto last=q.submit({k::source::local,1});q.cancel(last);
    reject([&]{q.submit({k::source::local,1});});
    k::state_pages parent(model);std::vector<k::word> prefix(600,0x3f800000u);
    for(size_t i=256;i<512;++i)prefix[i]=i%2?0xffffffffu:0u;
    parent.append(prefix);
    require(parent.payload_bytes()<prefix.size()*4,"mixed packed/raw state storage");
    auto child=parent.fork();child.append({1,2,3,4});
    auto expected=prefix;expected.insert(expected.end(),{1,2,3,4});
    require(parent.restore(model)==prefix&&child.restore(model)==expected,"fork exact parity");
    require(parent.shared_pages(child)==2&&child.page_count()==3,"copy on write tail");
    require(child.read_page(1,model)==std::vector<k::word>(prefix.begin()+256,prefix.begin()+512),"single page parity");
    reject([&]{child.restore(other);});
    std::vector<std::int32_t> w(256),x(256);std::int64_t dot=0;
    for(int i=0;i<256;++i){w[i]=i%7-3;x[i]=i%5-2;dot+=w[i]*x[i];}
    auto wp=a::image::pack(w,0,0,true),xp=a::image::pack(x,0,0,true);
    std::vector<k::route> routes{
        {k::format::rax1,k::operation::dot,k::execution::direct,false,64,0,0.01},
        {k::format::rcp1,k::operation::dot,k::execution::direct,false,64,0,0.02},
        {k::format::raw,k::operation::dot,k::execution::materialize,true,2048,0,1.0},
        {k::format::rac1,k::operation::dot,k::execution::direct,true,wp.resident_bytes()+xp.resident_bytes(),a::dot_error_bound(wp,xp),2.0},
        {k::format::rvq1,k::operation::dot,k::execution::direct,true,32,0.2,0.1},
        {k::format::raw,k::operation::dot,k::execution::remote,true,16,0,0.1}
    };
    auto route=k::select_route(k::operation::dot,routes,1024,0);
    require(route&&route->repr==k::format::rac1&&a::dot(wp,xp).grid==dot,"qualified packed dot without dense decode");
    require(!k::select_route(k::operation::attention,routes,1024,0),"unsupported attention rejected");
    require(!k::select_route(k::operation::dot,routes,1,0),"insufficient memory rejected");
    std::cout<<"knowledge_index_bytes="<<idx.bytes()<<" query_budget_and_retirement=yes"
             <<" raw_state_bytes="<<prefix.size()*4<<" stored_state_payload_bytes="<<parent.payload_bytes()
             <<" shared_pages="<<parent.shared_pages(child)<<" packed_dot_parity=yes validated=yes\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
