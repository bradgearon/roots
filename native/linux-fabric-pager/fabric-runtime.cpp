// Local, same-user, persistent Fabric runtime prototype. Linux only.
#include "runtime-cuda-provider.h"
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/time.h>
#include <sys/random.h>
#include <array>
#include <charconv>
#include <sstream>
#include <cstddef>
#include <string_view>
#include <unordered_map>

namespace {
struct fd {
    int value;
    explicit fd(int v):value(v){if(v<0)throw std::system_error(errno,std::generic_category(),"socket");}
    ~fd(){close(value);}
    fd(const fd&)=delete;fd& operator=(const fd&)=delete;
};
void check_sys(bool ok,const char* what){if(!ok)throw std::system_error(errno,std::generic_category(),what);}
struct endpoint {
    sockaddr_un addr{};
    socklen_t length=0;
    explicit endpoint(std::string_view name){
        if(name.empty()||name.size()>48||name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")!=std::string_view::npos)
            throw std::invalid_argument("runtime name must be 1..48 letters, digits, underscores or hyphens");
        auto label="roots-fabric-"+std::to_string(geteuid())+"-"+std::string(name);
        if(label.size()>=sizeof(addr.sun_path))throw std::invalid_argument("socket name too long");
        addr.sun_family=AF_UNIX;
        std::memcpy(addr.sun_path+1,label.data(),label.size());
        length=static_cast<socklen_t>(offsetof(sockaddr_un,sun_path)+1+label.size());
    }
};
bool same_user(int s){
    ucred peer{};socklen_t len=sizeof(peer);
    return getsockopt(s,SOL_SOCKET,SO_PEERCRED,&peer,&len)==0&&len==sizeof(peer)&&peer.uid==geteuid();
}
void timeouts(int s,int seconds){
    timeval t{seconds,0};
    check_sys(setsockopt(s,SOL_SOCKET,SO_RCVTIMEO,&t,sizeof(t))==0,"receive timeout");
    check_sys(setsockopt(s,SOL_SOCKET,SO_SNDTIMEO,&t,sizeof(t))==0,"send timeout");
}
void packet_send(int s,const std::string& msg){
    auto n=send(s,msg.data(),msg.size(),MSG_NOSIGNAL);
    check_sys(n>=0&&static_cast<size_t>(n)==msg.size(),"send packet");
}
std::string packet_receive(int s,size_t limit=2048){
    // Heap-backed bounded buffer allows thousands of instructions in one packet.
    std::vector<char> buf(limit);

    auto n=recv(s,buf.data(),buf.size(),MSG_TRUNC);
    check_sys(n>=0,"receive packet");
    if(n==0||static_cast<size_t>(n)>buf.size())throw std::runtime_error("empty or oversized packet");
    return std::string(buf.data(),static_cast<size_t>(n));
}
uint64_t number(std::string_view s,uint64_t low,uint64_t high){
    uint64_t n=0;
    auto p=std::from_chars(s.data(),s.data()+s.size(),n);
    if(p.ec!=std::errc{}||p.ptr!=s.data()+s.size()||n<low||n>high)throw std::invalid_argument("invalid numeric argument");
    return n;
}
// Distinguish process lifetimes even if a PID or numeric allocation ID repeats.
std::string new_session(){
    std::array<unsigned char,16> random{};
    size_t done=0;
    while(done<random.size()){
        const auto n=getrandom(random.data()+done,random.size()-done,0);
        if(n<0&&errno==EINTR)continue;
        check_sys(n>0,"getrandom");
        done+=static_cast<size_t>(n);
    }
    constexpr char hex[]="0123456789abcdef";
    std::string out;out.reserve(random.size()*2);
    for(auto v:random){out+=hex[v>>4];out+=hex[v&15];}
    return out;
}
struct runtime {
    fabric f;
    linux_fabric_heap heap;
    linux_execution_router router;
    std::unordered_map<uint64_t,unsigned char*> objects;
    uint64_t next=1;
    bytes budget;
    bool running=true;
    const std::string session=new_session();
    static linux_fabric_heap::options config(){
        linux_fabric_heap::options o;o.preferred_device="cuda0";o.host_cache_budget=0;
        o.pager.prepare=linux_fabric_pager::preparation::populate;o.pager.lookahead=true;return o;
    }
    explicit runtime(bytes cap):heap(f,config()),router(heap,{}),budget(cap){
        f.add_device("cuda0",std::make_shared<cuda_provider>(),cap);
        using R=linux_execution_router;
        router.register_backend("cuda0",R::operation::increment_u32,
            [](allocation& a,bytes off,bytes count,const R::request& req){
                auto x=dynamic_cast<cuda_allocation&>(a).increment(off,count,req.rounds);
                return R::native_result{x.setup_ms,x.kernel_ms,x.cache_hit};
            });
        router.register_backend("cuda0",R::operation::affine_u32,
            [](allocation& a,bytes off,bytes count,const R::request& req){
                return dynamic_cast<cuda_allocation&>(a).fused(off,count,req);
            });
    }
    std::string execute_affine(unsigned char* p,const std::vector<assembly::instruction>& program){
        using clock=std::chrono::steady_clock;
        auto begin=clock::now();
        auto plan=assembly::compile(program);
        const auto compile_ms=std::chrono::duration<double,std::milli>(clock::now()-begin).count();
        using R=linux_execution_router;
        R::request req;req.op=R::operation::affine_u32;req.multiplier=plan.mul;req.addend=plan.add;
        req.preference=R::route::native;
        auto x=router.execute(p,req);
        std::ostringstream out;
        out<<"OK route=native instructions="<<program.size()<<" kernel_launches="<<x.native.launches
           <<" compile_ms="<<compile_ms<<" cache_hit="<<(x.native.cache_hit?"yes":"no")
           <<" setup_ms="<<x.native.setup_ms<<" kernel_ms="<<x.native.execution_ms<<" total_ms="<<x.total_ms
           <<" writeback_bytes="<<x.writeback<<" host_cache_bytes="<<heap.describe(p).cached_host;
        return out.str();
    }
    std::string handle(const std::string& line){
        if(line.size()>assembly::max_request_bytes)throw std::invalid_argument("invalid request size");
        if(line.starts_with(assembly::wire_magic)){
            // Binary SDK requests always carry a session; validate before dispatch.
            auto program=assembly::decode(line);
            if(program.session!=session)throw std::invalid_argument("stale runtime session");
            return execute_affine(objects.at(program.id),program.code);
        }
        if(line.find('\0')!=std::string::npos)throw std::invalid_argument("invalid request");
        std::istringstream input(line);
        std::vector<std::string> args;
        for(std::string x;input>>x;)args.push_back(x);
        if(args.empty())throw std::invalid_argument("empty command");
        // Guarded SDK requests reject stale handles before any mutation.
        // Preserve existing CLI commands for manual debugging.
        if(args[0]=="at"){
            if(args.size()<3||args[1]!=session)throw std::invalid_argument("stale runtime session");
            args.erase(args.begin(),args.begin()+2);
        }
        auto exact=[&](size_t n){if(args.size()!=n)throw std::invalid_argument("wrong argument count");};
        auto get=[&](){return objects.at(number(args.at(1),1,UINT64_MAX));};
        const auto& cmd=args[0];std::ostringstream out;out<<"OK ";
        if(cmd=="alloc"){
            exact(2);const auto n=number(args[1],1,1024)*1024*1024;
            auto u=f.stats("cuda0");
            if(n>u.budget-u.allocated||objects.size()>=64||next==UINT64_MAX)throw std::length_error("runtime allocation limit");
            auto* p=heap.allocate(host_size(n));
            if(!heap.is_paged(p)){heap.free_quiescent(p);throw std::runtime_error("GPU allocation required");}
            auto id=next++;
            try{objects.emplace(id,p);}catch(...){heap.free_quiescent(p);throw;}
            out<<"id="<<id<<" bytes="<<n;
        }else if(cmd=="inc"){
            exact(3);auto* p=get();
            using R=linux_execution_router;
            R::request req;req.rounds=static_cast<unsigned>(number(args[2],1,64));req.preference=R::route::native;
            auto x=router.execute(p,req);
            out<<"route=native cache_hit="<<(x.native.cache_hit?"yes":"no")<<" setup_ms="<<x.native.setup_ms
               <<" kernel_ms="<<x.native.execution_ms<<" total_ms="<<x.total_ms
               <<" writeback_bytes="<<x.writeback<<" host_cache_bytes="<<heap.describe(p).cached_host;
        }else if(cmd=="exec"){
            if(args.size()<3||args.size()-2>assembly::max_instructions)
                throw std::invalid_argument("exec ID OP[:OPERAND] ... (1..8192)");
            auto* p=get();
            std::vector<assembly::instruction> program;program.reserve(args.size()-2);
            for(size_t i=2;i<args.size();++i)program.push_back(assembly::parse(args[i]));
            return execute_affine(p,program);
        }else if(cmd=="gemm"){
            exact(8);
            auto* a=get();
            auto* b=objects.at(number(args[2],1,UINT64_MAX));
            auto* c=objects.at(number(args[3],1,UINT64_MAX));
            assembly::matrix_shape shape{static_cast<uint32_t>(number(args[4],1,16384)),
                static_cast<uint32_t>(number(args[5],1,16384)),static_cast<uint32_t>(number(args[6],1,16384))};
            shape.validate();
            auto route=assembly::parse_route(args[7]);
            if(a==b||a==c||b==c||heap.describe(a).requested<shape.a_bytes()||
               heap.describe(b).requested<shape.b_bytes()||heap.describe(c).requested<shape.c_bytes())
                throw std::invalid_argument("matrix buffers too small or aliased");
            if(route==assembly::matrix_route::tensor&&!shape.tensor_aligned())
                throw std::invalid_argument("tensor dimensions must be multiples of 16");
            cuda_allocation::matrix_execution x;
            using clock=std::chrono::steady_clock;
            auto begin=clock::now();
            const auto written=heap.with_backings_quiescent({a,b,c},[&](const std::vector<fabric::native_span>& s){
                x=cuda_allocation::gemm(dynamic_cast<cuda_allocation&>(*s[0].data),s[0].offset,
                    dynamic_cast<cuda_allocation&>(*s[1].data),s[1].offset,
                    dynamic_cast<cuda_allocation&>(*s[2].data),s[2].offset,shape,route);
            });
            const auto total_ms=std::chrono::duration<double,std::milli>(clock::now()-begin).count();
            out<<"route="<<(x.tensor?"tensor":"scalar")<<" macs="<<shape.macs()<<" kernel_launches=1"
               <<" cache_hit="<<(x.cache_hit?"yes":"no")<<" tensor_jit_error="<<x.tensor_jit_error
               <<" setup_ms="<<x.setup_ms<<" kernel_ms="<<x.kernel_ms<<" total_ms="<<total_ms
               <<" writeback_bytes="<<written<<" host_cache_bytes="<<
                 heap.describe(a).cached_host+heap.describe(b).cached_host+heap.describe(c).cached_host;
        }else if(cmd=="peek"||cmd=="poke"){
            exact(cmd=="peek"?3:4);auto* p=get();auto n=heap.describe(p).requested;
            const auto word=number(args[2],0,n/4-1);
            uint32_t v=0;
            if(cmd=="poke"){v=static_cast<uint32_t>(number(args[3],0,UINT32_MAX));std::memcpy(p+word*4,&v,4);}
            else std::memcpy(&v,p+word*4,4);
            out<<"value="<<v<<" host_cache_bytes="<<heap.describe(p).cached_host;
        }else if(cmd=="verify"){
            exact(3);auto* p=get();const auto expected=static_cast<uint32_t>(number(args[2],0,UINT32_MAX));
            bool valid=true;
            // Bounded temporary CPU readback, without populating heap mappings.
            const auto written=heap.with_backing_quiescent(p,[&](allocation& a,bytes off,bytes n){
                std::vector<uint32_t> scratch(1024*1024/4);
                for(bytes at=0;at<n;){
                    const auto count=host_size(std::min<bytes>(scratch.size()*4,n-at));
                    a.read(off+at,scratch.data(),count);
                    for(size_t i=0;i<count/4;++i)if(scratch[i]!=expected)valid=false;
                    at+=count;
                }
            });
            if(!valid)throw std::runtime_error("verification mismatch");
            out<<"validated=yes writeback_bytes="<<written<<" host_cache_bytes="<<heap.describe(p).cached_host;
        }else if(cmd=="free"){
            exact(2);auto id=number(args[1],1,UINT64_MAX);auto* p=objects.at(id);
            heap.free_quiescent(p);objects.erase(id);
            out<<"released="<<id<<" fabric_bytes="<<f.stats("cuda0").allocated;
        }else if(cmd=="reclaim"){
            exact(1);auto x=heap.reclaim_quiescent();
            out<<"before="<<x.before<<" after="<<x.after<<" writeback_bytes="<<x.written;
        }else if(cmd=="status"){
            exact(1);auto x=heap.stats();
            out<<"pid="<<getpid()<<" allocations="<<x.allocations<<" fabric_bytes="<<x.fabric_backing
               <<" host_cache_bytes="<<x.cached_host<<" budget_bytes="<<budget<<" session="<<session;
        }else if(cmd=="stop"){
            exact(1);running=false;out<<"stopping=yes";
        }else throw std::invalid_argument("unknown command");
        return out.str();
    }
};
int serve(const endpoint& ep,uint64_t mib){
    fd listener(socket(AF_UNIX,SOCK_SEQPACKET|SOCK_CLOEXEC,0));
    check_sys(bind(listener.value,reinterpret_cast<const sockaddr*>(&ep.addr),ep.length)==0,"bind");
    check_sys(listen(listener.value,8)==0,"listen");
    runtime state(mib*1024*1024);
    std::cout<<"ready=yes pid="<<getpid()<<" budget_mib="<<mib<<std::endl;
    while(state.running){
        int s=accept4(listener.value,nullptr,nullptr,SOCK_CLOEXEC);
        if(s<0&&errno==EINTR)continue;
        fd peer(s);
        if(!same_user(peer.value))continue;
        try{
            timeouts(peer.value,5);
            std::string answer;
            try{answer=state.handle(packet_receive(peer.value,assembly::max_request_bytes));}
            catch(const std::exception& e){answer=std::string("ERR ")+e.what();}
            packet_send(peer.value,answer);
        }catch(const std::exception& e){std::cerr<<"connection: "<<e.what()<<'\n';}
    }
    // Heap destructor releases remaining backing; no persistence across stop.
    std::cout<<"stopped=yes"<<std::endl;return 0;
}
int call(const endpoint& ep,const std::string& request){
    if(request.size()>assembly::max_request_bytes)throw std::invalid_argument("request too long");
    fd peer(socket(AF_UNIX,SOCK_SEQPACKET|SOCK_CLOEXEC,0));
    timeouts(peer.value,120);
    check_sys(connect(peer.value,reinterpret_cast<const sockaddr*>(&ep.addr),ep.length)==0,"connect");
    if(!same_user(peer.value))throw std::runtime_error("runtime peer UID mismatch");
    packet_send(peer.value,request);
    auto response=packet_receive(peer.value);std::cout<<response<<std::endl;
    return response.starts_with("OK ")?0:1;
}
}
int main(int argc,char** argv){try{
    if(argc<4)throw std::invalid_argument("usage: fabric-runtime serve NAME BUDGET_MIB | fabric-runtime call NAME COMMAND [ARGS]");
    endpoint ep(argv[2]);std::string mode=argv[1];
    if(mode=="serve"&&argc==4)return serve(ep,number(argv[3],1,4096));
    if(mode=="call"){
        std::string request;
        for(int i=3;i<argc;++i){if(i!=3)request+=' ';request+=argv[i];}
        return call(ep,request);
    }
    throw std::invalid_argument("invalid mode");
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
