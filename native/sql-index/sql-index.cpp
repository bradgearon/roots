#include "../memory-fabric/native-cuda-provider.h"
#include <climits>
using namespace roots::memory;
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif
namespace {
thread_local char error_text[512]{};
template<class F> int guard(F&& f) noexcept{
    try{f();error_text[0]=0;return 0;}
    catch(const std::exception& e){std::strncpy(error_text,e.what(),511);error_text[511]=0;return -1;}
    catch(...){std::strcpy(error_text,"unknown SQL sql_index error");return -1;}
}
// Exact signed BIGINT range conjunction. One warp produces one bitmap word.
// Each warp accumulates its count locally and publishes one atomic per launch.
static const char ptx[]=R"PTX(
.version 7.0
.target sm_70
.address_size 64
.visible .entry scan(
.param .u64 a,.param .u64 b,.param .u32 n,
.param .s64 al,.param .s64 ah,.param .s64 bl,.param .s64 bh,
.param .u64 bitmap,.param .u64 count,.param .u32 emit) {
.reg .pred %p<12>;
.reg .b32 %r<20>;
.reg .b64 %d<20>;
ld.param.u64 %d0,[a]; ld.param.u64 %d1,[b];
ld.param.u32 %r0,[n];
ld.param.s64 %d2,[al]; ld.param.s64 %d3,[ah];
ld.param.s64 %d4,[bl]; ld.param.s64 %d5,[bh];
ld.param.u64 %d6,[bitmap]; ld.param.u64 %d7,[count];
ld.param.u32 %r1,[emit];
mov.u32 %r2,%tid.x; mov.u32 %r3,%ctaid.x;
mov.u32 %r4,%ntid.x; mov.u32 %r5,%nctaid.x;
mad.lo.u32 %r6,%r3,%r4,%r2;
shr.u32 %r7,%r6,5;
and.b32 %r8,%r2,31;
mul.lo.u32 %r9,%r5,%r4; shr.u32 %r9,%r9,5;
add.u32 %r10,%r0,31; shr.u32 %r10,%r10,5;
mov.u64 %d8,0;
setp.eq.u32 %p0,%r8,0;
LOOP:
setp.ge.u32 %p1,%r7,%r10; @%p1 bra FINISH;
shl.b32 %r11,%r7,5; add.u32 %r11,%r11,%r8;
setp.lt.u32 %p2,%r11,%r0;
setp.ne.u32 %p3,%r8,%r8;
@!%p2 bra BALLOT;
mul.wide.u32 %d9,%r11,8;
add.u64 %d10,%d0,%d9; add.u64 %d11,%d1,%d9;
ld.global.s64 %d12,[%d10]; ld.global.s64 %d13,[%d11];
setp.ge.s64 %p4,%d12,%d2; setp.le.s64 %p5,%d12,%d3;
setp.ge.s64 %p6,%d13,%d4; setp.le.s64 %p7,%d13,%d5;
and.pred %p8,%p4,%p5; and.pred %p9,%p6,%p7;
and.pred %p3,%p8,%p9;
BALLOT:
vote.sync.ballot.b32 %r12,%p3,0xffffffff;
@!%p0 bra NEXT;
popc.b32 %r13,%r12; cvt.u64.u32 %d14,%r13;
add.u64 %d8,%d8,%d14;
setp.eq.u32 %p10,%r1,0; @%p10 bra NEXT;
mul.wide.u32 %d15,%r7,4; add.u64 %d16,%d6,%d15;
st.global.u32 [%d16],%r12;
NEXT:
add.u32 %r7,%r7,%r9; bra LOOP;
FINISH:
@!%p0 bra DONE;
atom.global.add.u64 %d17,[%d7],%d8;
DONE: ret;
}
)PTX";
struct segment {address a,b;uint32_t rows;};
struct sql_index {
    std::shared_ptr<native_cuda_context> ctx;
    fabric mem;
    std::vector<segment> segments;
    address bits,total;
    CUstream stream=nullptr; CUmodule module=nullptr; CUfunction kernel=nullptr;
    uint32_t max_rows;
    bool failed=false;
    sql_index(int device,uint64_t budget,uint32_t max):ctx(std::make_shared<native_cuda_context>(device)),max_rows(max){
        if(!max||max>16777216||budget<8+4ull*((max+31)/32))throw std::invalid_argument("sql_index budget or segment size");
        mem.add_device("gpu",std::make_shared<native_cuda_provider>(ctx,false),budget);
        bits=mem.allocate("gpu",4ull*((max+31)/32));total=mem.allocate("gpu",8);
        native_cuda_context::scope scope(*ctx);
        try{
            native_cuda_check(cuStreamCreate(&stream,CU_STREAM_NON_BLOCKING),"SQL stream");
            native_cuda_check(cuModuleLoadData(&module,ptx),"SQL predicate PTX");
            native_cuda_check(cuModuleGetFunction(&kernel,module,"scan"),"SQL predicate entry");
        }catch(...){cleanup();throw;}
    }
    void cleanup()noexcept{if(stream)(void)cuStreamSynchronize(stream);if(module)(void)cuModuleUnload(module);if(stream)(void)cuStreamDestroy(stream);}
    ~sql_index(){try{native_cuda_context::scope scope(*ctx);cleanup();}catch(...){std::abort();}}
    uint32_t add(const int64_t* a,const int64_t* b,uint32_t n){
        if(failed||!a||!b||!n||n>max_rows||segments.size()>=UINT32_MAX)throw std::invalid_argument("sql_index segment");
        auto x=mem.allocate("gpu",8ull*n);
        try{
            auto y=mem.allocate("gpu",8ull*n);
            try{mem.upload(x,a,8ull*n);mem.upload(y,b,8ull*n);segments.push_back({x,y,n});}
            catch(...){mem.release(y);throw;}
        }catch(...){mem.release(x);throw;}
        return static_cast<uint32_t>(segments.size()-1);
    }
    uint64_t scan(uint32_t id,int64_t al,int64_t ah,int64_t bl,int64_t bh,uint32_t* bitmap,uint32_t words){
        if(failed)throw std::runtime_error("SQL GPU session failed");
        auto& s=segments.at(id);uint32_t n=s.rows,w=(n+31)/32,emit=bitmap?1:0;
        if((bitmap&&words!=w)||(!bitmap&&words))throw std::invalid_argument("bitmap length");
        uint64_t count=0;
        mem.with_allocations({{s.a,8ull*n,false},{s.b,8ull*n,false},{bits,4ull*w,true},{total,8,true}},[&](const auto& spans){
            CUdeviceptr p[4]{};
            for(size_t i=0;i<4;i++){
                auto* v=dynamic_cast<native_cuda_buffer*>(spans[i].data);
                if(!v||v->context()!=ctx.get())throw std::logic_error("SQL fabric ownership");
                p[i]=v->native_range(spans[i].offset,spans[i].length);
            }
            native_cuda_context::scope scope(*ctx);
            try{
                native_cuda_check(cuMemsetD8Async(p[3],0,8,stream),"clear SQL count");
                void* args[]={&p[0],&p[1],&n,&al,&ah,&bl,&bh,&p[2],&p[3],&emit};
                unsigned blocks=std::min(1024u,(w+7)/8);
                native_cuda_check(cuLaunchKernel(kernel,blocks,1,1,256,1,1,0,stream,args,nullptr),"SQL predicate launch");
                native_cuda_check(cuStreamSynchronize(stream),"SQL predicate retire");
                native_cuda_check(cuMemcpyDtoH(&count,p[3],8),"SQL count readback");
                if(bitmap)native_cuda_check(cuMemcpyDtoH(bitmap,p[2],4ull*w),"SQL bitmap readback");
            }catch(...){failed=true;if(cuStreamSynchronize(stream)!=CUDA_SUCCESS)std::abort();throw;}
        });
        if(count>n)throw std::runtime_error("invalid GPU count");
        return count;
    }
};
}
API const char* rsi_error()noexcept{return error_text;}
API int rsi_open(int device,uint64_t budget,uint32_t max_rows,sql_index** out)noexcept{
    return guard([&]{*out=nullptr;auto p=std::make_unique<sql_index>(device,budget,max_rows);*out=p.release();});
}
API void rsi_close(sql_index* p)noexcept{delete p;}
API int rsi_add(sql_index* p,const int64_t* a,const int64_t* b,uint32_t n,uint32_t* id)noexcept{
    return guard([&]{*id=p->add(a,b,n);});
}
API int rsi_scan(sql_index* p,uint32_t id,int64_t al,int64_t ah,int64_t bl,int64_t bh,uint32_t* bits,uint32_t words,uint64_t* count)noexcept{
    return guard([&]{*count=p->scan(id,al,ah,bl,bh,bits,words);});
}
