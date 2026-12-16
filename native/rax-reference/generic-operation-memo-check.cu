#include "generic-operation-memo.cuh"
#include <iostream>
#include <stdexcept>
#include <cstring>
using namespace roots::rax2;
static void ok(cudaError_t s){if(s!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(s));}
static void need(bool b){if(!b)throw std::runtime_error("generic operation memo regression");}
int main()try{
    constexpr unsigned slots=8,stride=16;
    std::uint32_t *rec=nullptr,*dirty=nullptr,*state=nullptr,*x=nullptr,*y=nullptr;
    std::uint64_t* counters=nullptr;
    ok(cudaMalloc(&rec,slots*stride*4));ok(cudaMalloc(&dirty,slots*4));ok(cudaMalloc(&state,8));
    ok(cudaMalloc(&x,16));ok(cudaMalloc(&y,12));ok(cudaMalloc(&counters,16));
    ok(cudaMemset(rec,0,slots*stride*4));ok(cudaMemset(dirty,0,slots*4));ok(cudaMemset(counters,0,16));
    generic_memo::View v{rec,dirty,counters,state,slots,stride};
    const std::uint32_t input[]={0x3f800000,0x80000000,0x7fc00001,0x3f000000};
    const std::uint32_t output[]={0x40000000,0x80000000,0x3f800000};
    ok(cudaMemcpy(x,input,16,cudaMemcpyHostToDevice));
    auto lookup=[&](unsigned tensor,unsigned op,bool hit){
        ok(generic_memo::lookup(v,tensor,op,reinterpret_cast<const float*>(x),4,reinterpret_cast<float*>(y),3,nullptr));
        unsigned flags[2];ok(cudaMemcpy(flags,state,8,cudaMemcpyDeviceToHost));need(bool(flags[0])==hit);
    };
    lookup(3,1,false);ok(cudaMemcpy(y,output,12,cudaMemcpyHostToDevice));
    ok(generic_memo::save(v,3,1,reinterpret_cast<const float*>(x),4,reinterpret_cast<const float*>(y),3,nullptr));
    ok(cudaMemset(y,0,12));lookup(3,1,true);
    std::uint32_t actual[3];ok(cudaMemcpy(actual,y,12,cudaMemcpyDeviceToHost));need(!std::memcmp(actual,output,12));
    lookup(3,2,false);lookup(4,1,false);
    std::uint32_t changed=0;ok(cudaMemcpy(x+1,&changed,4,cudaMemcpyHostToDevice));lookup(3,1,false);
    std::uint64_t count[2];ok(cudaMemcpy(count,counters,16,cudaMemcpyDeviceToHost));need(count[0]==5&&count[1]==1);
    // Two independent tensor partitions, each with four retained keys.
    // A generation longer than the cache must not evict the initial
    // answer-producing operations before the next request arrives.
    std::uint32_t *directory=nullptr,*enabled=nullptr;
    ok(cudaMalloc(&directory,slots*4));ok(cudaMalloc(&enabled,4));
    ok(cudaMemset(rec,0,slots*stride*4));ok(cudaMemset(directory,0,slots*4));
    ok(cudaMemset(dirty,0,slots*4));ok(cudaMemset(counters,0,16));
    const unsigned on=1,off=0;ok(cudaMemcpy(enabled,&on,4,cudaMemcpyHostToDevice));
    generic_memo::View first{rec,dirty,counters,state,4,stride};
    first.enabled=enabled;first.retain=true;first.fingerprints=directory;
    auto second=first;second.records+=4*stride;second.dirty+=4;second.fingerprints+=4;
    auto call=[&](generic_memo::View view,unsigned tensor,unsigned key,bool hit){
        std::uint32_t in[4]={key,input[1],input[2],input[3]};
        ok(cudaMemcpy(x,in,16,cudaMemcpyHostToDevice));
        v=view;lookup(tensor,2,hit);
        if(!hit){
            ok(cudaMemcpy(y,output,12,cudaMemcpyHostToDevice));
            ok(generic_memo::save(v,tensor,2,reinterpret_cast<const float*>(x),4,reinterpret_cast<const float*>(y),3,nullptr));
        }else{
            ok(cudaMemcpy(actual,y,12,cudaMemcpyDeviceToHost));need(!std::memcmp(actual,output,12));
        }
    };
    for(unsigned k=1;k<=4;++k){call(first,10,k,false);call(second,11,k,false);}
    for(unsigned k=5;k<=260;++k){call(first,10,k,false);call(second,11,k,false);}
    for(unsigned k=1;k<=4;++k){call(first,10,k,true);call(second,11,k,true);}
    ok(cudaMemcpy(count,counters,16,cudaMemcpyDeviceToHost));need(count[0]==528&&count[1]==8);
    // Disabled window is a miss for arithmetic gating but not a cache
    // lookup; it must neither overwrite records nor count fake hits.
    ok(cudaMemcpy(enabled,&off,4,cudaMemcpyHostToDevice));
    call(first,10,1,false);
    ok(cudaMemcpy(count,counters,16,cudaMemcpyDeviceToHost));need(count[0]==528&&count[1]==8);
    ok(cudaMemcpy(enabled,&on,4,cudaMemcpyHostToDevice));
    call(first,10,1,true);
    // Adaptive retained directory: exact matches beyond the old 32-bit
    // mask, and keep a frequently reused key when a full table evicts.
    constexpr unsigned large_slots=128;
    std::uint32_t *large_rec=nullptr,*large_dirty=nullptr,*large_dir=nullptr,*scores=nullptr;
    ok(cudaMalloc(&large_rec,large_slots*stride*4));ok(cudaMalloc(&large_dirty,large_slots*4));
    ok(cudaMalloc(&large_dir,large_slots*4));ok(cudaMalloc(&scores,large_slots*4));
    ok(cudaMemset(large_rec,0,large_slots*stride*4));ok(cudaMemset(large_dirty,0,large_slots*4));
    ok(cudaMemset(large_dir,0,large_slots*4));ok(cudaMemset(scores,0,large_slots*4));
    generic_memo::View adaptive{large_rec,large_dirty,counters,state,large_slots,stride};
    adaptive.enabled=enabled;adaptive.retain=true;adaptive.fingerprints=large_dir;adaptive.scores=scores;
    for(unsigned k=1;k<=96;++k)call(adaptive,20,k,false);
    for(unsigned k=1;k<=96;++k)call(adaptive,20,k,true);
    for(unsigned k=97;k<=large_slots;++k)call(adaptive,20,k,false);
    for(unsigned k=0;k<8;++k)call(adaptive,20,1,true);
    call(adaptive,20,129,false);call(adaptive,20,1,true);
    // Same exact key/output bits with device-only state and no system fences.
    std::uint32_t* local_state=nullptr;ok(cudaMalloc(&local_state,12));
    auto local=adaptive;local.state=local_state;local.device_local=true;
    call(local,20,1,true);call(local,20,0xabcdef01u,false);call(local,20,0xabcdef01u,true);
    // Priority retention: a large scan cannot turn hash matches into hits.
    auto priority=local;priority.priority_retention=true;
    ok(cudaMemset(large_rec,0,large_slots*stride*4));ok(cudaMemset(large_dir,0,large_slots*4));
    ok(cudaMemset(scores,0,large_slots*4));
    for(unsigned k=1;k<=large_slots;++k)call(priority,21,k,false);
    call(priority,21,1,true);
    for(unsigned k=large_slots+1;k<large_slots+300;++k)call(priority,21,k,false);
    call(priority,21,1,true);
    // The small fast path uses the same admission semantics.
    auto small=priority;small.slots=8;
    ok(cudaMemset(large_rec,0,8*stride*4));ok(cudaMemset(large_dir,0,8*4));ok(cudaMemset(scores,0,8*4));
    for(unsigned k=1;k<=8;++k)call(small,22,k,false);
    call(small,22,1,true);
    for(unsigned k=9;k<100;++k)call(small,22,k,false);
    call(small,22,1,true);
    // Elastic reference mode never overwrites a learned key when full.
    for(auto elastic:{small,priority}){
        elastic.preserve_on_full=true;
        ok(cudaMemset(large_rec,0,elastic.slots*stride*4));
        ok(cudaMemset(large_dir,0,elastic.slots*4));ok(cudaMemset(scores,0,elastic.slots*4));
        for(unsigned key=1;key<=elastic.slots;++key)call(elastic,23,key,false);
        for(unsigned key=elastic.slots+1;key<=elastic.slots+32;++key)call(elastic,23,key,false);
        for(unsigned key=1;key<=elastic.slots;++key)call(elastic,23,key,true);
    }
    ok(cudaFree(local_state));
    ok(cudaFree(scores));ok(cudaFree(large_dir));ok(cudaFree(large_dirty));ok(cudaFree(large_rec));
    ok(cudaFree(enabled));ok(cudaFree(directory));
    cudaFree(counters);cudaFree(y);cudaFree(x);cudaFree(state);cudaFree(dirty);cudaFree(rec);
    std::cout<<"rax_generic_memo_validated=yes exact_bits=yes tensor_op_identity=yes\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
