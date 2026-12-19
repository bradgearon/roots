#include "request-sampling.h"
#include "routed-projection-inventory.h"
#include <iostream>
#include <random>
struct Candidate{int id;float logit,p;};
int main(){
    namespace s=roots::rax2::sampling;
    namespace r=roots::rax2::routed_inventory;
    std::mt19937 rng(42);
    std::vector<float> logits(262144);
    for(auto& v:logits)v=float(int(rng()%101)-50);
    std::vector<Candidate> fast,reference;
    s::select(logits.data(),unsigned(logits.size()),40,fast);
    s::select(logits.data(),unsigned(logits.size()),0,reference);
    std::sort(reference.begin(),reference.end(),[](auto a,auto b){return a.logit>b.logit||(a.logit==b.logit&&a.id<b.id);});
    if(fast.size()!=40)return 1;
    for(unsigned i=0;i<40;++i)if(fast[i].id!=reference[i].id||fast[i].logit!=reference[i].logit)return 2;
    if(s::decimal("0.8",0,100)!=0.8f||s::integer("0")!=0)return 3;
    if(r::role("blk.0.ffn_down_exps.weight")!=r::Role::down||r::vectors(r::Role::down,8)!=8||
        r::vectors(r::Role::gate_up,8)!=1||r::role("output.weight")!=r::Role::other)return 4;
    std::cout<<"rax_sampling_top_k=exact candidate_inventory=validated\n";
}
