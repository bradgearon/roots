#include "attention-evaluation.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace a=roots::rax2::attention;
static void require(bool ok,const char* message){if(!ok)throw std::runtime_error(message);}
static std::vector<double> dense(const std::vector<double>& scores,const std::vector<double>& values,std::size_t dims){
    const double max=*std::max_element(scores.begin(),scores.end());
    std::vector<double> output(dims,0);double sum=0;
    for(std::size_t i=0;i<scores.size();++i){
        if(scores[i]==-std::numeric_limits<double>::infinity())continue;
        const double w=std::exp(scores[i]-max);sum+=w;
        for(std::size_t d=0;d<dims;++d)output[d]+=w*values[i*dims+d];
    }
    for(auto& x:output)x/=sum;return output;
}
static void compare(const std::vector<double>& x,const std::vector<double>& y){
    require(x.size()==y.size(),"result width");
    for(std::size_t i=0;i<x.size();++i)
        require(std::abs(x[i]-y[i])<=1e-11*(1+std::abs(y[i])),"recursive versus dense");
}
int main()try{
    std::mt19937_64 rng(0x524158);
    std::uniform_real_distribution<double> distribution(-2,2);
    constexpr double masked=-std::numeric_limits<double>::infinity();
    unsigned cases=0;
    for(const std::size_t count:{1u,17u,127u,128u,129u,1027u,8193u})
    for(const std::size_t dims:{1u,13u,64u})
    for(const double scale:{0.01,1.0,1000.0}){
        std::vector<double> scores(count),values(count*dims);
        for(std::size_t i=0;i<count;++i){
            scores[i]=(i%7==0||i/a::page_tokens==1)?masked:distribution(rng)*scale;
            for(std::size_t d=0;d<dims;++d)values[i*dims+d]=distribution(rng);
        }
        scores.back()=scale;
        const auto expected=dense(scores,values,dims);
        a::State sequential(dims);std::vector<a::State> pages;
        for(std::size_t i=0;i<count;){
            a::State page(dims);const auto end=std::min(count,i+1+std::size_t(rng()%a::page_tokens));
            for(;i<end;++i)page.add(scores[i],values.data()+i*dims);
            sequential.merge(page);pages.push_back(std::move(page));
        }
        compare(sequential.finish(),expected);
        std::shuffle(pages.begin(),pages.end(),rng);
        while(pages.size()>1){
            std::vector<a::State> next;
            for(std::size_t i=0;i<pages.size();i+=2){
                auto state=std::move(pages[i]);
                if(i+1<pages.size())state.merge(pages[i+1]);
                next.push_back(std::move(state));
            }
            pages=std::move(next);
        }
        compare(pages.front().finish(),expected);
        ++cases;
    }
    a::State empty(4);empty.add(masked,nullptr);
    require(empty.denominator==0,"masked empty identity");
    bool rejected=false;try{(void)empty.finish();}catch(const std::domain_error&){rejected=true;}
    require(rejected,"empty normalization must reject");
    std::cout<<"rax_recursive_attention_reference=pass cases="<<cases<<" masked_identity=yes tree_merge=yes"<<std::endl;
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
