#include "finite-argmax.h"
#include <vector>
#include <random>
#include <limits>
#include <cassert>
#include <iostream>
int main(){
    std::mt19937 rng(17);
    for(unsigned n: {1u,3u,4u,15u,16u,17u,31u,128u,262144u}){
        std::vector<float> v(n);
        for(unsigned trial=0;trial<32;++trial){
            for(auto& x:v)x=float(int(rng()%1000)-500);
            unsigned expected=0,actual=0;
            for(unsigned i=1;i<n;++i)if(v[i]>v[expected])expected=i;
            if(!roots::rax2::finite_argmax(v.data(),n,actual)||expected!=actual)return 1;
            v[n/2]=std::numeric_limits<float>::quiet_NaN();
            if(roots::rax2::finite_argmax(v.data(),n,actual))return 2;
            v[n/2]=std::numeric_limits<float>::infinity();
            if(roots::rax2::finite_argmax(v.data(),n,actual))return 3;
        }
        std::fill(v.begin(),v.end(),-0.0f);v[n-1]=0.0f;
        unsigned actual=9;if(!roots::rax2::finite_argmax(v.data(),n,actual)||actual!=0)return 4;
    }
    std::cout<<"finite_argmax parity ok\n";
}
