#include "resident-batch-plan.h"
#include <iostream>
using namespace roots::memory;
#define CHECK(x) do{if(!(x))throw std::runtime_error(#x);}while(false)
int main(){
    try{
        address a{"ram",address_space::system_memory,1,1,0};
        auto b=a,c=a;b.registration_id=2;c.registration_id=3;
        std::vector<address> sequence{a,b,a,c,a,b,a,c};
        auto plan=plan_resident_batch(sequence,2,true);
        CHECK(plan.size()==8);
        size_t copies=0;for(auto x:plan)copies+=x.copy;
        CHECK(copies==5);
        CHECK(!plan[2].copy&&plan[2].previous_consumer==0);
        CHECK(!plan[4].copy&&plan[4].previous_consumer==2);
        auto one=plan_resident_batch({a,a,b},1,true);
        CHECK(!one[1].copy&&one[2].copy&&one[2].previous_consumer==1);
        auto moved=a;moved.offset=4;
        auto newer=a;newer.generation=2;
        auto identity=plan_resident_batch({a,moved,newer,a},3,true);
        CHECK(identity[0].copy&&identity[1].copy&&identity[2].copy&&!identity[3].copy);
        auto serial=plan_resident_batch(sequence,2,false);
        for(size_t i=0;i<serial.size();++i){
            CHECK(serial[i].copy&&serial[i].slot==i%2);
            CHECK(serial[i].previous_consumer==(i>=2?i-2:resident_batch_none));
        }
        bool rejected=false;try{(void)plan_resident_batch(sequence,0,true);}catch(const std::invalid_argument&){rejected=true;}
        CHECK(rejected);
        std::cout<<"resident batch plan contract passed\n";return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}
