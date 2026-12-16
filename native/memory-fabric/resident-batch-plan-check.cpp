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
        for(auto cost:std::vector<resident_batch_cost>{{1.9,0.7},{7.35,6.25},{1,10}}){
            for(size_t slots=1;slots<=3;++slots){
                auto timed=plan_resident_batch_timed(sequence,slots,cost);
                const auto score=estimate_resident_batch(sequence,slots,timed,cost);
                const auto rr=estimate_resident_batch(sequence,slots,plan_resident_batch(sequence,slots,false),cost);
                const auto cache=estimate_resident_batch(sequence,slots,plan_resident_batch(sequence,slots,true),cost);
                CHECK(score.wall_ms<=rr.wall_ms&&score.wall_ms<=cache.wall_ms);
            }
        }
        auto fully_resident=plan_resident_batch_timed(sequence,3,{2,1});
        CHECK(estimate_resident_batch(sequence,3,fully_resident,{2,1}).copies==3);
        bool invalid_cost=false;try{(void)plan_resident_batch_timed(sequence,2,{0,1});}
        catch(const std::invalid_argument&){invalid_cost=true;}
        CHECK(invalid_cost);
        bool invalid_plan=false;try{auto bad=plan;bad[2].previous_consumer=1;
            (void)estimate_resident_batch(sequence,2,bad,{2,1});}
        catch(const std::invalid_argument&){invalid_plan=true;}
        CHECK(invalid_plan);
        auto warm=plan_warm_resident_batch({a,b,a,b},{a,b});
        for(auto x:warm.steps)CHECK(!x.copy);
        CHECK(warm.steps[0].previous_consumer==resident_batch_none);
        CHECK(warm.steps[2].previous_consumer==0);
        auto warm_miss=plan_warm_resident_batch({a,c,a},{a,b});
        CHECK(!warm_miss.steps[0].copy&&warm_miss.steps[1].copy&&!warm_miss.steps[2].copy);
        CHECK(warm_miss.steps[1].slot==1&&warm_miss.steps[1].previous_consumer==resident_batch_none);
        auto one_warm=plan_warm_resident_batch({a,a,c},{a});
        CHECK(one_warm.steps[2].copy&&one_warm.steps[2].previous_consumer==1);
        auto changed=plan_warm_resident_batch({newer},{a});
        CHECK(changed.steps[0].copy);
        bool rejected=false;try{(void)plan_resident_batch(sequence,0,true);}catch(const std::invalid_argument&){rejected=true;}
        CHECK(rejected);
        std::cout<<"resident batch plan contract passed\n";return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}
