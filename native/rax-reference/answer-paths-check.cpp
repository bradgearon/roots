#include "answer-paths.h"
#include <cmath>
#include <iostream>
#include <random>
#include <set>
#include <stdexcept>
namespace paths=roots::rax2::paths;namespace fs=std::filesystem;
static void need(bool ok,int line){if(!ok)throw std::runtime_error("answer paths regression at line "+std::to_string(line));}
#define NEED(x) need((x),__LINE__)
// A small stand-in language model: five plausible words per context, with
// odds that leave a given path about one time in nine.
static std::vector<std::pair<int,double>> model(std::uint64_t context){
    std::mt19937_64 r(context);std::vector<std::pair<int,double>> out;double sum=0;
    for(int i=0;i<5;++i){const double w=i?0.03*double(1+r()%100)/50:0.9;out.push_back({int(r()%5000)*5+i,w});sum+=w;}
    for(auto& x:out)x.second/=sum;
    return out;
}
int main(int argc,char** argv)try{
    {   // Exact contexts only: the same words after another prompt are new.
        paths::Memory m;const std::vector<int> a{1,2,3},b{1,2,4};
        m.begin(a);NEED(!m.known());m.follow(7);m.follow(8);
        m.begin(a);NEED(paths::contains(m.known(),7)&&!paths::contains(m.known(),8));
        m.follow(9);NEED(!m.known());
        m.begin(a);NEED(m.known()->size()==2);m.follow(7);NEED(paths::contains(m.known(),8));
        m.begin(b);NEED(!m.known());
    }
    {   // The rule keeps the model's odds inside and outside the path.
        const double p[]={0.5,0.3,0.15,0.05};const std::set<std::size_t> known{1,2};
        auto prob=[&](std::size_t i){return p[i];};auto is=[&](std::size_t i){return known.count(i)!=0;};
        std::mt19937 rng(3);std::uniform_real_distribution<double> u;std::discrete_distribution<int> pick(p,p+4);
        constexpr int n=400000;const double s=0.5;double seen[4]{};
        for(int i=0;i<n;++i)++seen[paths::stay(4,std::size_t(pick(rng)),prob,is,s,u(rng),u(rng))];
        const double mass=0.45,want[]={0.5*(1-s),0.3+s*(1-mass)*0.3/mass,0.15+s*(1-mass)*0.15/mass,0.05*(1-s)};
        for(int i=0;i<4;++i)NEED(std::abs(seen[i]/n-want[i])<0.004);
        NEED(paths::stay(4,0,prob,is,0.,0.,0.)==0);                                          // off
        NEED(paths::stay(4,0,prob,[](std::size_t i){return i==3;},1.,0.,0.)==3);             // exactly plausible
        const double q[]={0.97,0.03};
        NEED(paths::stay(2,0,[&](std::size_t i){return q[i];},[](std::size_t i){return i==1;},1.,0.,0.)==0); // doubtful word
    }
    {   // Survives a restart, rejects damage, and stays bounded.
        const auto dir=fs::path(argc>1?argv[1]:"answer-paths-fixture");fs::remove_all(dir);const auto file=dir/"a.paths";
        const std::vector<int> prompt{5,6};
        {paths::Memory m(file,64);m.begin(prompt);m.follow(1);m.follow(2);NEED(m.save()&&m.save());}
        {paths::Memory m(file,64);NEED(m.size()==2);m.begin(prompt);NEED(paths::contains(m.known(),1));
            for(int answer=0;answer<40;++answer){m.begin(prompt);m.follow(1);m.follow(100+answer);m.follow(500+answer);NEED(m.save());}
            NEED(m.size()<=64);m.begin(prompt);NEED(paths::contains(m.known(),1));m.follow(1);NEED(paths::contains(m.known(),139));}
        {std::fstream f(file,std::ios::binary|std::ios::in|std::ios::out);f.seekp(40);const char bad=0x55;f.write(&bad,1);}
        {paths::Memory m(file,64);NEED(m.size()==0);}
        fs::remove_all(dir);
    }
    // How much of a 33-word answer the memo can serve, and how varied it is.
    double coverage[3]{};std::size_t distinct[3]{};const double strengths[]={0,0.5,0.8};
    for(int k=0;k<3;++k){
        std::mt19937 rng(17);std::uniform_real_distribution<double> u;paths::Memory m;const std::vector<int> prompt{1};
        std::set<std::vector<int>> answers;unsigned long hit=0,total=0;
        for(int run=0;run<400;++run){
            std::vector<int> text;std::uint64_t context=99;m.begin(prompt);
            for(int w=0;w<33;++w){
                const auto c=model(context);double at=u(rng);std::size_t s=0;while(s+1<c.size()&&(at-=c[s].second)>=0)++s;
                const auto* known=m.known();
                s=paths::stay(c.size(),s,[&](std::size_t i){return c[i].second;},[&](std::size_t i){return paths::contains(known,c[i].first);},strengths[k],u(rng),u(rng));
                if(run>=12){++total;hit+=paths::contains(known,c[s].first);}
                m.follow(c[s].first);text.push_back(c[s].first);context=context*1000003u+std::uint64_t(c[s].first);
            }
            m.save();answers.insert(text);
        }
        coverage[k]=double(hit)/double(total);distinct[k]=answers.size();
        std::cout<<"rax_answer_paths strength="<<strengths[k]<<" words_on_known_path="<<coverage[k]<<" distinct_answers="<<distinct[k]<<"/400\n";
    }
    NEED(coverage[0]<coverage[1]&&coverage[1]<coverage[2]&&distinct[1]>40);
    std::cout<<"rax_answer_paths_validated=yes exact_context=yes model_odds_preserved=yes restart=yes damage_rejected=yes bounded=yes\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
