// Included in spark-layer-probe.cpp after the existing tile catalog helpers.
// Offline mixed-rate selection; preserve the exact total RVQ budget.
namespace mixed_rate {
struct Choice{std::size_t bytes;double score;std::string path;};
struct Item{unsigned m,r,c;std::vector<Choice> choices;unsigned baseline=0;};
inline std::string key(unsigned bits,unsigned corrections){return "candidate-"+std::to_string(bits)+"-"+std::to_string(corrections);}
inline void encode(const fs::path& dir){
    auto matrices=catalog(dir);std::vector<Item> items;
    std::uint64_t budget=0,weights=0;double baseline_score=0;
    for(unsigned m=0;m<matrices.size();++m){
        const auto& mat=matrices[m];
        for(const auto& t:mat.tiles){
            auto w=source_tile(dir,m,t);auto act=file(dir,"a",m,0,t.c).string();auto samples=read_activations(act.c_str(),t.cols);
            require(samples.size()>=32,"mixed validation samples");
            std::vector<std::vector<float>> val(samples.begin()+samples.size()*3/4,samples.end());
            Item item{m,t.r,t.c,{},0};weights+=w.size();
            auto add=[&](const std::string& path){
                auto p=load(path.c_str());require(p.s.rows==t.rows&&p.s.cols==t.cols,"mixed candidate shape");
                double e=calibrated_error(p,w,val);
                // Weight-count normalized proxy; compare candidates using the
                // same activations, not held-out decoder logits.
                item.choices.push_back({p.bytes(),double(w.size())*e*e,path});
            };
            add(file(dir,"closed",m,t.r,t.c).string());
            budget+=item.choices[0].bytes;baseline_score+=item.choices[0].score;
            // Retain closed-loop down weights as a fallback, since stock
            // activation proxy does not capture upstream error compensation.
            if(mat.name!="blk.0.ffn_down.weight"){
                for(unsigned bits:{4u,5u})for(unsigned q:bits==4?std::vector<unsigned>{0,4,8,16,64}:std::vector<unsigned>{0,2,8,16,64}){
                    auto k=key(bits,q);auto path=file(dir,k.c_str(),m,t.r,t.c);
                    if(fs::is_regular_file(path))add(path.string());
                }
            }
            items.push_back(std::move(item));
        }
    }
    require(budget&&weights,"empty mixed budget");
    // Lagrange search over the multiple-choice rate/distortion frontier.
    // Keep feasible minimum proxy, including the original exact allocation.
    std::vector<unsigned> best(items.size());std::uint64_t best_bytes=budget;double best_score=baseline_score;
    auto evaluate=[&](double lambda){
        std::vector<unsigned> ids;std::uint64_t bytes=0;double score=0;
        for(const auto& i:items){
            unsigned k=0;
            for(unsigned j=1;j<i.choices.size();++j){
                const auto& a=i.choices[j];const auto& b=i.choices[k];
                if(a.score+lambda*a.bytes<b.score+lambda*b.bytes)k=j;
            }
            ids.push_back(k);bytes+=i.choices[k].bytes;score+=i.choices[k].score;
        }
        if(bytes<=budget&&score<best_score){best_score=score;best_bytes=bytes;best=ids;}return bytes;
    };
    double lo=0,hi=1;
    while(evaluate(hi)>budget&&hi<1e9)hi*=2;
    for(unsigned i=0;i<64;++i){double mid=(lo+hi)/2;if(evaluate(mid)>budget)lo=mid;else hi=mid;}
    // Spend any residual slack on the best affordable positive upgrade.
    for(;;){
        double ratio=0;std::size_t which=items.size();unsigned candidate=0;
        for(std::size_t i=0;i<items.size();++i){
            const auto& old=items[i].choices[best[i]];
            for(unsigned j=0;j<items[i].choices.size();++j){
                const auto& next=items[i].choices[j];
                if(next.bytes<=old.bytes||next.bytes-old.bytes>budget-best_bytes||next.score>=old.score)continue;
                double v=(old.score-next.score)/(next.bytes-old.bytes);
                if(v>ratio){ratio=v;which=i;candidate=j;}
            }
        }
        if(which==items.size())break;
        const auto& old=items[which].choices[best[which]];const auto& next=items[which].choices[candidate];
        best_bytes+=next.bytes-old.bytes;best_score+=next.score-old.score;best[which]=candidate;
    }
    std::uint64_t stored=0;unsigned changed=0;
    for(std::size_t i=0;i<items.size();++i){
        auto& item=items[i];auto p=load(item.choices[best[i]].path.c_str());
        auto dst=file(dir,"mixed",item.m,item.r,item.c).string();save(p,dst.c_str());stored+=p.bytes();changed+=best[i]!=0;
        std::cout<<"spark_mixed_tile=yes tensor="<<matrices[item.m].name<<" row="<<item.r<<" col="<<item.c
            <<" bits="<<p.s.bits<<" corrections="<<p.s.corrections<<" bytes="<<p.bytes()<<" changed="<<(best[i]!=0)<<'\n';
    }
    require(stored==best_bytes&&stored<=budget&&best_score<=baseline_score+1e-6,"mixed budget accounting");
    std::cout<<"spark_mixed_budget=yes weights="<<weights<<" stored_bytes="<<stored<<" max_bytes="<<budget
        <<" bpw="<<8.0*stored/weights<<" changed_tiles="<<changed<<" baseline_proxy="<<baseline_score/weights
        <<" selected_proxy="<<best_score/weights<<" down_closed_loop_preserved=yes\n";
}
}
