#include <roots/expression.hpp>
#include <iostream>
using namespace roots::expression;
void check(bool ok, const char* what) { if (!ok) throw std::runtime_error(what); }
int main() {
    Candidate seed; seed.slots={{"subject","The sun"},{"verb","disappeared behind"},{"object","the clouds"}};
    auto sentence=realize({Part::slot("subject"),Part::literal(" "),Part::slot("verb"),Part::literal(" "),Part::slot("object"),Part::literal(".")});
    auto poetic=rewrite({{"agency-inversion",{{"subject","The sun"}},{{"subject","The clouds"},{"verb","swallowed"},{"object","the sun"}}},
                         {"personification",{{"subject","The sun"}},{{"verb","retreated behind"}}}});
    auto pipeline=compose({branch({identity(),poetic}),sentence,assess({{"length",3,target_words(5)},{"variety",1,lexical_diversity}}),select_best(3)});
    auto a=run(pipeline,{seed}), b=run(pipeline,{seed});
    check(a.candidates.size()==3 && !a.truncated,"branch count");
    check(a.candidates.front().text=="The clouds swallowed the sun.","ranking");
    for (std::size_t i=0;i<a.candidates.size();++i) {
        check(a.candidates[i].text==b.candidates[i].text && a.candidates[i].score==b.candidates[i].score,"replay");
    }
    check(a.candidates.front().trace.front()=="agency-inversion","trace");
    auto short_run=run(pipeline,{seed},{1,8192}); check(short_run.truncated && short_run.candidates.size()==1,"candidate budget");
    check(run(sentence,{seed},{4,4}).oversized==1,"text budget");
    check(run(realize({Part::slot("missing")}),{seed}).candidates.empty(),"missing slot");
    auto fragment=compose({fill("ending",{"light","night"}),realize({Part::slot("ending")})});
    auto fragments=run(join(sentence,fragment," / "),{seed});
    check(fragments.candidates.size()==2 && fragments.candidates[1].text=="The sun disappeared behind the clouds. / night","fragment join");
    check(fragments.candidates[1].slots.at("right.ending")=="night","fragment provenance");
    auto rhymes=run(compose({fragment,assess({{"rhyme",1,end_rhyme("AY T",{{"light","AY T"},{"night","AY T"}})}}),select_best(2)}),{seed});
    check(rhymes.candidates[0].score==1000 && rhymes.candidates[0].text=="light","rhyme and stable ties");
    auto repeated=run(compose({branch({sentence,sentence}),unique_text()}),{seed});
    check(repeated.candidates.size()==1,"deduplication");
    auto stale=run(compose({sentence,assess({{"length",1,target_words(6)}}),poetic}),{seed});
    check(!stale.candidates.front().score && stale.candidates.front().text.empty(),"score invalidation");
    Candidate sound; sound.text="Silver stars";
    check(alliteration({{"silver","S"},{"stars","S"}})(sound)==1000,"alliteration");
    check(meter("101",{{"silver","10"},{"stars","1"}})(sound)==1000,"meter");
    check(meter("111",{{"silver","10"},{"stars","1"}})(sound)==666,"meter edit distance");
    bool failed=false; try { run(select_best(1),{seed}); } catch(const std::logic_error&) { failed=true; }
    check(failed,"unscored ranking rejected");
    std::cout<<"expression checks passed\n";
}
