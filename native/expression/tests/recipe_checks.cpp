#include <roots/recipe.hpp>
#include <roots/expression_runtime.h>
#include <iostream>
using namespace roots::expression;
void check(bool v,const char* message){if(!v)throw std::runtime_error(message);}
template<class F> void rejects(F f,const char* message){try{f();}catch(const std::exception&){return;}throw std::runtime_error(message);}
int main(){
    Resources r{sample_lexicon(),{}};
    EventFrame frame{"cloud","hide","sun"};
    Recipe root{"seq",{"3"},{
        {"beam",{"3","2"},{
            {"seq",{"3"},{{"associate",{"action","metaphor","8"},{}},{"realize",{},{}},{"assess",{"imagery=4","anchors=1"},{}}}},
            {"seq",{"3"},{{"associate",{"patient","associated","8"},{}},{"realize",{},{}},{"assess",{"imagery=4","anchors=1"},{}}}}
        }},
        {"unique",{},{}},{"best",{"2"},{}}
    }};
    auto wire=write_recipe(root);
    check(write_recipe(parse_recipe(wire))==wire,"recipe round trip");
    auto a=execute_recipe(r,parse_recipe(wire),frame),b=execute_recipe(r,root,frame);
    check(a.result.candidates.size()==2&&a.work_used==b.work_used,"beam result");
    check(a.result.candidates[0].text=="The cloud swallows the sun.","weighted ranking");
    check(a.result.candidates[0].text==b.result.candidates[0].text&&a.result.candidates[0].trace==b.result.candidates[0].trace,"deterministic replay");
    check(field(a.result.candidates[0],"figurative")=="true","figurative marker");
    check(field(a.result.candidates[0],"source.action")=="hide","source anchors");
    auto past=execute_recipe(r,{"realize",{},{}},{"cloud","hide","sun","past","plural","singular"});
    check(past.result.candidates[0].text=="The clouds hid the sun.","grammar agreement and irregular past");
    auto inversion=execute_recipe(r,{"seq",{"2"},{{"invert",{},{}},{"realize",{},{}}}},{"cloud","hide","sun","present","plural","singular"});
    check(inversion.result.candidates[0].text=="The sun hides the clouds.","inversion agreement");
    auto fragments=execute_recipe(r,{"join",{" / "},{{"realize",{},{}},{"seq",{"2"},{{"invert",{},{}},{"realize",{},{}}}}}},frame);
    check(fragments.result.candidates[0].text=="The cloud hides the sun. / The sun hides the cloud.","fragment join");
    check(field(fragments.result.candidates[0],"figurative")=="true","join propagates figurative status");
    check(recipe_metric(r,"anchors")(fragments.result.candidates[0])==666,"joined anchor assessment");
    auto literal=execute_recipe(r,{"seq",{"3"},{{"associate",{"action","metaphor","8"},{}},{"literal_only",{},{}},{"realize",{},{}}}},frame);
    check(literal.result.candidates.size()==1,"exclude figurative paths");
    rejects([&]{parse_recipe("RXR1\nshell\tcmd\n");},"unknown op rejected");
    rejects([&]{parse_recipe("RXR1\nseq\t2\nidentity\n");},"incomplete recipe rejected");
    rejects([&]{parse_recipe("RXR1\nidentity\nidentity\n");},"trailing recipe rejected");
    rejects([&]{execute_recipe(r,root,frame,{{8,1024},1});},"work budget rejected");
    rejects([&]{execute_recipe(r,{"beam",{"2","1"},{{"identity",{},{}}}},frame);},"unscored beam rejected");
    rejects([&]{execute_recipe(r,{"realize",{},{}},{"missing","hide","sun"});},"unknown concepts rejected");
    std::istringstream dict(";;; comment\nSUN S AH1 N\nFUN F AH1 N\nSUN(2) S UW1 N\nCLOUD K L AW1 D\n");
    auto p=read_cmudict(dict);
    check(p.tail.at("sun")==p.tail.at("fun")&&p.stress.at("sun")=="1","CMUdict pronunciation");
    Resources phon{r.lex,std::make_shared<Pronunciations>(p)};
    Candidate sound;sound.text="sun";
    check(recipe_metric(phon,"rhyme:fun")(sound)==1000,"recipe rhyme");
    std::istringstream wn("  header\n00001740 03 n 02 entity 0 thing 0 000 | sample\n");
    Lexicon senses("wn-test");
    check(import_wordnet_synsets(wn,senses)==2,"WordNet import");
    check(senses.related("wn:n:00001740:entity","synonym","wn:n:00001740:thing"),"synset links");
    std::istringstream pack("RXL1\tlocal/1\nlexeme\tdog\tdog\tn\tdogs\t\t\tanimal\t0\t500\nlexeme\tbark\tbark\tv\t\tbarks\tbarked\tsound\t0\t500\n");
    check(read_lexicon(pack)->find("dog")!=nullptr,"resource pack");
    Candidate liked,rejected;liked.metrics={{"anchors",200},{"imagery",900}};rejected.metrics={{"anchors",900},{"imagery",200}};
    PreferenceProfile preference({{"anchors",5},{"imagery",5}});preference.prefer(liked,rejected,2);
    check(preference.weights().at("imagery")==7&&preference.weights().at("anchors")==3,"feedback update");
    auto f=write_frame(frame);auto v=r.lex->version;
    char* out=nullptr;size_t size=0;
    check(rx_run_v1(wire.data(),wire.size(),f.data(),f.size(),v.data(),v.size(),&out,&size)==0&&out&&size>0,"native ABI");
    std::string json(out,size);rx_free_v1(out);out=nullptr;
    check(json.find("The cloud swallows the sun.")!=std::string::npos,"native output");
    check(rx_run_v1(wire.data(),wire.size(),f.data(),f.size(),"wrong",5,&out,&size)==1&&!out&&size==0,"resource mismatch");
    auto text_result=execute_text_recipe(r,{"assess",{"bigrams=1","variety=1"},{}},"a b a b");
    check(text_result.result.candidates[0].metrics.at("bigrams")==666,"text bigrams");
    check(text_result.result.candidates[0].metrics.at("variety")==500,"text vocabulary");
    rejects([&]{execute_text_recipe(r,{"assess",{"anchors=1"},{}},"a b");},"text semantic metric rejected");
    rejects([&]{execute_text_recipe(r,{"invert",{},{}},"a b");},"text transformation rejected");
    auto text_recipe=write_recipe({"assess",{"variety=1"},{}});
    std::string text_input="RXT1\nA B A B";
    check(rx_run_v1(text_recipe.data(),text_recipe.size(),text_input.data(),text_input.size(),v.data(),v.size(),&out,&size)==0,"text ABI");
    rx_free_v1(out);
    std::string pack_data="RXL1\tlocal-pack/1\nlexeme\tmoon\tmoon\tn\tmoons\t\t\tsky\t0\t800\n";
    std::string phones_data="MOON M UW1 N\nSOON S UW1 N\n";
    rx_pack* local_pack=nullptr;
    check(rx_pack_open_v1(pack_data.data(),pack_data.size(),phones_data.data(),phones_data.size(),&local_pack)==0&&local_pack,"open local resources");
    std::string rhyme_recipe="RXR1\nassess\trhyme:moon=1\n",line_input="RXT1\nsoon",local_version="local-pack/1";
    out=nullptr;size=0;
    check(rx_pack_run_v1(local_pack,rhyme_recipe.data(),rhyme_recipe.size(),line_input.data(),line_input.size(),
        local_version.data(),local_version.size(),&out,&size)==0,"local resource execution");
    check(std::string(out,size).find("\"rhyme:moon\":1000")!=std::string::npos,"local CMUdict score");
    rx_free_v1(out);rx_pack_close_v1(local_pack);
    local_pack=nullptr;
    check(rx_pack_open_v1("bad",3,nullptr,0,&local_pack)==1&&!local_pack,"invalid local resources");
    // Natural words resolve to resource IDs, not only the sample's literal IDs.
    auto full=std::make_shared<Lexicon>("words-test");
    full->add({"n1","Ocean","n","oceans","","","",0,0});
    full->add({"n2","light","n","lights","","","",0,0});
    full->add({"v1","carry","v","","carries","carried","",0,0});
    full->add({"v2","bear","v","","bears","bore","",0,0});
    full->link({"v1","synonym","v2"});
    Resources words_resource{full,{}};
    EventFrame natural{"OCEAN","carry","Light"};
    Recipe page0{"seq",{"4"},{{"associate",{"action","synonym","4"},{}},{"realize",{},{}},
        {"assess",{"anchors=1"},{}},{"explore",{"1","0"},{}}}};
    auto first=execute_recipe(words_resource,page0,natural);
    check(first.result.candidates[0].text=="The Ocean carries the light.","lemma lookup");
    auto page1=page0;page1.children.back().args[1]="1";
    auto alternative=execute_recipe(words_resource,page1,natural);
    check(alternative.result.candidates[0].text=="The Ocean bears the light.","exploration selects next candidate");
    check(execute_recipe(words_resource,page1,natural).result.candidates[0].text==alternative.result.candidates[0].text,"exploration replay");
    try{execute_recipe(words_resource,page0,{"unknown","carry","light"});throw std::runtime_error("unknown noun accepted");}
    catch(const UnknownFrameRole& e){check(e.status==4,"role-specific error");}
    const std::string creative_wire="RXR1\nseq\t2\nroots\nbranch\t5\nseq\t4\ngrow\tsubject\timage\t6\t0\nexpress\tmetaphor\t0\nassess\troot_echo=3\tcreative_novelty=4\tlength:16=1\nbest\t1\nseq\t4\ngrow\tsubject\timage\t6\t1\nexpress\tpersonification\t0\nassess\troot_echo=3\tcreative_sound=4\tlength:14=1\nbest\t1\nseq\t5\ngrow\tsubject\tassociated\t3\t0\ngrow\tsubject\timage\t3\t1\nexpress\tcontrast\t0\nassess\troot_echo=3\tcreative_novelty=3\tbigrams=2\nbest\t1\nseq\t5\ngrow\tverb\tsynonym\t4\t0\ngrow\tsubject\timage\t3\t0\nexpress\taphorism\t0\nassess\troot_echo=4\tcreative_novelty=2\tlength:18=2\nbest\t1\nseq\t4\ngrow\tsubject\timage\t6\t1\nexpress\twit\t0\nassess\troot_echo=2\tcreative_novelty=2\tlength:15=4\nbest\t1\n";
    const auto creative=parse_recipe(creative_wire);
    const std::string source="The cloud hides the sun.";
    auto originals=execute_text_recipe(r,creative,source,{{32,2048},20000});
    check(originals.result.candidates.size()==5,"five separate original works");
    std::set<std::string> styles,outputs;
    for(const auto& c:originals.result.candidates){
        styles.insert(field(c,"expression.style"));outputs.insert(c.text);
        check(field(c,"root.subject")=="cloud"&&field(c,"root.verb")=="hide","actual lexical roots");
        check(c.text!=source&&field(c,"figurative")=="true","original creative work");
        check(c.score.has_value()&&c.metrics.at("root_echo")==1000,"root echo and ranking");
    }
    check(styles.size()==5&&outputs.size()==5,"distinct styles and text");
    auto replay=execute_text_recipe(r,creative,source,{{32,2048},20000});
    for(std::size_t i=0;i<5;++i)check(replay.result.candidates[i].text==originals.result.candidates[i].text,"creative deterministic replay");
    check(execute_text_recipe(r,creative,"123 !!!").result.candidates.empty(),"no fabricated roots");
    std::cout<<"recipe checks passed\n";
}
