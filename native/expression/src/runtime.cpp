#include <roots/expression_runtime.h>
#include <roots/recipe.hpp>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>

namespace rx=roots::expression;
namespace {
const rx::Resources& resources(){
    // Only the local operator may configure these resources, before startup.
    // Load once; resource versions must include any local pronunciation changes.
    static const auto value=[]{
        rx::Resources r{rx::sample_lexicon(),{}};
        if(const char* path=std::getenv("ROOTS_EXPRESSION_LEXICON");path&&*path){
            std::ifstream in(path,std::ios::binary);
            if(!in)throw std::runtime_error("lexicon unavailable");
            r.lex=rx::read_lexicon(in);
        }
        if(const char* path=std::getenv("ROOTS_EXPRESSION_CMUDICT");path&&*path){
            if(r.lex->version=="roots-demo-en/1")throw std::runtime_error("custom dictionary requires versioned lexicon");
            std::ifstream in(path,std::ios::binary);
            if(!in)throw std::runtime_error("dictionary unavailable");
            r.pronunciation=std::make_shared<rx::Pronunciations>(rx::read_cmudict(in));
        }
        return r;
    }();
    return value;
}
void quote(std::string& out,std::string_view s){
    static constexpr char hex[]="0123456789abcdef";
    out+='"';
    for(unsigned char c:s){
        if(c=='"'||c=='\\'){out+='\\';out+=static_cast<char>(c);}
        else if(c<32){out+="\\u00";out+=hex[c>>4];out+=hex[c&15];}
        else out+=static_cast<char>(c);
    }
    out+='"';
}
void comma(std::string& out,bool& first){if(!first)out+=',';first=false;}
std::string serialize(const rx::RecipeResult& r){
    std::string out="{\"version\":1,\"resourceVersion\":";
    quote(out,r.resource_version);out+=",\"workUsed\":"+std::to_string(r.work_used);
    out+=",\"truncated\":";out+=r.result.truncated?"true":"false";
    out+=",\"oversized\":"+std::to_string(r.result.oversized)+",\"candidates\":[";
    bool first=true;
    for(const auto& c:r.result.candidates){
        comma(out,first);out+="{\"text\":";quote(out,c.text);out+=",\"score\":";
        out+=c.score?std::to_string(*c.score):"null";
        out+=",\"slots\":{";bool f=true;
        for(const auto& [k,v]:c.slots){comma(out,f);quote(out,k);out+=':';quote(out,v);}
        out+="},\"metrics\":{";f=true;
        for(const auto& [k,v]:c.metrics){comma(out,f);quote(out,k);out+=':';out+=std::to_string(v);}
        out+="},\"trace\":[";f=true;
        for(const auto& t:c.trace){comma(out,f);quote(out,t);}
        out+="]}";
        if(out.size()>65536)throw std::runtime_error("expression response budget");
    }
    out+="]}";return out;
}
}
struct rx_pack {rx::Resources resources;};
namespace {
int run(const rx::Resources& resources,const char* recipe,size_t recipe_size,const char* frame,size_t frame_size,
    const char* resource_version,size_t version_size,char** output,size_t* output_size){
    if(!output||!output_size)return 1;
    *output=nullptr;*output_size=0;
    if(!recipe||!frame||!resource_version||recipe_size>32768||frame_size>4096||version_size==0||version_size>512)return 1;
    const auto* r=&resources;
    if(!r->lex||r->lex->version!=std::string_view(resource_version,version_size))return 1;
    try{
        auto parsed=rx::parse_recipe({recipe,recipe_size});
        std::string_view input(frame,frame_size);
        auto result=input.starts_with("RXT1\n")?
            rx::execute_text_recipe(*r,parsed,input.substr(5),{{32,2048},20000}):
            rx::execute_recipe(*r,parsed,rx::parse_frame(input),{{32,2048},20000});
        auto bytes=serialize(result);
        auto* p=static_cast<char*>(std::malloc(bytes.size()+1));
        if(!p)return 3;
        std::memcpy(p,bytes.data(),bytes.size());p[bytes.size()]='\0';*output=p;*output_size=bytes.size();return 0;
    }catch(const rx::UnknownFrameRole& e){return e.status;}
     catch(const std::invalid_argument&){return 1;}
     catch(const std::logic_error&){return 1;}
     catch(const std::runtime_error&){return 2;}
     catch(...){return 3;}
}
}
extern "C" int rx_run_v1(const char* recipe,size_t recipe_size,const char* frame,size_t frame_size,
    const char* resource_version,size_t version_size,char** output,size_t* output_size){
    if(!output||!output_size)return 1;
    *output=nullptr;*output_size=0;
    try{return run(resources(),recipe,recipe_size,frame,frame_size,resource_version,version_size,output,output_size);}
    catch(...){return 3;}
}
extern "C" void rx_free_v1(void* output){std::free(output);}
extern "C" int rx_pack_open_v1(const char* lexicon,size_t lexicon_size,
    const char* pronunciation,size_t pronunciation_size,rx_pack** pack){
    if(!pack)return 1;
    *pack=nullptr;
    if(!lexicon||!lexicon_size||lexicon_size>32*1024*1024||
        pronunciation_size>8*1024*1024||(pronunciation_size&&!pronunciation))return 1;
    try{
        std::istringstream lex_stream{std::string(lexicon,lexicon_size)};
        auto value=std::make_unique<rx_pack>();
        value->resources.lex=rx::read_lexicon(lex_stream);
        if(value->resources.lex->version=="roots-demo-en/1"||value->resources.lex->size()==0)
            return 1; // reserve the builtin resource version
        if(pronunciation_size){
            std::istringstream dict{std::string(pronunciation,pronunciation_size)};
            auto p=rx::read_cmudict(dict);
            if(p.initial.empty())return 1;
            value->resources.pronunciation=std::make_shared<rx::Pronunciations>(std::move(p));
        }
        *pack=value.release();return 0;
    }catch(const std::invalid_argument&){return 1;}
     catch(...){return 3;}
}
extern "C" int rx_pack_run_v1(const rx_pack* pack,const char* recipe,size_t recipe_size,
    const char* frame,size_t frame_size,const char* resource_version,size_t version_size,
    char** output,size_t* output_size){
    if(!output||!output_size)return 1;
    *output=nullptr;*output_size=0;
    if(!pack)return 1;
    try{return run(pack->resources,recipe,recipe_size,frame,frame_size,resource_version,version_size,output,output_size);}
    catch(...){return 3;}
}
extern "C" void rx_pack_close_v1(rx_pack* pack){delete pack;}
