#include "web_api.h"
#include "record.h"
#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <sys/socket.h>
#include <netinet/in.h>
#endif
#include <curl/curl.h>
#include <libxml/HTMLparser.h>
#include <libxml/xpath.h>
#include <algorithm>
#include <array>
#include <cstring>
#include <iostream>
#include <memory>
#include <set>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace fabric::web {
namespace {
constexpr std::size_t max_html=2*1024*1024, max_text=128*1024, max_result=3200;
void need(bool ok,const char* msg){if(!ok)throw std::runtime_error(msg);}
std::string lower(std::string s){for(char& c:s)if(c>='A'&&c<='Z')c=char(c+32);return s;}
std::string clip(std::string_view s,std::size_t n){
    if(s.size()<=n)return std::string(s);
    while(n&&(static_cast<unsigned char>(s[n])&0xc0)==0x80)--n;
    return std::string(s.substr(0,n));
}
std::string clean(std::string_view s){
    std::string r;bool space=false;
    for(unsigned char c:s){
        if(c<=32||c==127){space=!r.empty();continue;}
        if(space)r+=' ';space=false;r+=char(c);
        if(r.size()>max_text)return clip(r,max_text);
    }
    return r;
}
struct Url {
    CURLU* p=curl_url();
    ~Url(){if(p)curl_url_cleanup(p);}
    std::string get(CURLUPart part)const{
        char* x=nullptr;if(curl_url_get(p,part,&x,0)!=CURLUE_OK)return {};
        std::string s=x;curl_free(x);return s;
    }
};
std::string http_url(const std::string& s,const std::string& base={}){
    Url u;need(u.p!=nullptr,"URL allocation failed");
    need(s.size()<=4096&&!s.empty()&&s.find_first_of("\r\n\t")==std::string::npos&&s.find('\0')==std::string::npos,"invalid URL");
    if(!base.empty())need(curl_url_set(u.p,CURLUPART_URL,base.c_str(),0)==CURLUE_OK,"invalid base URL");
    need(curl_url_set(u.p,CURLUPART_URL,s.c_str(),CURLU_DISALLOW_USER)==CURLUE_OK,"invalid URL");
    auto scheme=u.get(CURLUPART_SCHEME),port=u.get(CURLUPART_PORT);
    need((scheme=="http"||scheme=="https")&&!u.get(CURLUPART_HOST).empty()&&
         u.get(CURLUPART_USER).empty()&&u.get(CURLUPART_PASSWORD).empty()&&
         (port.empty()||port==(scheme=="https"?"443":"80")),"public HTTP(S) URLs on default ports only");
    curl_url_set(u.p,CURLUPART_FRAGMENT,nullptr,0);
    return u.get(CURLUPART_URL);
}
bool public_v4(const sockaddr* addr){
    // Check the actual address selected by libcurl before connecting.
    // IPv6 is deliberately not enabled in this first native backend.
    if(!addr||addr->sa_family!=AF_INET)return false;
    auto x=ntohl(reinterpret_cast<const sockaddr_in*>(addr)->sin_addr.s_addr);
    const unsigned a=x>>24,b=(x>>16)&255,c=(x>>8)&255;
    return a!=0&&a!=10&&a!=127&&a<224&&
      !(a==100&&b>=64&&b<=127)&&!(a==169&&b==254)&&
      !(a==172&&b>=16&&b<=31)&&!(a==192&&(b==0||b==168||(b==88&&c==99)))&&
      !(a==198&&(b==18||b==19||(b==51&&c==100)))&&!(a==203&&b==0&&c==113);
}
curl_socket_t open_public(void*,curlsocktype purpose,struct curl_sockaddr* a){
    if(purpose!=CURLSOCKTYPE_IPCXN||!public_v4(&a->addr))return CURL_SOCKET_BAD;
    return ::socket(a->family,a->socktype,a->protocol);
}
std::size_t write_body(char* p,std::size_t size,std::size_t count,void* opaque){
    auto& out=*static_cast<std::string*>(opaque);
    if(size&&count>(max_html-out.size())/size)return 0;
    auto n=size*count;try{out.append(p,n);}catch(...){return 0;}return n;
}
using Dom=std::unique_ptr<xmlDoc,decltype(&xmlFreeDoc)>;
using XPath=std::unique_ptr<xmlXPathContext,decltype(&xmlXPathFreeContext)>;
using Nodes=std::unique_ptr<xmlXPathObject,decltype(&xmlXPathFreeObject)>;
Dom parse(const std::string& html,const std::string& url){
    need(!html.empty()&&html.size()<=max_html,"invalid HTML size");
    Dom d(htmlReadMemory(html.data(),int(html.size()),url.c_str(),nullptr,
      HTML_PARSE_RECOVER|HTML_PARSE_NOERROR|HTML_PARSE_NOWARNING|HTML_PARSE_NONET),xmlFreeDoc);
    need(bool(d),"HTML parsing failed");return d;
}
std::string name(xmlNode* n){return n&&n->name?reinterpret_cast<const char*>(n->name):"";}
std::string prop(xmlNode* n,const char* key){
    xmlChar* v=xmlGetProp(n,BAD_CAST key);if(!v)return {};
    std::string s=reinterpret_cast<const char*>(v);xmlFree(v);return s;
}
std::string text(xmlNode* n){if(!n)return {};xmlChar* v=xmlNodeGetContent(n);if(!v)return {};
    auto s=clean(reinterpret_cast<const char*>(v));xmlFree(v);return s;}
std::vector<xmlNode*> select(xmlDoc* doc,xmlNode* node,const char* expression){
    XPath ctx(xmlXPathNewContext(doc),xmlXPathFreeContext);
    need(bool(ctx),"XPath allocation failed");if(node)ctx->node=node;
    Nodes xs(xmlXPathEvalExpression(BAD_CAST expression,ctx.get()),xmlXPathFreeObject);
    std::vector<xmlNode*> r;
    if(xs&&xs->nodesetval)for(int i=0;i<xs->nodesetval->nodeNr&&i<10000;++i)r.push_back(xs->nodesetval->nodeTab[i]);
    return r;
}
xmlNode* first(xmlDoc* d,xmlNode* n,const char* q){auto v=select(d,n,q);return v.empty()?nullptr:v.front();}
bool class_has(xmlNode* n,const char* c){
    return (" "+clean(prop(n,"class"))+" ").find(std::string(" ")+c+" ")!=std::string::npos;
}
bool excluded(xmlNode* n){
    for(;n&&n->type!=XML_DOCUMENT_NODE&&n->type!=XML_HTML_DOCUMENT_NODE;n=n->parent){
        if(n->type!=XML_ELEMENT_NODE)continue;
        auto t=name(n);
        if(t=="script"||t=="style"||t=="nav"||t=="footer"||t=="header"||t=="aside"||
           t=="form"||t=="noscript"||t=="svg"||t=="template"||t=="iframe"||
           t=="button"||prop(n,"aria-hidden")=="true"||xmlHasProp(n,BAD_CAST "hidden"))return true;
    }
    return false;
}
Document read_page(const std::string& html,const std::string& url){
    auto d=parse(html,url);
    Document r{url,text(first(d.get(),nullptr,"//title")),""};
    auto* root=first(d.get(),nullptr,"//main|//article|//*[@role='main']");
    if(!root)root=first(d.get(),nullptr,"//body");
    if(!root)return r;
    auto collect=[&](xmlNode* base){
        std::string out;std::set<std::string> seen;
        for(auto* n:select(d.get(),base,".//p|.//h1|.//h2|.//h3|.//h4|.//li|.//pre|.//blockquote|.//tr")){
            if(excluded(n))continue;
            auto s=text(n);if(s.size()<12||!seen.insert(s).second)continue;
            std::size_t links=0;
            for(auto* a:select(d.get(),n,".//a"))links+=text(a).size();
            if(s.size()<80&&links>s.size()/2)continue;
            if(out.size()+s.size()+1>max_text)break;
            out+=s;out+='\n';
        }
        return out;
    };
    r.text=collect(root);
    if(r.text.size()<80){auto* body=first(d.get(),nullptr,"//body");if(body&&body!=root){auto t=collect(body);if(t.size()>r.text.size())r.text=std::move(t);}}
    return r;
}
std::string unescape(CURL* curl,const std::string& s){
    int n=0;char* p=curl_easy_unescape(curl,s.c_str(),int(s.size()),&n);if(!p)return {};
    std::string out(p,n);curl_free(p);return out;
}
std::string query_value(const std::string& u,const std::string& key){
    Url x;if(curl_url_set(x.p,CURLUPART_URL,u.c_str(),0)!=CURLUE_OK)return {};
    auto q=x.get(CURLUPART_QUERY);
    for(std::size_t i=0;i<q.size();){auto e=q.find('&',i);auto part=q.substr(i,e==std::string::npos?e:e-i);
        if(part.rfind(key+"=",0)==0)return part.substr(key.size()+1);
        if(e==std::string::npos)break;i=e+1;}
    return {};
}
std::vector<Document> read_search(CURL* curl,const std::string& html,const std::string& base,Engine engine){
    auto d=parse(html,base);std::vector<Document> out;std::set<std::string> seen;
    const char* q=engine==Engine::duckduckgo?
      "//a[contains(concat(' ',normalize-space(@class),' '),' result__a ')]":
      "//li[contains(concat(' ',normalize-space(@class),' '),' b_algo ')]//h2/a";
    for(auto* a:select(d.get(),nullptr,q)){
        if(out.size()>=8)break;
        try{
            auto href=prop(a,"href");if(href.empty())continue;
            auto url=http_url(href,base);
            Url u;curl_url_set(u.p,CURLUPART_URL,url.c_str(),0);
            auto host=lower(u.get(CURLUPART_HOST));
            if(engine==Engine::duckduckgo&&(host=="duckduckgo.com"||host=="html.duckduckgo.com"||host=="www.duckduckgo.com")){
                auto dest=query_value(url,"uddg");if(dest.empty())continue;
                url=http_url(unescape(curl,dest));
            }
            if(engine==Engine::bing&&(host=="www.bing.com"||host=="bing.com"))continue;
            auto title=text(a);if(title.empty()||!seen.insert(url).second)continue;
            xmlNode* block=a;
            for(unsigned i=0;block&&i<8;++i,block=block->parent){
                if(block->type!=XML_ELEMENT_NODE){block=nullptr;break;}
                if(class_has(block,engine==Engine::duckduckgo?"result":"b_algo"))break;
            }
            auto* snippet=block?first(d.get(),block,engine==Engine::duckduckgo?
                ".//*[contains(concat(' ',normalize-space(@class),' '),' result__snippet ')]":
                ".//*[contains(concat(' ',normalize-space(@class),' '),' b_caption ')]//p"):nullptr;
            auto body=text(snippet);out.push_back({url,title,body.empty()?title:body});
        }catch(const std::runtime_error&){}
    }
    return out;
}
Filter filter_for(const std::string& q){
    Filter f{};std::set<std::string> seen;std::string token;
    auto add=[&]{
        if(token.size()>=3&&token.size()<=term_capacity&&f.count<max_terms&&seen.insert(token).second){
            f.lengths[f.count]=unsigned(token.size());std::memcpy(f.terms[f.count++],token.data(),token.size());
        }token.clear();
    };
    for(unsigned char c:lower(q)){if((c>='a'&&c<='z')||(c>='0'&&c<='9'))token+=char(c);else add();}add();return f;
}
unsigned cpu_score(const Record& r,const Filter& f){
    auto s=lower(std::string(r.text,r.length));unsigned score=0;
    for(unsigned i=0;i<f.count;++i){std::string t(f.terms[i],f.lengths[i]);for(std::size_t at=0;(at=s.find(t,at))!=std::string::npos;++at)++score;}
    return score;
}
}
struct Reader::Impl {
    Options opt;CURL* curl=nullptr;
    explicit Impl(Options o):opt(std::move(o)){
        need(curl_global_init(CURL_GLOBAL_DEFAULT)==CURLE_OK,"curl initialization failed");
        curl=curl_easy_init();if(!curl){curl_global_cleanup();throw std::runtime_error("curl handle failed");}
    }
    ~Impl(){curl_easy_cleanup(curl);curl_global_cleanup();}
    std::pair<std::string,std::string> download(std::string url){
        for(unsigned redirects=0;redirects<5;++redirects){
            url=http_url(url);std::string body;
            curl_easy_reset(curl);
            curl_easy_setopt(curl,CURLOPT_URL,url.c_str());
            curl_easy_setopt(curl,CURLOPT_PROTOCOLS_STR,"http,https");
            curl_easy_setopt(curl,CURLOPT_FOLLOWLOCATION,0L);
            curl_easy_setopt(curl,CURLOPT_PROXY,"");
            curl_easy_setopt(curl,CURLOPT_IPRESOLVE,CURL_IPRESOLVE_V4);
            curl_easy_setopt(curl,CURLOPT_OPENSOCKETFUNCTION,open_public);
            curl_easy_setopt(curl,CURLOPT_NOSIGNAL,1L);
            curl_easy_setopt(curl,CURLOPT_SSL_VERIFYPEER,1L);
            curl_easy_setopt(curl,CURLOPT_SSL_VERIFYHOST,2L);
            curl_easy_setopt(curl,CURLOPT_TIMEOUT_MS,long(opt.timeout_ms));
            curl_easy_setopt(curl,CURLOPT_CONNECTTIMEOUT_MS,5000L);
            curl_easy_setopt(curl,CURLOPT_USERAGENT,opt.user_agent.c_str());
            curl_easy_setopt(curl,CURLOPT_ACCEPT_ENCODING,"");
            curl_slist* headers=nullptr;
            headers=curl_slist_append(headers,"Accept: text/html,application/xhtml+xml;q=0.9");
            headers=curl_slist_append(headers,"Accept-Language: en-US,en;q=0.8");
            curl_easy_setopt(curl,CURLOPT_HTTPHEADER,headers);
            curl_easy_setopt(curl,CURLOPT_WRITEFUNCTION,write_body);
            curl_easy_setopt(curl,CURLOPT_WRITEDATA,&body);
            const auto code=curl_easy_perform(curl);
            curl_easy_setopt(curl,CURLOPT_HTTPHEADER,nullptr);curl_slist_free_all(headers);
            need(code==CURLE_OK,curl_easy_strerror(code));
            long status=0;curl_easy_getinfo(curl,CURLINFO_RESPONSE_CODE,&status);
            if(status==301||status==302||status==303||status==307||status==308){
                char* location=nullptr;curl_easy_getinfo(curl,CURLINFO_REDIRECT_URL,&location);
                need(location&&*location,"redirect without URL");url=http_url(location,url);continue;
            }
            if(status<200||status>=300)throw std::runtime_error("HTTP "+std::to_string(status)+"; request not accepted");
            char* type=nullptr;curl_easy_getinfo(curl,CURLINFO_CONTENT_TYPE,&type);
            auto mime=lower(type?type:"");
            need(mime.find("text/html")==0||mime.find("application/xhtml+xml")==0,"response is not HTML");
            return {url,std::move(body)};
        }
        throw std::runtime_error("too many redirects");
    }
};
Reader::Reader(Options opt):impl_(new Impl(std::move(opt))){}
Reader::~Reader(){delete impl_;}
std::vector<Document> Reader::search(const std::string& query){
    need(!query.empty()&&query.size()<=2048,"invalid query");
    auto* p=curl_easy_escape(impl_->curl,query.c_str(),int(query.size()));
    need(p!=nullptr,"query encoding failed");std::string encoded=p;curl_free(p);
    auto engine=impl_->opt.engine;
    auto response=impl_->download((engine==Engine::duckduckgo?
      "https://html.duckduckgo.com/html/?q=":"https://www.bing.com/search?q=")+encoded);
    auto docs=read_search(impl_->curl,response.second,response.first,engine);
    need(!docs.empty(),"no readable HTML search results; provider may have declined the request or changed markup");
    return docs;
}
Document Reader::fetch(const std::string& url){
    auto response=impl_->download(url);auto d=read_page(response.second,response.first);
    need(!d.text.empty(),"no readable HTML page content");return d;
}
std::string Reader::rank(const std::vector<Document>& docs,const std::string& query){
    struct Passage{std::size_t source;Record record;unsigned score=0;};
    std::vector<Passage> passages;
    for(std::size_t i=0;i<docs.size()&&passages.size()<batch_size;++i){
        auto remaining=clean(docs[i].text);
        for(unsigned j=0;j<32&&!remaining.empty()&&passages.size()<batch_size;++j){
            auto s=clip(remaining,capacity);if(s.size()<remaining.size()){auto p=s.rfind(' ');if(p!=std::string::npos&&p>s.size()/2)s.resize(p);}
            if(s.empty())break;
            Record r{};r.sequence=passages.size()+1;r.length=unsigned(s.size());std::memcpy(r.text,s.data(),s.size());
            passages.push_back({i,r});remaining.erase(0,s.size());while(!remaining.empty()&&remaining.front()==' ')remaining.erase(0,1);
        }
    }
    need(!passages.empty(),"no passages");
    auto f=filter_for(query);bool gpu_ok=false;
#ifdef FABRIC_CUDA
    if(impl_->opt.gpu&&f.count){
        std::array<Record,batch_size> input{};std::array<Result,batch_size> output{};
        for(std::size_t i=0;i<passages.size();++i)input[i]=passages[i].record;
        const unsigned n=unsigned(passages.size());
        gpu_ok=gpu_submit(0,input.data(),n,f,true)&&gpu_collect(0,output.data(),n);
        if(gpu_ok)for(unsigned i=0;i<n;++i)if(output[i].sequence!=input[i].sequence||output[i].revision!=f.revision){gpu_ok=false;break;}
        if(gpu_ok)for(unsigned i=0;i<n;++i)passages[i].score=output[i].score;
        else std::cerr<<"web_gpu_rank_fallback=cpu\n";
    }
#endif
    if(!gpu_ok)for(auto& p:passages)p.score=cpu_score(p.record,f);
    std::cerr<<"web_passages="<<passages.size()<<" rank_backend="<<(gpu_ok?"cuda":"cpu")<<"\n";
    std::stable_sort(passages.begin(),passages.end(),[](const auto& a,const auto& b){return a.score>b.score;});
    std::set<std::size_t> seen;std::vector<std::size_t> order;
    for(std::size_t i=0;i<passages.size();++i)if(seen.insert(passages[i].source).second)order.push_back(i);
    for(std::size_t i=0;i<passages.size();++i)if(std::find(order.begin(),order.end(),i)==order.end())order.push_back(i);
    std::string result;
    for(auto i:order){const auto& p=passages[i];const auto& d=docs[p.source];
        if(d.url.size()>500)continue;
        auto block="Source: "+d.url+"\n"+clip(d.title,72)+" | "+std::string(p.record.text,p.record.length)+"\n";
        if(result.size()+block.size()>max_result)continue;
        result+=block;
    }
    need(!result.empty(),"no source passages within result budget");return result;
}
void self_test(){
    Reader reader;
    auto d=read_page("<html><title>GPU &amp; DMA</title><body><nav><p>Ignore navigation here</p></nav><main><h1>GPU communication</h1><p>CUDA can transfer data asynchronously.</p><p>Warp shuffles share values among lanes.</p></main></body></html>","https://example.com/");
    need(d.title=="GPU & DMA"&&d.text.find("Warp shuffles")!=std::string::npos&&d.text.find("Ignore navigation")==std::string::npos,"reader fixture failed");
    auto* c=curl_easy_init();need(c!=nullptr,"fixture curl");
    auto rows=read_search(c,"<div class='result'><a class='result__a' href='//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2FCase'>Example</a><a class='result__snippet'>GPU events</a></div>","https://html.duckduckgo.com/html/",Engine::duckduckgo);
    curl_easy_cleanup(c);
    need(rows.size()==1&&rows[0].url=="https://example.com/Case"&&rows[0].text=="GPU events","search fixture failed");
    auto ranked=reader.rank({d},"warp");
    need(ranked.find("https://example.com/")!=std::string::npos,"ranking fixture failed");
    sockaddr_in addr{};addr.sin_family=AF_INET;addr.sin_addr.s_addr=htonl(0x7f000001);
    need(!public_v4(reinterpret_cast<sockaddr*>(&addr)),"loopback policy fixture failed");
    std::cout<<"web_native_self_test=yes html_parser=yes search_parser=yes ranking=yes public_address_policy=yes\n";
}
}
