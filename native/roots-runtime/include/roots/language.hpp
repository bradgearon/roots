#pragma once
#include "roots/mixed.hpp"
#include <sstream>
#include <map>
#include <set>
#include <cmath>
#include <string_view>
#include <tuple>
namespace roots::runtime::language {
// LLM output is intent, not trusted code. Names resolve only against a
// caller-authorized catalog. No file paths, native handles or peer addresses.
enum class Role { activation, weight, scalar };
struct Port {Role role;std::string contract;uint64_t bytes;};
inline bool compatible(const Port& a,const Port& b){
    return a.role==b.role&&a.contract==b.contract&&a.bytes==b.bytes;
}
struct Buffer {std::string name;uint64_t object;Port port;std::string endpoint;bool initialized,writable;bool peer_ingress=false;};
struct Remote {std::string name;size_t peer;Port port;std::string endpoint;};
struct Link {std::string from,to;double bytes_per_us,setup_us;bool qualified;};
// Stage identity must include model/weight generation; activation contract
// includes layout, type, and semantic interface (not merely dimensions).
// Symbolic tensor object IDs 1,2,3 are input, weight, output.
struct Stage {std::string name;Port input,weight,output;isa::program program;};
struct Storage {std::string name;size_t reader;uint64_t offset;Port port;std::string endpoint;};
struct Catalog {std::vector<Buffer> buffers;std::vector<Remote> remotes;std::vector<Stage> stages;std::vector<Link> links;std::vector<Storage> storage;};
struct Result {mixed::Program program;std::vector<std::string> decisions;std::vector<uint64_t> outputs;};
inline bool identifier(std::string_view s){
    if(s.empty()||s.size()>128)return false;
    for(char ch:s)if(!((ch>='a'&&ch<='z')||(ch>='A'&&ch<='Z')||(ch>='0'&&ch<='9')||ch=='_'||ch=='.'||ch=='-'||ch==':'))return false;
    return true;
}
inline void port(const Port& p){
    if(!p.bytes||!identifier(p.contract)||(p.role!=Role::weight&&p.role!=Role::activation&&p.role!=Role::scalar)||(p.role==Role::scalar&&p.bytes!=4))throw std::invalid_argument("intent port");
}
void validate_stage(const Stage& s);
Result compile(std::string_view text,const Catalog& catalog);
}
