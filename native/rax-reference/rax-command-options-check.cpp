#include "rax-command-options.h"
#include <vector>
#include <iostream>
static roots_rax_runtime_policy policy;
extern "C" void roots_rax_runtime_policy_set(roots_rax_runtime_policy p) noexcept {policy=p;}
extern "C" roots_rax_runtime_policy roots_rax_runtime_policy_get() noexcept {return policy;}
static void need(bool ok){if(!ok)throw std::runtime_error("RAX CLI regression");}
static void parse(std::vector<std::string> args){
    std::vector<char*> argv;
    for(auto& a:args)argv.push_back(a.data());
    roots::rax2::command::parse(int(argv.size()),argv.data(),0);
}
static bool rejected(std::vector<std::string> args){
    try{parse(std::move(args));return false;}catch(const std::invalid_argument&){return true;}
}
int main()try{
    namespace cmd=roots::rax2::command;
    parse({"--elastic-kv","--attention=mesh","--mesh-tma","--mesh-tma-mma","auto",
        "--kv-index","--kv-canonical","--segment-memo-mib","128",
        "--routed-prefill-width","32","--no-async-operation-restore","--operation-memo-mib","0"});
    need(policy.attention==2&&policy.tma&&policy.mma==2&&policy.index&&policy.canonical&&policy.segment_memo);
    need(!cmd::enabled("--async-operation-restore",true)&&std::string_view(cmd::get("--operation-memo-mib"))=="0");
    need(std::string_view(cmd::get("--routed-prefill-width"))=="32");
    parse({});need(!policy.attention&&!policy.tma&&!policy.index&&cmd::enabled("--async-operation-restore",true));
    need(rejected({"--routed-prefill-width","0"})&&rejected({"--routed-prefill-width","33"}));
    need(rejected({"--mesh-tma"})&&rejected({"--kv-canonical","--attention","mesh","--mesh-tma"}));
    need(rejected({"--attention","mesh","--attention","stock"}));
    need(rejected({"--async-operation-restore","--no-async-operation-restore"}));
    parse({"--accept-cache-upgrade"});need(cmd::enabled("--accept-cache-upgrade"));
    parse({"--reuse-archive","C:/cache/slots-8/model.rax"});
    need(std::string_view(cmd::get("--reuse-archive"))=="C:/cache/slots-8/model.rax");
    need(rejected({"--accept-cache-upgrade","--reuse-archive","old.rax"}));
    need(rejected({"--accept-cache-upgrade","--persist-archive","old.rax"}));
    need(rejected({"--unknown"}));
    std::cout<<"rax_command_options=passed explicit_argv=yes\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
