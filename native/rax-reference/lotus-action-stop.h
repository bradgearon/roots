#pragma once
#include <string_view>

namespace roots::rax2::lotus {
// The native stream only recognizes the reserved, complete line delimiter
// on an explicitly framed action. The managed scope/revision/parser checks
// still authorize all tools; this helper never interprets source bytes.
inline bool action_end(std::string_view text) noexcept {
    const auto first=text.find_first_not_of(" \t\r\n");
    if(first==std::string_view::npos)return false;
    text.remove_prefix(first);
    const auto line=text.find('\n');
    if(line==std::string_view::npos)return false;
    auto head=text.substr(0,line);
    if(head.ends_with('\r'))head.remove_suffix(1);
    const bool framed=head.starts_with("@@CREATE ")||head.starts_with("@@REPLACE ")||
        head.starts_with("@@READ ")||head.starts_with("@@LIST ")||head.starts_with("@@SEARCH ")||
        head.starts_with("@@REPLAN ")||head=="@@REPLAN"||head=="@@VALIDATE"||
        head=="@@PLAN"||head=="@@FINISH"||head=="@@READ_BATCH"||
        head=="@@SEARCH_BATCH"||head=="@@CREATE_BATCH"||head.starts_with("<tool_call>CREATE ");
    if(!framed)return false;
    // Ordinary EOS remains supported. No stop on a partial/embedded marker
    // or on prose that quotes the delimiter. Never truncate a sampled token.
    while(text.ends_with('\n')||text.ends_with('\r'))text.remove_suffix(1);
    return text.ends_with("\n@@END")&&text.find("\n@@END\n")==std::string_view::npos;
}
}
