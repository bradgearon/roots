#include "rax-chat-template.h"
#include "../computational-tensor/native-chat-template.h"

namespace roots::rax2::chat {
std::string render(llama_model* model,const std::string& user){
    // Same embedded-template renderer and default nonthinking
    // user turn as the native RCT generation interface.
    return roots::rct::chat::render(model,user);
}
}
