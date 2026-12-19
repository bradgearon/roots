#include "lotus-action-stop.h"
#include <cassert>
int main(){
    using roots::rax2::lotus::action_end;
    assert(action_end("@@CREATE x.cpp\nint x;\n@@END"));
    assert(action_end("@@READ_BATCH\na.h\nb.h\n@@END\n"));
    assert(action_end("<tool_call>CREATE a.cpp\nint a;\n@@END"));
    assert(!action_end("@@CREATE a.cpp\nint a;\n@@EN"));
    assert(!action_end("@@CREATE a.cpp\nint a; // @@END"));
    assert(!action_end("Here is a plan:\n@@END"));
    assert(!action_end("@@CREATE a.cpp\n@@END\n@@CREATE b.cpp\n@@END"));
}
