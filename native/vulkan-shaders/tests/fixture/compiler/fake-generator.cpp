// Tiny stand-in for glslc and the pinned shader generator. Tests the
// real cache CMake graph without requiring a Vulkan SDK or GPU.
#include <fstream>
#include <string>
#include <map>
int main(int argc,char ** argv) {
    if(argc>1 && std::string(argv[1])=="-o") return 0; // feature test
    std::map<std::string,std::string> args;
    for(int i=1;i+1<argc;i+=2) args[argv[i]]=argv[i+1];
    const auto cpp=args["--target-cpp"];
    if(cpp.empty()) {
        std::ofstream f(args["--target-hpp"]);
        f<<"#pragma once\nextern const unsigned char fixture_shader[4];\n";
        return f?0:1;
    }
    std::ofstream f(cpp);
    f<<"#include \"ggml-vulkan-shaders.hpp\"\nconst unsigned char fixture_shader[4]={3,2,1,0};\n";
    return f?0:1;
}
