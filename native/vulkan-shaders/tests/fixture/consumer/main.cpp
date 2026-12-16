#include "ggml-vulkan-shaders.hpp"
#ifndef GGML_VULKAN_COOPMAT_GLSLC_SUPPORT
#error Cached feature manifest was not applied
#endif
int main(){return fixture_shader[0]==3 && fixture_shader[3]==0?0:1;}
