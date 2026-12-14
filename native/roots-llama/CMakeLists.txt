cmake_minimum_required(VERSION 3.18)
project(roots_llama LANGUAGES C CXX)
set(ROOTS_LLAMA_SOURCE "" CACHE PATH "Clean llama.cpp b11960 source checkout")
option(ROOTS_LLAMA_CUDA "Build the native GGML CUDA backend" ON)
option(ROOTS_LLAMA_VMM "Experimental stable-address CUDA weight backing" OFF)
option(ROOTS_LLAMA_LIVE_GRAPH "Experimental live weight paging and native graph windows" OFF)
if(NOT EXISTS "${ROOTS_LLAMA_SOURCE}/include/llama.h")
  message(FATAL_ERROR "Set ROOTS_LLAMA_SOURCE to a clean llama.cpp b11960 checkout")
endif()
find_package(Git REQUIRED)
execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${ROOTS_LLAMA_SOURCE}" rev-parse HEAD
  RESULT_VARIABLE git_result OUTPUT_VARIABLE upstream OUTPUT_STRIP_TRAILING_WHITESPACE)
if(NOT git_result EQUAL 0 OR NOT upstream STREQUAL "8642541b255bfb5dc39cd351a178be09013a55d6")
  message(FATAL_ERROR "Roots llama adapter requires pinned b11960 source")
endif()
execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${ROOTS_LLAMA_SOURCE}" diff --quiet HEAD --
  RESULT_VARIABLE dirty)
if(NOT dirty EQUAL 0)
  message(FATAL_ERROR "Use a separate clean llama.cpp checkout; do not patch the qualified engine")
endif()
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
set(GGML_CUDA "${ROOTS_LLAMA_CUDA}" CACHE BOOL "" FORCE)
set(GGML_VULKAN OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
add_subdirectory("${ROOTS_LLAMA_SOURCE}" llama-upstream EXCLUDE_FROM_ALL)
add_executable(roots-llama main.cpp)
include("${CMAKE_CURRENT_SOURCE_DIR}/mapped-loader.cmake")
add_executable(roots-llama-map-check ../memory-fabric/rootsmap-reader-check.cpp)
target_compile_features(roots-llama-map-check PRIVATE cxx_std_17)
find_package(Threads REQUIRED)
target_link_libraries(roots-llama PRIVATE Threads::Threads)
target_link_libraries(roots-llama-map-check PRIVATE Threads::Threads)
if(WIN32)
  target_compile_definitions(roots-llama-map-check PRIVATE NOMINMAX _WIN32_WINNT=0x0A00)
endif()
target_compile_features(roots-llama PRIVATE cxx_std_17)
# The experimental host-weight copy hook uses the pinned context getter.
target_include_directories(roots-llama PRIVATE "${ROOTS_LLAMA_SOURCE}/src")
target_link_libraries(roots-llama PRIVATE llama ggml)
if(ROOTS_LLAMA_VMM)
  if(NOT ROOTS_LLAMA_CUDA OR GGML_CUDA_NO_VMM OR NOT TARGET ggml-cuda)
    message(FATAL_ERROR "ROOTS_LLAMA_VMM requires CUDA and driver VMM")
  endif()
  include("${CMAKE_CURRENT_SOURCE_DIR}/weight-vmm.cmake")
  find_package(CUDAToolkit REQUIRED)
  find_package(Threads REQUIRED)
  target_link_libraries(roots-llama PRIVATE CUDA::cuda_driver Threads::Threads)
endif()
if(ROOTS_LLAMA_LIVE_GRAPH)
  if(NOT ROOTS_LLAMA_VMM)
    message(FATAL_ERROR "ROOTS_LLAMA_LIVE_GRAPH requires ROOTS_LLAMA_VMM")
  endif()
  include("${CMAKE_CURRENT_SOURCE_DIR}/live-graph.cmake")
  include("${CMAKE_CURRENT_SOURCE_DIR}/rct-omit.cmake")
endif()
if(WIN32)
  target_compile_definitions(roots-llama PRIVATE NOMINMAX _WIN32_WINNT=0x0A00)
endif()
install(TARGETS roots-llama RUNTIME DESTINATION bin)

option(ROOTS_LLAMA_RCT_PROBE "Build local RCT activation and decoder quality probe" OFF)
if(ROOTS_LLAMA_RCT_PROBE)
  add_executable(rct-spark-probe ../computational-tensor/spark-probe.cpp)
  target_compile_features(rct-spark-probe PRIVATE cxx_std_17)
  target_link_libraries(rct-spark-probe PRIVATE llama ggml)
  add_executable(rct-layer-probe ../computational-tensor/spark-layer-probe.cpp)
  target_compile_features(rct-layer-probe PRIVATE cxx_std_17)
  target_link_libraries(rct-layer-probe PRIVATE llama ggml)
  if(WIN32)
    target_compile_definitions(rct-spark-probe PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
    target_compile_definitions(rct-layer-probe PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
  endif()
endif()

# A targeted native RFF1 live scheduler probe, sharing the pinned hook and
# standalone CUDA kernels. Keep the normal llama and probe paths unchanged.
if(ROOTS_LLAMA_RCT_PROBE AND ROOTS_LLAMA_LIVE_GRAPH AND ROOTS_LLAMA_CUDA)
  enable_language(CUDA)
  add_executable(rct-live-probe ../computational-tensor/live-ffn-probe.cpp ../computational-tensor/bridge-gpu.cu)
  target_compile_features(rct-live-probe PRIVATE cxx_std_17)
  set_target_properties(rct-live-probe PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
  target_compile_definitions(rct-live-probe PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
  target_link_libraries(rct-live-probe PRIVATE llama ggml CUDA::cuda_driver CUDA::cudart Threads::Threads)
endif()

if(ROOTS_LLAMA_RCT_PROBE AND ROOTS_LLAMA_LIVE_GRAPH AND ROOTS_LLAMA_CUDA)
  # Extend the generated probe, keeping the original hash-bound encoder source intact.
  set(rct_general_source "${CMAKE_CURRENT_SOURCE_DIR}/../computational-tensor/whole-model-probe.cpp")
  file(READ "${rct_general_source}" rct_general_text)
  set(old [=[(s.type==0||s.type==1||s.type==8||s.type==30)]=])
  set(new [=[(s.type==0||s.type==1||s.type==8||s.type==12||s.type==13||s.type==14||s.type==30)]=])
  string(FIND "${rct_general_text}" "${old}" pos)
  if(pos EQUAL -1)
    message(FATAL_ERROR "RCT general codec anchor changed")
  endif()
  string(REPLACE "${old}" "${new}" rct_general_text "${rct_general_text}")
  set(old [=[mp.n_gpu_layers=256;]=])
  set(new [=[mp.n_gpu_layers=256;
    if(const char* value=std::getenv("ROOTS_RCT_GPU_LAYERS")){
        std::size_t used=0;const int layers=std::stoi(value,&used);
        require(used==std::strlen(value)&&layers>=2&&layers<=256,"RCT GPU layer placement");
        mp.n_gpu_layers=layers;
    }]=])
  string(FIND "${rct_general_text}" "${old}" pos)
  if(pos EQUAL -1)
    message(FATAL_ERROR "RCT general placement anchor changed")
  endif()
  string(REPLACE "${old}" "${new}" rct_general_text "${rct_general_text}")
  # Instrument only the generated probe; keep the original encoder source stable.
  set(old [=[    // Canonical row-major tile order. Keep only one source tile in memory.]=])
  set(new [=[    const auto total_tiles=uint64_t((s.rows+2047u)/2048u)*((s.cols+4095u)/4096u);
    const bool progress=std::getenv("ROOTS_PROGRESS")&&std::string(std::getenv("ROOTS_PROGRESS"))=="1";
    auto tile_progress=[&](const char* phase){
        if(progress)std::cout<<"rct_tile_progress=yes id="<<s.id<<" done="<<p.tiles.size()
            <<" total="<<total_tiles<<" phase="<<phase<<std::endl;
    };
    // Canonical row-major tile order. Keep only one source tile in memory.]=])
  string(FIND "${rct_general_text}" "${old}" pos)
  if(pos EQUAL -1)
    message(FATAL_ERROR "RCT progress tile anchor changed")
  endif()
  string(REPLACE "${old}" "${new}" rct_general_text "${rct_general_text}")
  set(old [=[        auto w=read_tile(f,s,r,c,rows,cols);]=])
  set(new [=[        tile_progress("read-and-calibrate");
        auto w=read_tile(f,s,r,c,rows,cols);]=])
  string(REPLACE "${old}" "${new}" rct_general_text "${rct_general_text}")
  set(old [=[        auto variants=compress(w,{rows,cols,5,0},2);]=])
  set(new [=[        tile_progress("compress");
        auto variants=compress(w,{rows,cols,5,0},2);]=])
  string(REPLACE "${old}" "${new}" rct_general_text "${rct_general_text}")
  set(old [=[                auto trial=feedback::refine(q,w,train,2.0,2);]=])
  set(new [=[                tile_progress("refine");
                auto trial=feedback::refine(q,w,train,2.0,2);]=])
  string(REPLACE "${old}" "${new}" rct_general_text "${rct_general_text}")
  set(old [=[        p.tiles.push_back({r,c,std::move(o)});weights+=w.size();]=])
  set(new [=[        p.tiles.push_back({r,c,std::move(o)});weights+=w.size();
        tile_progress("verified");]=])
  string(REPLACE "${old}" "${new}" rct_general_text "${rct_general_text}")
  # Compile-time quality policy: preserve the hash-bound original encoder and full diagnostic path.
  set(old [=[struct Whole{]=])
  set(new [=[#include "compile-audit.h"
struct Whole{]=])
  string(FIND "${rct_general_text}" "${old}" pos)
  if(pos EQUAL -1)
    message(FATAL_ERROR "RCT compile quality anchor changed")
  endif()
  string(REPLACE "${old}" "${new}" rct_general_text "${rct_general_text}")
  set(old [=[                std::vector<double> ref;
                if(op==1){]=])
  set(new [=[                if(op==1&&roots::rct::compile_audit::quick()){
                    std::vector<float> a(e.s.cols),y(e.s.rows);
                    ggml_backend_tensor_get(x,a.data(),0,a.size()*sizeof(float));
                    ggml_backend_tensor_get(t,y.data(),0,y.size()*sizeof(float));
                    g.audit_bytes+=(a.size()+y.size())*sizeof(float);
                    auto rel=roots::rct::compile_audit::sampled_matvec(e.program,a.data(),y.data());
                    g.max_rel=std::max(g.max_rel,rel);
                    e.seen|=op;++g.requests;return 1;
                }
                std::vector<double> ref;
                if(op==1){]=])
  string(FIND "${rct_general_text}" "${old}" pos)
  if(pos EQUAL -1)
    message(FATAL_ERROR "RCT compile quality anchor changed")
  endif()
  string(REPLACE "${old}" "${new}" rct_general_text "${rct_general_text}")
  set(old [=[static Trial trial(llama_model* model,const char* prompt,Whole* native,const Trial* teacher){]=])
  set(new [=[static Trial trial(llama_model* model,const char* prompt,Whole* native,const Trial* teacher,unsigned steps=12){]=])
  string(FIND "${rct_general_text}" "${old}" pos)
  if(pos EQUAL -1)
    message(FATAL_ERROR "RCT compile quality anchor changed")
  endif()
  string(REPLACE "${old}" "${new}" rct_general_text "${rct_general_text}")
  set(old [=[    for(unsigned j=0;j<12;++j){
        auto* l=llama_get_logits_ith(ctx.get(),-1);]=])
  set(new [=[    for(unsigned j=0;j<steps;++j){
        auto* l=llama_get_logits_ith(ctx.get(),-1);]=])
  string(FIND "${rct_general_text}" "${old}" pos)
  if(pos EQUAL -1)
    message(FATAL_ERROR "RCT compile quality anchor changed")
  endif()
  string(REPLACE "${old}" "${new}" rct_general_text "${rct_general_text}")
  set(old [=[        if(j<11){x={t};start=Clock::now();go(x);r.decode+=ms(start);}]=])
  set(new [=[        if(j+1<steps){x={t};start=Clock::now();go(x);r.decode+=ms(start);}]=])
  string(FIND "${rct_general_text}" "${old}" pos)
  if(pos EQUAL -1)
    message(FATAL_ERROR "RCT compile quality anchor changed")
  endif()
  string(REPLACE "${old}" "${new}" rct_general_text "${rct_general_text}")
  set(old [=[    const char* warm="Describe the parts of a small sailboat.";]=])
  set(new [=[    const bool quick=roots::rct::compile_audit::quick();
    const unsigned prompt_count=quick?2:8,steps=quick?8:12;
    const char* warm="Describe the parts of a small sailboat.";]=])
  string(FIND "${rct_general_text}" "${old}" pos)
  if(pos EQUAL -1)
    message(FATAL_ERROR "RCT compile quality anchor changed")
  endif()
  string(REPLACE "${old}" "${new}" rct_general_text "${rct_general_text}")
  set(old [=[    auto stock_before=free_gpu();auto stock=open_model(model);auto stock_after=free_gpu();]=])
  set(new [=[    std::cout<<"rct_quality_progress=yes phase=stock_load policy="<<(quick?"quick":"full")<<" teacher_tokens="<<prompt_count*steps<<std::endl;
    auto stock_before=free_gpu();auto stock=open_model(model);auto stock_after=free_gpu();]=])
  string(FIND "${rct_general_text}" "${old}" pos)
  if(pos EQUAL -1)
    message(FATAL_ERROR "RCT compile quality anchor changed")
  endif()
  string(REPLACE "${old}" "${new}" rct_general_text "${rct_general_text}")
  set(old [=[    (void)trial(stock.get(),warm,nullptr,nullptr);
    for(auto prompt:prompts){
        auto t=trial(stock.get(),prompt,nullptr,nullptr);stock_prefill+=t.prefill;stock_decode+=t.decode;teacher.push_back(std::move(t));
    }]=])
  set(new [=[    if(!quick)(void)trial(stock.get(),warm,nullptr,nullptr);
    for(unsigned i=0;i<prompt_count;++i){
        auto t=trial(stock.get(),prompts[quick?i*3:i],nullptr,nullptr,steps);stock_prefill+=t.prefill;stock_decode+=t.decode;teacher.push_back(std::move(t));
        std::cout<<"rct_quality_progress=yes phase=stock done="<<i+1<<" total="<<prompt_count<<std::endl;
    }]=])
  string(FIND "${rct_general_text}" "${old}" pos)
  if(pos EQUAL -1)
    message(FATAL_ERROR "RCT compile quality anchor changed")
  endif()
  string(REPLACE "${old}" "${new}" rct_general_text "${rct_general_text}")
  set(old [=[    auto candidate_before=free_gpu();]=])
  set(new [=[    std::cout<<"rct_quality_progress=yes phase=compressed_load"<<std::endl;
    auto candidate_before=free_gpu();]=])
  string(FIND "${rct_general_text}" "${old}" pos)
  if(pos EQUAL -1)
    message(FATAL_ERROR "RCT compile quality anchor changed")
  endif()
  string(REPLACE "${old}" "${new}" rct_general_text "${rct_general_text}")
  set(old [=[    {auto ctx=context(candidate.get(),nullptr);auto x=tokens(llama_model_get_vocab(candidate.get()),"Test.");]=])
  set(new [=[    if(!quick){auto ctx=context(candidate.get(),nullptr);auto x=tokens(llama_model_get_vocab(candidate.get()),"Test.");]=])
  string(FIND "${rct_general_text}" "${old}" pos)
  if(pos EQUAL -1)
    message(FATAL_ERROR "RCT compile quality anchor changed")
  endif()
  string(REPLACE "${old}" "${new}" rct_general_text "${rct_general_text}")
  set(old [=[    auto warm_run=trial(candidate.get(),warm,&native,nullptr);
    (void)warm_run;
    for(auto& e:native.entries)require(e.seen==e.s.ops,"whole native audit coverage");
    native.audit=false;auto start_requests=native.requests,start_matmuls=native.matmuls,start_lookups=native.lookups;]=])
  set(new [=[    if(!quick){
        (void)trial(candidate.get(),warm,&native,nullptr);
        for(auto& e:native.entries)require(e.seen==e.s.ops,"whole native audit coverage");
        native.audit=false;
    }
    auto start_requests=native.requests,start_matmuls=native.matmuls,start_lookups=native.lookups;]=])
  string(FIND "${rct_general_text}" "${old}" pos)
  if(pos EQUAL -1)
    message(FATAL_ERROR "RCT compile quality anchor changed")
  endif()
  string(REPLACE "${old}" "${new}" rct_general_text "${rct_general_text}")
  set(old [=[    for(unsigned i=0;i<8;++i){
        auto t=trial(candidate.get(),prompts[i],&native,&teacher[i]);prefill+=t.prefill;decode+=t.decode;]=])
  set(new [=[    for(unsigned i=0;i<prompt_count;++i){
        auto t=trial(candidate.get(),prompts[quick?i*3:i],&native,&teacher[i],steps);prefill+=t.prefill;decode+=t.decode;
        if(quick&&i==0){for(auto& e:native.entries)require(e.seen==e.s.ops,"whole native audit coverage");native.audit=false;}]=])
  string(FIND "${rct_general_text}" "${old}" pos)
  if(pos EQUAL -1)
    message(FATAL_ERROR "RCT compile quality anchor changed")
  endif()
  string(REPLACE "${old}" "${new}" rct_general_text "${rct_general_text}")
  set(old [=[            for(unsigned k=0;k<a.size();++k)kl+=std::exp(double(a[k])-za)*(double(a[k])-za-double(b[k])+zb);
        }
    }]=])
  set(new [=[            for(unsigned k=0;k<a.size();++k)kl+=std::exp(double(a[k])-za)*(double(a[k])-za-double(b[k])+zb);
        }
        std::cout<<"rct_quality_progress=yes phase=compressed done="<<i+1<<" total="<<prompt_count<<std::endl;
    }]=])
  string(FIND "${rct_general_text}" "${old}" pos)
  if(pos EQUAL -1)
    message(FATAL_ERROR "RCT compile quality anchor changed")
  endif()
  string(REPLACE "${old}" "${new}" rct_general_text "${rct_general_text}")
  set(old [=[require(count==96&&native.requests>start_requests]=])
  set(new [=[require(count==prompt_count*steps&&native.requests>start_requests]=])
  string(FIND "${rct_general_text}" "${old}" pos)
  if(pos EQUAL -1)
    message(FATAL_ERROR "RCT compile quality anchor changed")
  endif()
  string(REPLACE "${old}" "${new}" rct_general_text "${rct_general_text}")
  set(old [=[<<" no_hook_rejection=yes teacher_tokens="<<count]=])
  set(new [=[<<" no_hook_rejection="<<(quick?"not_tested":"yes")<<" quality_policy="<<(quick?"quick":"full")<<" projection_audit="<<(quick?"sampled":"full")<<" teacher_tokens="<<count]=])
  string(FIND "${rct_general_text}" "${old}" pos)
  if(pos EQUAL -1)
    message(FATAL_ERROR "RCT compile quality anchor changed")
  endif()
  string(REPLACE "${old}" "${new}" rct_general_text "${rct_general_text}")
  set(old [=[<<" stock_decode_tps="<<88000/stock_decode<<" compressed_decode_tps="<<88000/decode<<std::endl;]=])
  set(new [=[<<" stock_decode_tps="<<(1000.0*prompt_count*(steps-1))/stock_decode<<" compressed_decode_tps="<<(1000.0*prompt_count*(steps-1))/decode
        <<" timing_scope="<<(quick?"includes_first_audit":"warmed")<<std::endl;
    if(quick)return; // Actual free-running generation is tested by the package route benchmark.]=])
  string(FIND "${rct_general_text}" "${old}" pos)
  if(pos EQUAL -1)
    message(FATAL_ERROR "RCT compile quality anchor changed")
  endif()
  string(REPLACE "${old}" "${new}" rct_general_text "${rct_general_text}")
  string(PREPEND rct_general_text "#include <cstdlib>\n")
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/rct-general-probe.cpp.tmp" "${rct_general_text}")
  configure_file("${CMAKE_CURRENT_BINARY_DIR}/rct-general-probe.cpp.tmp" "${CMAKE_CURRENT_BINARY_DIR}/rct-general-probe.cpp" COPYONLY)
  # Only the standalone encoder uses the new GPU assignment/verification
  # adapters. The runtime's generated shared source retains its old CPU
  # reference and has no dependency on the optional encoder CUDA kernels.
  set(encoder_dir "${CMAKE_CURRENT_SOURCE_DIR}/../computational-tensor")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${encoder_dir}/refine-bench.cpp" "${encoder_dir}/spark-probe.cpp" "${rct_general_source}")
  file(READ "${encoder_dir}/refine-bench.cpp" encoder_refine)
  set(old [=[static std::vector<Packed> compress(]=])
  set(new [=[#include "encoder-assignment.h"
static std::vector<Packed> compress(]=])
  string(FIND "${encoder_refine}" "${old}" pos)
  if(pos EQUAL -1)
    message(FATAL_ERROR "RCT encoder assignment declaration anchor changed")
  endif()
  string(REPLACE "${old}" "${new}" encoder_refine "${encoder_refine}")
  set(old [=[    std::vector<U8> ids(w.size()/4);
    for(std::size_t b=0;b<blocks;++b){]=])
  set(new [=[    std::vector<U8> ids(w.size()/4);
    if(!rct_gpu_assign(w,dict,scales,ids))for(std::size_t b=0;b<blocks;++b){]=])
  string(FIND "${encoder_refine}" "${old}" pos)
  if(pos EQUAL -1)
    message(FATAL_ERROR "RCT encoder assignment loop anchor changed")
  endif()
  string(REPLACE "${old}" "${new}" encoder_refine "${encoder_refine}")
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/rct-encoder-refine.cpp.tmp" "${encoder_refine}")
  configure_file("${CMAKE_CURRENT_BINARY_DIR}/rct-encoder-refine.cpp.tmp" "${CMAKE_CURRENT_BINARY_DIR}/rct-encoder-refine.cpp" COPYONLY)
  file(READ "${encoder_dir}/spark-probe.cpp" encoder_spark)
  string(REPLACE [=[#include "refine-bench.cpp"]=] [=[#include "rct-encoder-refine.cpp"]=] encoder_spark "${encoder_spark}")
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/rct-encoder-spark.cpp.tmp" "${encoder_spark}")
  configure_file("${CMAKE_CURRENT_BINARY_DIR}/rct-encoder-spark.cpp.tmp" "${CMAKE_CURRENT_BINARY_DIR}/rct-encoder-spark.cpp" COPYONLY)
  set(encoder_text "${rct_general_text}")
  # One source tile read/dequantizes on an independent CPU worker while
  # the current tile encodes and verifies. Only this worker touches the
  # stream; the future joins before the source file is destroyed.
  set(old [=[    // Canonical row-major tile order. Keep only one source tile in memory.]=])
  set(new [=[    const bool prefetch=rct_cuda_encoder_enabled();
    std::future<std::vector<float>> next_tile;
    auto read_next=[&](unsigned r,unsigned c){
        return std::async(std::launch::async,[&,r,c]{
            return read_tile(f,s,r,c,std::min(2048u,s.rows-r),std::min(4096u,s.cols-c));
        });
    };
    if(prefetch)next_tile=read_next(0,0);
    // Bounded read-ahead: at most one current and one next source tile.]=])
  string(FIND "${encoder_text}" "${old}" pos)
  if(pos EQUAL -1)
    message(FATAL_ERROR "RCT encoder prefetch loop anchor changed")
  endif()
  string(REPLACE "${old}" "${new}" encoder_text "${encoder_text}")
  set(old [=[        auto w=read_tile(f,s,r,c,rows,cols);]=])
  set(new [=[        auto w=prefetch?next_tile.get():read_tile(f,s,r,c,rows,cols);
        if(prefetch){
            unsigned nr=r,nc=c+4096;
            if(nc>=s.cols){nc=0;nr+=2048;}
            if(nr<s.rows)next_tile=read_next(nr,nc);
        }]=])
  string(FIND "${encoder_text}" "${old}" pos)
  if(pos EQUAL -1)
    message(FATAL_ERROR "RCT encoder prefetch source anchor changed")
  endif()
  string(REPLACE "${old}" "${new}" encoder_text "${encoder_text}")
  string(PREPEND encoder_text "#include <future>\n")

  string(REPLACE [=[#include "spark-probe.cpp"]=] [=[#include "rct-encoder-spark.cpp"]=] encoder_text "${encoder_text}")
  string(REPLACE [=[static void encode(const char* model,]=] [=[#include "encoder-verify.h"
static void encode(const char* model,]=] encoder_text "${encoder_text}")
  string(REPLACE [=[calibrated_error(q,w,val)]=] [=[rct_encode_verify::score(q,w,val)]=] encoder_text "${encoder_text}")
  string(REPLACE [=[calibrated_error(trial.p,w,val)]=] [=[rct_encode_verify::score(trial.p,w,val)]=] encoder_text "${encoder_text}")
  set(old [=[        auto y=execute_float(q,x.data());std::vector<double> xd(x.begin(),x.end());]=])
  set(new [=[        if(rct_encode_verify::enabled())rct_encode_verify::verify(q,x);
        else {
        auto y=execute_float(q,x.data());std::vector<double> xd(x.begin(),x.end());]=])
  string(FIND "${encoder_text}" "${old}" pos)
  if(pos EQUAL -1)
    message(FATAL_ERROR "RCT GPU parity anchor changed")
  endif()
  string(REPLACE "${old}" "${new}" encoder_text "${encoder_text}")
  string(REPLACE [=[        require(std::sqrt(err/std::max(norm,1e-30))<1e-10,"whole packed parity");]=]
    [=[        require(std::sqrt(err/std::max(norm,1e-30))<1e-10,"whole packed parity");
        }]=] encoder_text "${encoder_text}")
  string(REPLACE [=[    std::string mode=argv[1];
    if(mode=="encode"){]=] [=[    std::string mode=argv[1];
    if(mode=="encoder-check"){
        require(argc==2,"encoder-check args");
        require(rct_cuda_encoder_enabled(),"set ROOTS_RCT_ENCODER=cuda for GPU qualification");
        return rct_encoder_check();
    }
    if(mode=="encode"){]=] encoder_text "${encoder_text}")
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/rct-gpu-encoder.cpp.tmp" "${encoder_text}")
  configure_file("${CMAKE_CURRENT_BINARY_DIR}/rct-gpu-encoder.cpp.tmp" "${CMAKE_CURRENT_BINARY_DIR}/rct-gpu-encoder.cpp" COPYONLY)
  add_executable(rct-whole-probe "${CMAKE_CURRENT_BINARY_DIR}/rct-gpu-encoder.cpp" ../computational-tensor/bridge-gpu.cu ../computational-tensor/encoder-cuda.cu)
  set_source_files_properties(../computational-tensor/encoder-cuda.cu PROPERTIES COMPILE_OPTIONS "--fmad=false")
  target_include_directories(rct-whole-probe PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../computational-tensor")
  target_compile_features(rct-whole-probe PRIVATE cxx_std_17)
  set_target_properties(rct-whole-probe PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
  target_compile_definitions(rct-whole-probe PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
  target_link_libraries(rct-whole-probe PRIVATE llama ggml CUDA::cuda_driver CUDA::cudart Threads::Threads)
endif()

if(ROOTS_LLAMA_RCT_PROBE AND ROOTS_LLAMA_LIVE_GRAPH AND ROOTS_LLAMA_CUDA)
  # Reuse the exact prior probe implementation without modifying its
  # hash-bound encoding source or nesting its main-renaming macro.
  set(rct_whole_source "${CMAKE_CURRENT_SOURCE_DIR}/../computational-tensor/whole-model-probe.cpp")
  set(rct_whole_text "${rct_general_text}")
  set(rct_main_anchor "int main(int argc,char** argv)try{")
  string(FIND "${rct_whole_text}" "${rct_main_anchor}" rct_main_pos)
  if(rct_main_pos EQUAL -1)
    message(FATAL_ERROR "RCT whole probe entry point changed")
  endif()
  string(REPLACE "${rct_main_anchor}" "static int rct_whole_original_main(int argc,char** argv)try{" rct_whole_text "${rct_whole_text}")
  # Runtime-only constructor injection. Preserve the hash-bound encoder
  # source and accept canonical programs prepared by the startup worker.
  set(rct_whole_ctor [=[explicit Whole(const std::vector<Spec>& list,const fs::path& dir):hook{this,check,window,prepare,dispatch,true}{]=])
  set(rct_whole_ctor_new [=[explicit Whole(const std::vector<Spec>& list,const fs::path& dir,std::vector<ra::MatrixProgram>* prepared=nullptr):hook{this,check,window,prepare,dispatch,true}{
        require(!prepared||prepared->size()==list.size(),"prepared native program count");
        ra::BatchBuildScope batch_scope(shared_batch_workspace);]=])
  string(FIND "${rct_whole_text}" "${rct_whole_ctor}" rct_ctor_pos)
  if(rct_ctor_pos EQUAL -1)
    message(FATAL_ERROR "RCT prepared constructor anchor changed")
  endif()
  string(REPLACE "${rct_whole_ctor}" "${rct_whole_ctor_new}" rct_whole_text "${rct_whole_text}")
  set(rct_whole_read [=[auto p=ra::load_matrix(image_path(dir,s.id));]=])
  set(rct_whole_read_new [=[auto p=prepared?std::move(prepared->at(entries.size())):ra::load_matrix(image_path(dir,s.id));]=])
  string(FIND "${rct_whole_text}" "${rct_whole_read}" rct_read_pos)
  if(rct_read_pos EQUAL -1)
    message(FATAL_ERROR "RCT prepared program load anchor changed")
  endif()
  string(REPLACE "${rct_whole_read}" "${rct_whole_read_new}" rct_whole_text "${rct_whole_text}")

  # Optional runtime-only audit adapter. Other probe and encoder paths
  # retain the exact existing serial reference behavior by default.
  set(rct_audit_header [=[#include "runtime-audit.h"
#include "runtime-batch-workspace.h"
struct Whole{]=])
  string(REPLACE "struct Whole{" "${rct_audit_header}" rct_whole_text "${rct_whole_text}")
  set(old [=[    roots_live_graph_hook hook;
    explicit Whole(]=])
  set(new [=[    roots_live_graph_hook hook;
    std::unique_ptr<roots::rct::runtime_audit::Batch> parallel_audit;
    std::shared_ptr<ra::BatchWorkspace> shared_batch_workspace;
    void configure_audit(unsigned workers,bool split=false){
        if(!workers)return;
        require(!parallel_audit&&requests==0,"audit already configured");
        std::vector<const ra::MatrixProgram*> programs;
        for(auto& e:entries)programs.push_back(&e.program);
        parallel_audit=std::make_unique<roots::rct::runtime_audit::Batch>(programs,workers,split);
    }
    explicit Whole(]=])
  string(FIND "${rct_whole_text}" "${old}" pos)
  if(pos EQUAL -1)
    message(FATAL_ERROR "RCT async audit member anchor changed")
  endif()
  string(REPLACE "${old}" "${new}" rct_whole_text "${rct_whole_text}")
  set(old [=[                require(g.audit,"whole new operation after audit");
                ggml_backend_synchronize(b);]=])
  set(new [=[                require(g.audit,"whole new operation after audit");
                if(g.parallel_audit){
                    g.parallel_audit->capture(e.program,op,x->data,t->data,reinterpret_cast<cudaStream_t>(stream));
                    e.seen|=op; ++g.requests; return 1;
                }
                ggml_backend_synchronize(b);]=])
  string(FIND "${rct_whole_text}" "${old}" pos)
  if(pos EQUAL -1)
    message(FATAL_ERROR "RCT async audit dispatch anchor changed")
  endif()
  string(REPLACE "${old}" "${new}" rct_whole_text "${rct_whole_text}")
  set(old [=[        llama_synchronize(ctx);if(failure)std::rethrow_exception(failure);
        require(st==0&&requests>before,"whole native decode");]=])
  set(new [=[        llama_synchronize(ctx);if(failure)std::rethrow_exception(failure);
        require(st==0&&requests>before,"whole native decode");
        if(audit&&parallel_audit){
            parallel_audit->finish();
            audit_bytes=parallel_audit->bytes();max_rel=parallel_audit->max_rel();
            require(parallel_audit->captured()==parallel_audit->retired(),"whole async audit coverage");
        }]=])
  string(FIND "${rct_whole_text}" "${old}" pos)
  if(pos EQUAL -1)
    message(FATAL_ERROR "RCT async audit decode anchor changed")
  endif()
  string(REPLACE "${old}" "${new}" rct_whole_text "${rct_whole_text}")
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/rct-whole-shared.h.tmp" "${rct_whole_text}")
  configure_file("${CMAKE_CURRENT_BINARY_DIR}/rct-whole-shared.h.tmp" "${CMAKE_CURRENT_BINARY_DIR}/rct-whole-shared.h" COPYONLY)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${rct_whole_source}")
  add_executable(rct-quality-probe ../computational-tensor/quality-probe.cpp ../computational-tensor/bridge-gpu.cu)
  target_include_directories(rct-quality-probe PRIVATE "${CMAKE_CURRENT_BINARY_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/../computational-tensor")
  target_compile_features(rct-quality-probe PRIVATE cxx_std_17)
  set_target_properties(rct-quality-probe PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
  target_compile_definitions(rct-quality-probe PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
  target_link_libraries(rct-quality-probe PRIVATE llama ggml CUDA::cuda_driver CUDA::cudart Threads::Threads)
endif()


option(ROOTS_LLAMA_RAX_PROBE "Build experimental RAX packed matvec decoder probe" OFF)
# Shared CPU-side template renderer for RCT and RAX. The pinned
# Jinja sources do not require the upstream tools/server targets.
if(((WIN32 AND ROOTS_LLAMA_RCT_PROBE) OR ROOTS_LLAMA_RAX_PROBE) AND ROOTS_LLAMA_LIVE_GRAPH AND ROOTS_LLAMA_CUDA)
  set(RCT_JINJA_COMMON "${ROOTS_LLAMA_SOURCE}/common")
  add_library(roots-rct-jinja STATIC
    "${RCT_JINJA_COMMON}/jinja/lexer.cpp"
    "${RCT_JINJA_COMMON}/jinja/parser.cpp"
    "${RCT_JINJA_COMMON}/jinja/runtime.cpp"
    "${RCT_JINJA_COMMON}/jinja/value.cpp"
    "${RCT_JINJA_COMMON}/jinja/string.cpp"
    "${RCT_JINJA_COMMON}/unicode.cpp"
    "${RCT_JINJA_COMMON}/json.cpp")
  target_include_directories(roots-rct-jinja PUBLIC "${RCT_JINJA_COMMON}")
  target_compile_features(roots-rct-jinja PUBLIC cxx_std_17)
  set_target_properties(roots-rct-jinja PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
  target_compile_definitions(roots-rct-jinja PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
  target_link_libraries(roots-rct-jinja PUBLIC ggml vendor::nlohmann)
endif()

# User-facing native generator; reuse the proven scheduler/omission binding.
if(WIN32 AND ROOTS_LLAMA_RCT_PROBE AND ROOTS_LLAMA_LIVE_GRAPH AND ROOTS_LLAMA_CUDA)
  add_library(roots-rax-live-runtime STATIC ../rax-reference/rax-runtime.cu)
  set_target_properties(roots-rax-live-runtime PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
  target_link_libraries(roots-rax-live-runtime PUBLIC CUDA::cudart)
  include("${CMAKE_CURRENT_SOURCE_DIR}/../rax-reference/native-executable-cache.cmake")
  roots_rax_native_cache(roots-rax-live-runtime)
  add_executable(roots-rct ../computational-tensor/rct-executable.cpp ../computational-tensor/bridge-gpu.cu)
  target_include_directories(roots-rct PRIVATE "${CMAKE_CURRENT_BINARY_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/../computational-tensor")
  target_include_directories(roots-rct PRIVATE "${ROOTS_LLAMA_SOURCE}/src")
  target_compile_definitions(roots-rct PRIVATE ROOTS_LLAMA_LIVE_GRAPH ROOTS_LLAMA_WEIGHT_VMM)
  target_compile_features(roots-rct PRIVATE cxx_std_17)
  set_target_properties(roots-rct PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
  target_compile_definitions(roots-rct PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
  target_link_libraries(roots-rct PRIVATE llama ggml roots-rct-jinja roots-rax-live-runtime CUDA::cuda_driver CUDA::cudart Threads::Threads bcrypt)
  install(TARGETS roots-rct RUNTIME DESTINATION bin)
endif()

if(WIN32 AND ROOTS_LLAMA_RCT_PROBE AND ROOTS_LLAMA_LIVE_GRAPH AND ROOTS_LLAMA_CUDA)
  set(rct_exec_source "${CMAKE_CURRENT_SOURCE_DIR}/../computational-tensor/rct-executable.cpp")
  file(READ "${rct_exec_source}" rct_exec_text)
  set(rct_exec_anchor "int main(int argc,char** argv)try{")
  string(FIND "${rct_exec_text}" "${rct_exec_anchor}" rct_exec_pos)
  if(rct_exec_pos EQUAL -1)
    message(FATAL_ERROR "RCT executable entry point changed")
  endif()
  string(REPLACE "${rct_exec_anchor}" "static int rct_executable_original_main(int argc,char** argv)try{" rct_exec_text "${rct_exec_text}")
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/rct-executable-shared.h.tmp" "${rct_exec_text}")
  configure_file("${CMAKE_CURRENT_BINARY_DIR}/rct-executable-shared.h.tmp" "${CMAKE_CURRENT_BINARY_DIR}/rct-executable-shared.h" COPYONLY)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${rct_exec_source}")
  add_executable(rct-generation-check ../computational-tensor/generation-check.cpp ../computational-tensor/bridge-gpu.cu)
  target_include_directories(rct-generation-check PRIVATE "${CMAKE_CURRENT_BINARY_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/../computational-tensor")
  target_include_directories(rct-generation-check PRIVATE "${ROOTS_LLAMA_SOURCE}/src")
  target_compile_definitions(rct-generation-check PRIVATE ROOTS_LLAMA_LIVE_GRAPH ROOTS_LLAMA_WEIGHT_VMM)
  target_compile_features(rct-generation-check PRIVATE cxx_std_17)
  set_target_properties(rct-generation-check PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
  target_compile_definitions(rct-generation-check PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
  target_link_libraries(rct-generation-check PRIVATE llama ggml roots-rct-jinja roots-rax-live-runtime CUDA::cuda_driver CUDA::cudart Threads::Threads bcrypt)
endif()

# Separate qualification binary: packed storage + RCP1 transfer + RAX.
# No changes to qualified live decoder dispatch or existing roots-rct target.
if(WIN32 AND ROOTS_LLAMA_RCT_PROBE AND ROOTS_LLAMA_LIVE_GRAPH AND ROOTS_LLAMA_CUDA)
  add_executable(rax-ingress-check
    ../rax-reference/rax-ingress-check.cpp
    ../rax-reference/rax-runtime.cu
    ../rax-reference/rcp1-ingress.cu
    ../rax-reference/qk-ingress.cu)
  target_compile_features(rax-ingress-check PRIVATE cxx_std_20)
  set_target_properties(rax-ingress-check PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
  target_compile_definitions(rax-ingress-check PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
  target_link_libraries(rax-ingress-check PRIVATE ggml CUDA::cuda_driver CUDA::cudart Threads::Threads)
endif()

# Native CUDA consumer contract using the same pinned backend as RCT.
if(WIN32 AND ROOTS_LLAMA_VMM AND ROOTS_LLAMA_CUDA)
  add_executable(roots-array-graph-check array-graph-check.cpp)
  target_compile_features(roots-array-graph-check PRIVATE cxx_std_17)
  target_compile_definitions(roots-array-graph-check PRIVATE NOMINMAX _WIN32_WINNT=0x0A00)
  target_link_libraries(roots-array-graph-check PRIVATE llama ggml CUDA::cuda_driver CUDA::cudart Threads::Threads)
endif()

if(WIN32)
  find_package(Threads REQUIRED)
  add_executable(roots-progress roots-progress.cpp)
  target_compile_features(roots-progress PRIVATE cxx_std_17)
  target_compile_definitions(roots-progress PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN UNICODE _UNICODE _WIN32_WINNT=0x0A00)
  target_link_libraries(roots-progress PRIVATE Threads::Threads)
  add_executable(roots-cli roots-progress.cpp)
  set_target_properties(roots-cli PROPERTIES OUTPUT_NAME roots)
  target_compile_features(roots-cli PRIVATE cxx_std_17)
  target_compile_definitions(roots-cli PRIVATE ROOTS_UNIFIED_CLI NOMINMAX WIN32_LEAN_AND_MEAN UNICODE _UNICODE _WIN32_WINNT=0x0A00)
  target_link_libraries(roots-cli PRIVATE Threads::Threads)
  if(TARGET roots-rct)
    add_dependencies(roots-cli roots-rct rct-whole-probe)
  endif()
  install(TARGETS roots-progress roots-cli RUNTIME DESTINATION bin)
endif()

# Opt-in RAX live decoder qualification. No changes to the ordinary host.
if(ROOTS_LLAMA_RAX_PROBE)
  if(NOT ROOTS_LLAMA_CUDA OR NOT ROOTS_LLAMA_LIVE_GRAPH OR NOT ROOTS_LLAMA_VMM)
    message(FATAL_ERROR "RAX probe requires CUDA and the pinned live graph/VMM adapter")
  endif()
  include("${CMAKE_CURRENT_SOURCE_DIR}/../rax-reference/native-executable-cache.cmake")
  set(ROOTS_LLAMA_RAX_RUNTIME_LIB "" CACHE FILEPATH "Existing standalone roots-rax-runtime static library (same compiler, toolkit, architecture and configuration)")
  add_executable(rax-live-probe ../rax-reference/live-probe.cpp)
  add_executable(roots-rax-host ../rax-reference/roots-rax-host.cpp)
  # Keep the existing C++17 template helper isolated from RAX's
  # C++20 runtime (in particular the helper's UTF-8 char literals).
  add_library(roots-rax-chat STATIC ../rax-reference/rax-chat-template.cpp)
  set_target_properties(roots-rax-chat PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
  target_compile_definitions(roots-rax-chat PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
  target_link_libraries(roots-rax-chat PRIVATE llama roots-rct-jinja)
  target_link_libraries(roots-rax-host PRIVATE roots-rax-chat)
  if(ROOTS_LLAMA_RAX_RUNTIME_LIB)
    if(NOT IS_ABSOLUTE "${ROOTS_LLAMA_RAX_RUNTIME_LIB}" OR NOT EXISTS "${ROOTS_LLAMA_RAX_RUNTIME_LIB}" OR IS_DIRECTORY "${ROOTS_LLAMA_RAX_RUNTIME_LIB}")
      message(FATAL_ERROR "ROOTS_LLAMA_RAX_RUNTIME_LIB must identify an existing absolute static-library file; build roots-rax-runtime in the standalone tree first")
    endif()
    # A full-path library dependency makes the probe relink when the
    # standalone build updates the archive. Never compile its .cu again.
    target_link_libraries(rax-live-probe PRIVATE "${ROOTS_LLAMA_RAX_RUNTIME_LIB}")
    target_link_libraries(roots-rax-host PRIVATE "${ROOTS_LLAMA_RAX_RUNTIME_LIB}")
    message(STATUS "RAX probe: reusing prebuilt runtime: ${ROOTS_LLAMA_RAX_RUNTIME_LIB}")
  else()
    enable_language(CUDA)
    if(TARGET roots-rax-live-runtime)
      target_link_libraries(rax-live-probe PRIVATE roots-rax-live-runtime)
      target_link_libraries(roots-rax-host PRIVATE roots-rax-live-runtime)
    else()
      add_library(roots-rax-standalone-runtime STATIC ../rax-reference/rax-runtime.cu)
      set_target_properties(roots-rax-standalone-runtime PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
      target_link_libraries(roots-rax-standalone-runtime PUBLIC CUDA::cudart)
      roots_rax_native_cache(roots-rax-standalone-runtime)
      target_link_libraries(rax-live-probe PRIVATE roots-rax-standalone-runtime)
      target_link_libraries(roots-rax-host PRIVATE roots-rax-standalone-runtime)
    endif()
  endif()
  # A prebuilt static runtime may contain the native cache implementation.
  target_link_libraries(rax-live-probe PRIVATE CUDA::nvrtc)
  target_link_libraries(roots-rax-host PRIVATE CUDA::nvrtc)
  target_compile_features(rax-live-probe PRIVATE cxx_std_20)
  target_compile_definitions(rax-live-probe PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
  target_link_libraries(rax-live-probe PRIVATE llama ggml CUDA::cuda_driver CUDA::cudart Threads::Threads)
  target_compile_features(roots-rax-host PRIVATE cxx_std_20)
  target_compile_definitions(roots-rax-host PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
  target_link_libraries(roots-rax-host PRIVATE llama ggml CUDA::cuda_driver CUDA::cudart Threads::Threads bcrypt)
  if(TARGET roots-cli)
    add_dependencies(roots-cli roots-rax-host)
  endif()
  install(TARGETS roots-rax-host RUNTIME DESTINATION bin)
endif()
