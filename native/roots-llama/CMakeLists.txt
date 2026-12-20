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
# The pinned upstream has src/llama.cpp and src/models/llama.cpp.
# Give the latter an explicit unique object path in Visual Studio.
if(CMAKE_GENERATOR MATCHES "Visual Studio" AND CMAKE_VERSION VERSION_GREATER_EQUAL "3.22")
  set_property(SOURCE "${ROOTS_LLAMA_SOURCE}/src/models/llama.cpp" TARGET_DIRECTORY llama
    APPEND PROPERTY VS_SETTINGS "ObjectFileName=$(IntDir)roots_model_llama.obj")
endif()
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
  include("${CMAKE_CURRENT_SOURCE_DIR}/kv-vmm.cmake")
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
  set(old [=[        auto variants=compress(w,{rows,cols,5,0},target>0&&samples.size()>=16&&energy>0?-2:2);]=])
  set(new [=[        tile_progress("compress");
        auto variants=compress(w,{rows,cols,5,0},target>0&&samples.size()>=16&&energy>0?-2:2);]=])
  string(REPLACE "${old}" "${new}" rct_general_text "${rct_general_text}")
  set(old [=[                auto trial=feedback::refine(q,w,train,2.0,2);]=])
  set(new [=[                tile_progress("refine");
                auto trial=feedback::refine(q,w,train,2.0,2);]=])
  string(REPLACE "${old}" "${new}" rct_general_text "${rct_general_text}")
  set(old [=[        p.tiles.push_back({r,c,std::move(o)});weights+=w.size();]=])
  set(new [=[        p.tiles.push_back({r,c,std::move(o)});weights+=w.size();
        tile_progress("verified");]=])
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
  # Parallel residual search and packing: each block owns disjoint bytes.
  set(old [=[    struct Candidate {unsigned pos,id;float gain;};
    for(std::size_t b=0;b<blocks;++b){]=])
  set(new [=[    struct Candidate {unsigned pos,id;float gain;};
    rct_parallel_blocks(blocks,[&](std::size_t b){]=])
  string(FIND "${encoder_refine}" "${old}" pos)
  if(pos EQUAL -1)
    message(FATAL_ERROR "RCT parallel residual anchor changed")
  endif()
  string(REPLACE "${old}" "${new}" encoder_refine "${encoder_refine}")
  set(old [=[            p.scales[b]=fit_scale(x,dict,residual,ix,rid.data(),scales[b],b);
        }
    }
    return variants;]=])
  set(new [=[            p.scales[b]=fit_scale(x,dict,residual,ix,rid.data(),scales[b],b);
        }
    });
    return variants;]=])
  string(FIND "${encoder_refine}" "${old}" pos)
  if(pos EQUAL -1)
    message(FATAL_ERROR "RCT parallel residual end anchor changed")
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
  string(REPLACE [=[calibrated_error(candidate,w,validation)]=] [=[rct_encode_verify::score(candidate,w,validation)]=] encoder_text "${encoder_text}")
  string(REPLACE [=[calibrated_error(q,w,val)]=] [=[rct_encode_verify::score(q,w,val)]=] encoder_text "${encoder_text}")
  string(REPLACE [=[calibrated_error(trial.p,w,val)]=] [=[rct_encode_verify::score(trial.p,w,val)]=] encoder_text "${encoder_text}")
  # Widen only tiles that miss the held-out error target. The serialized
  # RWM tile carries its own dictionary width, so mixed widths share a model.
  set(old [=[        auto q=std::move(variants[chosen]);]=])
  set(new [=[        auto q=std::move(variants[chosen]);
        if(const auto* width=std::getenv("ROOTS_RCT_DICTIONARY_BITS")){
            const std::string_view policy(width);
            require(policy=="5"||policy=="6"||policy=="8","RCT dictionary width");
            const unsigned limit=unsigned(width[0]-'0');
            if(limit>5&&target>0&&samples.size()>=16&&energy>0){
                std::vector<std::vector<float>> held(samples.begin()+samples.size()*3/4,samples.end());
                double error=rct_encode_verify::score(q,w,held);
                for(unsigned bits:{6u,8u}){
                    if(bits>limit||error<=target)break;
                    auto wider=compress(w,{rows,cols,bits,0},-2);
                    for(auto& candidate:wider){
                        const auto score=rct_encode_verify::score(candidate,w,held);
                        if(score<error){
                            q=std::move(candidate);error=score;
                            if(error<=target)break;
                        }
                    }
                }
                std::cout<<"rct_dictionary_precision=yes bits="<<q.s.bits<<" heldout_relative_l2="<<error<<" target="<<target<<std::endl;
            }
        }]=])
  string(FIND "${encoder_text}" "${old}" pos)
  if(pos EQUAL -1)
    message(FATAL_ERROR "RCT adaptive dictionary anchor changed")
  endif()
  string(REPLACE "${old}" "${new}" encoder_text "${encoder_text}")
  # Enforce the encoder calibration budget per tile. A failed approximation
  # remains an ordinary original-weight projection, not a lossy archive.
  string(REPLACE [=[unsigned feedback_tiles=0;double proxy=0;std::uint64_t weights=0;]=]
    [=[unsigned feedback_tiles=0,measured_tiles=0;double proxy=0,max_proxy=0;std::uint64_t weights=0;]=] encoder_text "${encoder_text}")
  string(REPLACE [=[                proxy+=before*double(w.size());]=]
    [=[                require(std::isfinite(before)&&before>=0,"RCT calibration error");
                proxy+=before*double(w.size());max_proxy=std::max(max_proxy,before);++measured_tiles;]=] encoder_text "${encoder_text}")
  string(REPLACE [=[<<" calibration_proxy="<<proxy/weights<<" ops="<<s.ops]=]
    [=[<<" calibration_proxy="<<proxy/weights<<" calibration_max="<<max_proxy
        <<" measured_tiles="<<measured_tiles<<" calibration_target_met="<<(target<=0||(measured_tiles==p.tiles.size()&&max_proxy<=target)?"yes":"no")<<" ops="<<s.ops]=] encoder_text "${encoder_text}")
  # The fast compiler skips optional row feedback, never the decoder quality gate.
  # Still record the calibration proxy for risk-based subset qualification.
  set(old [=[                tile_progress("refine");
                auto trial=feedback::refine(q,w,train,2.0,2);
                double after=rct_encode_verify::score(trial.p,w,val);
                if(after<before){q=std::move(trial.p);++feedback_tiles;before=after;}]=])
  set(new [=[                if(const auto passes=rct_encoder_refine_passes()){
                    tile_progress("refine");
                    auto trial=feedback::refine(q,w,train,2.0,passes);
                    double after=rct_encode_verify::score(trial.p,w,val);
                    if(after<before){q=std::move(trial.p);++feedback_tiles;before=after;}
                }]=])
  string(FIND "${encoder_text}" "${old}" pos)
  if(pos EQUAL -1)
    message(FATAL_ERROR "RCT fast feedback anchor changed")
  endif()
  string(REPLACE "${old}" "${new}" encoder_text "${encoder_text}")
  set(old [=[        auto y=execute_float(q,x.data());std::vector<double> xd(x.begin(),x.end());]=])
  set(new [=[        if(rct_encode_verify::enabled())rct_encode_verify::verify(q,x);
        else if(!rct_encode_verify::disabled()) {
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
    if(mode=="encoder-capabilities"){
        require(argc==2,"encoder-capabilities args");
        std::cout<<"rct_encoder_capabilities=yes tile_verify=none,full,gpu refine_passes=0,1,2 encode_threads=1 calibration_guard=1 dictionary_bits=5,6,8\n";
        return 0;
    }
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
  add_library(roots-rct-http STATIC "${ROOTS_LLAMA_SOURCE}/vendor/cpp-httplib/httplib.cpp")
  target_include_directories(roots-rct-http PUBLIC "${ROOTS_LLAMA_SOURCE}/vendor/cpp-httplib")
  target_compile_features(roots-rct-http PRIVATE cxx_std_17)
  target_compile_definitions(roots-rct-http PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN _WIN32_WINNT=0x0A00)
  target_link_libraries(roots-rct-http PUBLIC ws2_32 Threads::Threads)
  add_executable(roots-rct ../computational-tensor/rct-executable.cpp ../computational-tensor/bridge-gpu.cu)
  target_include_directories(roots-rct PRIVATE "${CMAKE_CURRENT_BINARY_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/../computational-tensor")
  target_include_directories(roots-rct PRIVATE "${ROOTS_LLAMA_SOURCE}/src")
  target_compile_definitions(roots-rct PRIVATE ROOTS_LLAMA_LIVE_GRAPH ROOTS_LLAMA_WEIGHT_VMM)
  target_compile_features(roots-rct PRIVATE cxx_std_17)
  set_target_properties(roots-rct PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
  target_compile_definitions(roots-rct PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
  target_link_libraries(roots-rct PRIVATE llama ggml roots-rct-jinja roots-rax-live-runtime roots-rct-http CUDA::cuda_driver CUDA::cudart Threads::Threads bcrypt)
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
  target_link_libraries(rct-generation-check PRIVATE llama ggml roots-rct-jinja roots-rax-live-runtime roots-rct-http CUDA::cuda_driver CUDA::cudart Threads::Threads bcrypt)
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
  include("${CMAKE_CURRENT_SOURCE_DIR}/../rax-reference/native-executable-cache.cmake")
  roots_rax_native_cache(rax-ingress-check)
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
  install(TARGETS roots-progress RUNTIME DESTINATION bin)
  add_executable(roots roots-progress.cpp)
  target_compile_features(roots PRIVATE cxx_std_17)
  target_compile_definitions(roots PRIVATE ROOTS_UNIFIED_CLI=1 NOMINMAX WIN32_LEAN_AND_MEAN UNICODE _UNICODE _WIN32_WINNT=0x0A00)
  if(BUILD_TESTING)
    add_test(NAME roots-native-run-cli COMMAND roots --self-test-native-run)
  endif()
  target_link_libraries(roots PRIVATE Threads::Threads)
  install(TARGETS roots RUNTIME DESTINATION bin)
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
  if(TARGET roots)
    # Building the engine also keeps the repository's native shortcut current.
    add_dependencies(roots-rax-host roots)
  endif()
  # Keep the existing C++17 template helper isolated from RAX's
  # C++20 runtime (in particular the helper's UTF-8 char literals).
  add_library(roots-rax-chat STATIC ../rax-reference/rax-chat-template.cpp)
  set_target_properties(roots-rax-chat PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
  target_compile_definitions(roots-rax-chat PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
  target_link_libraries(roots-rax-chat PRIVATE llama roots-rct-jinja)
  target_link_libraries(roots-rax-host PRIVATE roots-rax-chat)
  set(rax_in_tree_runtime OFF)
  if(ROOTS_LLAMA_RAX_RUNTIME_LIB)
    if(NOT IS_ABSOLUTE "${ROOTS_LLAMA_RAX_RUNTIME_LIB}" OR NOT EXISTS "${ROOTS_LLAMA_RAX_RUNTIME_LIB}" OR IS_DIRECTORY "${ROOTS_LLAMA_RAX_RUNTIME_LIB}")
      message(FATAL_ERROR "ROOTS_LLAMA_RAX_RUNTIME_LIB must identify an existing absolute static-library file; build roots-rax-runtime in the standalone tree first")
    endif()
    # A full-path library dependency makes the probe relink when the
    # standalone build updates the archive. Never compile its .cu again.
    target_link_libraries(rax-live-probe PRIVATE "${ROOTS_LLAMA_RAX_RUNTIME_LIB}")
    target_link_libraries(roots-rax-host PRIVATE "${ROOTS_LLAMA_RAX_RUNTIME_LIB}")
    set(rax_numerical_runtime "${ROOTS_LLAMA_RAX_RUNTIME_LIB}")
    message(STATUS "RAX probe: reusing prebuilt runtime: ${ROOTS_LLAMA_RAX_RUNTIME_LIB}")
  else()
    enable_language(CUDA)
    # Compile numerical CUDA code once, independently from the host's
    # persistence/console/worker logic. Hash the actual linked library
    # for cache compatibility, including this normal in-tree build.
    add_library(roots-rax-live-numerics STATIC ../rax-reference/rax-runtime.cu)
    set_target_properties(roots-rax-live-numerics PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
    target_compile_definitions(roots-rax-live-numerics PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ROOTS_LLAMA_LIVE_GRAPH ROOTS_LLAMA_WEIGHT_VMM)
    target_link_libraries(roots-rax-live-numerics PRIVATE CUDA::cuda_driver CUDA::cudart CUDA::nvrtc Threads::Threads)
    roots_rax_native_cache(roots-rax-live-numerics)
    target_link_libraries(rax-live-probe PRIVATE roots-rax-live-numerics)
    target_link_libraries(roots-rax-host PRIVATE roots-rax-live-numerics)
    set(rax_numerical_runtime "$<TARGET_FILE:roots-rax-live-numerics>")
    set(rax_in_tree_runtime ON)
  endif()
  # A prebuilt static runtime may contain the native cache implementation.
  target_link_libraries(rax-live-probe PRIVATE CUDA::nvrtc)
  target_link_libraries(roots-rax-host PRIVATE CUDA::nvrtc)
  target_compile_features(rax-live-probe PRIVATE cxx_std_20)
  target_compile_definitions(rax-live-probe PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
  target_link_libraries(rax-live-probe PRIVATE llama ggml CUDA::cuda_driver CUDA::cudart Threads::Threads)
  target_compile_features(roots-rax-host PRIVATE cxx_std_20)
  target_compile_definitions(roots-rax-host PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ROOTS_LLAMA_LIVE_GRAPH ROOTS_LLAMA_WEIGHT_VMM)
  target_include_directories(roots-rax-host PRIVATE "${ROOTS_LLAMA_SOURCE}/src")
  target_link_libraries(roots-rax-host PRIVATE llama ggml CUDA::cuda_driver CUDA::cudart Threads::Threads bcrypt)
  if(WIN32)
    target_link_libraries(roots-rax-host PRIVATE dxgi)
  endif()
  # Hash actual linked numerical archives in both local and prebuilt
  # routes. Host executable timestamps and storage edits are not an
  # arithmetic change and must not orphan previously stored operations.
  if(WIN32 AND TARGET ggml-base AND TARGET ggml-cpu AND TARGET ggml-cuda)
    set(rax_identity_dir "${CMAKE_CURRENT_BINARY_DIR}/rax-identity/$<CONFIG>")
    add_custom_target(rax-persistent-build-identity
      COMMAND "${CMAKE_COMMAND}"
        "-DOUTPUT=${rax_identity_dir}/rax-persistent-build-id.h"
        "-DCORE=${CMAKE_CURRENT_SOURCE_DIR}/../rax-reference"
        "-DLIBRARIES=$<TARGET_FILE:llama>|$<TARGET_FILE:ggml>|$<TARGET_FILE:ggml-base>|$<TARGET_FILE:ggml-cpu>|$<TARGET_FILE:ggml-cuda>|${rax_numerical_runtime}"
        "-DBUILD_SETTINGS=${CMAKE_CXX_COMPILER_ID}|${CMAKE_CXX_COMPILER_VERSION}|${CMAKE_CXX_FLAGS}|${CMAKE_CXX_FLAGS_RELEASE}|$<CONFIG>|${CMAKE_CUDA_ARCHITECTURES}|${CUDAToolkit_VERSION}"
        "-DIN_TREE_RUNTIME=${rax_in_tree_runtime}"
        "-DRUNTIME_LIBRARY=${rax_numerical_runtime}"
        "-DRUNTIME_SETTINGS=${CMAKE_CUDA_COMPILER_ID}|${CMAKE_CUDA_COMPILER_VERSION}|${CMAKE_CUDA_FLAGS}|${CMAKE_CUDA_FLAGS_DEBUG}|${CMAKE_CUDA_FLAGS_RELEASE}|${CMAKE_CUDA_FLAGS_RELWITHDEBINFO}|${CMAKE_CUDA_FLAGS_MINSIZEREL}|${ROOTS_RAX_NATIVE_EXECUTABLE_CACHE}|NOMINMAX|WIN32_LEAN_AND_MEAN|ROOTS_LLAMA_LIVE_GRAPH|ROOTS_LLAMA_WEIGHT_VMM"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/../rax-reference/persistent-build-id.cmake"
      VERBATIM)
    add_dependencies(rax-persistent-build-identity llama ggml ggml-base ggml-cpu ggml-cuda)
    if(TARGET roots-rax-live-numerics)
      add_dependencies(rax-persistent-build-identity roots-rax-live-numerics)
    endif()
    add_dependencies(roots-rax-host rax-persistent-build-identity)
    target_include_directories(roots-rax-host PRIVATE "${rax_identity_dir}")
    target_compile_definitions(roots-rax-host PRIVATE ROOTS_RAX_STABLE_MEMO_ID=1)
  endif()
  install(TARGETS roots-rax-host RUNTIME DESTINATION bin)
endif()

# Host AOT and model compute compilation are separate from numerical memo.
# IPO is deliberately opt-in and confined to the C++ executable targets.
option(ROOTS_COMPUTE_HOST_IPO "Enable supported Release host link-time optimization" OFF)
if(ROOTS_COMPUTE_HOST_IPO)
  include(CheckIPOSupported)
  check_ipo_supported(RESULT roots_ipo_supported OUTPUT roots_ipo_error LANGUAGES CXX)
  if(roots_ipo_supported)
    foreach(t roots roots-rax-host)
      if(TARGET ${t})
        set_property(TARGET ${t} PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELEASE TRUE)
      endif()
    endforeach()
    message(STATUS "Roots compute: host Release IPO enabled")
  else()
    message(FATAL_ERROR "Roots host IPO requested but unavailable: ${roots_ipo_error}")
  endif()
endif()
set(ROOTS_COMPUTE_MODEL "" CACHE FILEPATH "Optional local GGUF or RootsMap for explicit compute compilation")
set(ROOTS_COMPUTE_DEVICE "0" CACHE STRING "CUDA device ordinal for compute compilation")
if(ROOTS_COMPUTE_MODEL)
  if(NOT TARGET roots-rax-host)
    message(FATAL_ERROR "ROOTS_COMPUTE_MODEL requires ROOTS_LLAMA_RAX_PROBE=ON")
  endif()
  add_custom_target(roots-compile-model
    COMMAND "$<TARGET_FILE:roots-rax-host>" --compile-compute
      --model "${ROOTS_COMPUTE_MODEL}" --device "${ROOTS_COMPUTE_DEVICE}"
    DEPENDS roots-rax-host
    USES_TERMINAL VERBATIM)
endif()
