cmake_minimum_required(VERSION 3.22.1)
project(roots_android_runtime LANGUAGES C CXX)
option(ROOTS_USE_PREBUILT_BRAIN "Use separately packaged brain" OFF)
option(ROOTS_ENABLE_TREE "Build native Tree" ON)
set(ROOTS_TREE_TESTS OFF CACHE BOOL "" FORCE)
set(ROOTS_EXPRESSION_TESTS OFF CACHE BOOL "" FORCE)
# Keep this wrapper separate from the hashed brain CMake file so adding an
# independent native module does not invalidate an existing brain cache.
if(NOT ROOTS_USE_PREBUILT_BRAIN)
    add_subdirectory("../../android/contextual-overlay/src/main/cpp" brain)
elseif(ROOTS_ENABLE_TREE)
    add_subdirectory("../tree-core" tree)
endif()
add_subdirectory("../expression" expression)
# Independent from the legacy (possibly prebuilt) brain. Local PLaMo
# translations now use the same resident native owner as the model API.
add_subdirectory("../android-model-api/app" rax-translation)
