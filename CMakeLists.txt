cmake_minimum_required(VERSION 3.24)
project(depthify LANGUAGES CXX CUDA)

set(TD_SDK_DIR "C:/Program Files/Derivative/TouchDesigner/Samples/CPlusPlus/CudaTOP"
    CACHE PATH "Directory containing TOP_CPlusPlusBase.h and CPlusPlus_Common.h")

if(NOT EXISTS "${TD_SDK_DIR}/TOP_CPlusPlusBase.h")
    message(FATAL_ERROR "TOP_CPlusPlusBase.h not found in TD_SDK_DIR=${TD_SDK_DIR}")
endif()

option(DEPTHIFY_ALLOW_UNSUPPORTED_COMPILER "Pass -allow-unsupported-compiler to nvcc" OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)

set(DEPTHIFY_ARCHS "75-real;80-real;86-real;89-real;90-real;120-real;120-virtual")

add_library(depthify_core STATIC
    src/passthrough.cu
)
target_include_directories(depthify_core PUBLIC src)
target_link_libraries(depthify_core PUBLIC CUDA::cudart_static)

add_library(depthify MODULE
    src/depthify.cpp
    src/top.cpp
)
target_include_directories(depthify PRIVATE "${TD_SDK_DIR}")
target_link_libraries(depthify PRIVATE depthify_core)

add_executable(bench bench/main.cpp)
target_link_libraries(bench PRIVATE depthify_core)

foreach(t depthify_core depthify bench)
    set_target_properties(${t} PROPERTIES
        CUDA_ARCHITECTURES "${DEPTHIFY_ARCHS}"
        CUDA_RUNTIME_LIBRARY Static
        MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL"
        POSITION_INDEPENDENT_CODE ON)
endforeach()

if(DEPTHIFY_ALLOW_UNSUPPORTED_COMPILER)
    target_compile_options(depthify_core PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-allow-unsupported-compiler>)
endif()

set(TD_PLUGIN_DIR "$ENV{USERPROFILE}/Documents/Derivative/Plugins")
add_custom_target(install_to_td
    COMMAND ${CMAKE_COMMAND} -E make_directory "${TD_PLUGIN_DIR}"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different $<TARGET_FILE:depthify> "${TD_PLUGIN_DIR}/depthify.dll"
    DEPENDS depthify
    VERBATIM)
