cmake_minimum_required(VERSION 3.24)
project(depthify LANGUAGES CXX CUDA)

set(TD_SDK_DIR "C:/Program Files/Derivative/TouchDesigner/Samples/CPlusPlus/CudaTOP"
    CACHE PATH "Directory containing TOP_CPlusPlusBase.h and CPlusPlus_Common.h")

if(NOT EXISTS "${TD_SDK_DIR}/TOP_CPlusPlusBase.h")
    message(FATAL_ERROR "TOP_CPlusPlusBase.h not found in TD_SDK_DIR=${TD_SDK_DIR}")
endif()

set(TD_BIN_DIR "C:/Program Files/Derivative/TouchDesigner/bin"
    CACHE PATH "TouchDesigner bin directory, source of the TensorRT runtime DLLs")

set(DEPTHIFY_TENSORRT_ROOT "C:/SDK/TensorRT-10.9.0.34"
    CACHE PATH "TensorRT 10.9 SDK, headers and import libraries only")

if(NOT EXISTS "${DEPTHIFY_TENSORRT_ROOT}/include/NvInfer.h")
    message(FATAL_ERROR "NvInfer.h not found in DEPTHIFY_TENSORRT_ROOT=${DEPTHIFY_TENSORRT_ROOT}")
endif()

option(DEPTHIFY_ALLOW_UNSUPPORTED_COMPILER "Pass -allow-unsupported-compiler to nvcc" OFF)
option(DEPTHIFY_EMBED_TIER1 "Embed DA3-SMALL" ON)
option(DEPTHIFY_EMBED_TIER2 "Embed DA3-BASE" ON)
option(DEPTHIFY_EMBED_TIER3 "Embed DA3MONO-LARGE, adds 671MB to the plugin" ON)

set(DEPTHIFY_MODEL_DIR "${CMAKE_SOURCE_DIR}/models" CACHE PATH "Exported fp16 onnx")

set(DEPTHIFY_RC_ENTRIES "")
function(depthify_embed option id file)
    if(NOT ${option})
        return()
    endif()
    set(path "${DEPTHIFY_MODEL_DIR}/${file}")
    if(NOT EXISTS "${path}")
        message(FATAL_ERROR "${option}=ON but ${path} is missing. Run tools/export_onnx.py first.")
    endif()
    string(REPLACE "\\" "\\\\" escaped "${path}")
    set(DEPTHIFY_RC_ENTRIES "${DEPTHIFY_RC_ENTRIES}${id} RCDATA \"${escaped}\"\n" PARENT_SCOPE)
endfunction()

set(DEPTHIFY_MODEL_DEFS "")
depthify_embed(DEPTHIFY_EMBED_TIER1 DEPTHIFY_RES_DA3_SMALL_252 da3-small.252.fp16.onnx)
depthify_embed(DEPTHIFY_EMBED_TIER1 DEPTHIFY_RES_DA3_SMALL_504 da3-small.504.fp16.onnx)
depthify_embed(DEPTHIFY_EMBED_TIER2 DEPTHIFY_RES_DA3_BASE_252 da3-base.252.fp16.onnx)
depthify_embed(DEPTHIFY_EMBED_TIER2 DEPTHIFY_RES_DA3_BASE_504 da3-base.504.fp16.onnx)
depthify_embed(DEPTHIFY_EMBED_TIER3 DEPTHIFY_RES_DA3MONO_LARGE_252 da3mono-large.252.fp16.onnx)
depthify_embed(DEPTHIFY_EMBED_TIER3 DEPTHIFY_RES_DA3MONO_LARGE_504 da3mono-large.504.fp16.onnx)

if(DEPTHIFY_EMBED_TIER1)
    list(APPEND DEPTHIFY_MODEL_DEFS DEPTHIFY_HAS_TIER1)
endif()
if(DEPTHIFY_EMBED_TIER2)
    list(APPEND DEPTHIFY_MODEL_DEFS DEPTHIFY_HAS_TIER2)
endif()
if(DEPTHIFY_EMBED_TIER3)
    list(APPEND DEPTHIFY_MODEL_DEFS DEPTHIFY_HAS_TIER3)
endif()

configure_file(src/weights.rc.in "${CMAKE_BINARY_DIR}/weights.rc" @ONLY)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)

set(DEPTHIFY_ARCHS "75-real;80-real;86-real;89-real;90-real;120-real;120-virtual")

add_library(tensorrt INTERFACE)
target_include_directories(tensorrt INTERFACE "${DEPTHIFY_TENSORRT_ROOT}/include")
target_link_libraries(tensorrt INTERFACE
    "${DEPTHIFY_TENSORRT_ROOT}/lib/nvinfer_10.lib"
    "${DEPTHIFY_TENSORRT_ROOT}/lib/nvonnxparser_10.lib"
    delayimp.lib)
target_link_options(tensorrt INTERFACE
    /DELAYLOAD:nvinfer_10.dll
    /DELAYLOAD:nvonnxparser_10.dll)

add_library(depthify_core STATIC
    src/passthrough.cu
    src/kernels.cu
    src/td_runtime.cpp
    src/tensorrt.cpp
)
target_include_directories(depthify_core PUBLIC src)
target_compile_definitions(depthify_core PUBLIC TD_BIN_DIR="${TD_BIN_DIR}")
target_link_libraries(depthify_core PUBLIC CUDA::cudart_static tensorrt)

add_library(depthify MODULE
    src/depthify.cpp
    src/top.cpp
    src/weights.cpp
    src/registry.cpp
    "${CMAKE_BINARY_DIR}/weights.rc"
)
target_include_directories(depthify PRIVATE "${TD_SDK_DIR}" src)
target_compile_definitions(depthify PRIVATE ${DEPTHIFY_MODEL_DEFS})
target_link_libraries(depthify PRIVATE depthify_core)

add_executable(bench bench/main.cpp)
target_link_libraries(bench PRIVATE depthify_core)

add_executable(trt_interop tests/trt_interop.cpp)
target_link_libraries(trt_interop PRIVATE depthify_core)

enable_testing()
add_test(NAME trt_interop COMMAND trt_interop)

foreach(t depthify_core depthify bench trt_interop)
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
