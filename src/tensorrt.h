#pragma once

#include "backend.h"

#include <memory>
#include <string>
#include <vector>

namespace nvinfer1 {
class ICudaEngine;
class IExecutionContext;
class IRuntime;
}

namespace depthify {

class TrtLogger;

class TensorRTBackend : public IDepthBackend
{
public:
    TensorRTBackend();
    ~TensorRTBackend() override;

    bool load(const uint8_t* onnx, size_t bytes) override;
    bool buildOrLoadEngine(const EngineKey& key) override;
    bool enqueue(cudaStream_t stream) override;

    float* inputBinding() override { return myInput; }
    float* outputBinding() override { return myOutput; }
    float lastInferenceMs() const override { return myInferenceMs; }
    const char* lastError() const override { return myError.c_str(); }

    const std::vector<std::string>& log() const;

private:
    void release();
    bool finishEngine(const EngineKey& key);

    std::unique_ptr<TrtLogger> myLogger;
    const uint8_t* myOnnx = nullptr;
    size_t myOnnxBytes = 0;

    nvinfer1::IRuntime* myRuntime = nullptr;
    nvinfer1::ICudaEngine* myEngine = nullptr;
    nvinfer1::IExecutionContext* myContext = nullptr;

    float* myInput = nullptr;
    float* myOutput = nullptr;
    size_t myInputCount = 0;
    size_t myOutputCount = 0;

    cudaEvent_t myStart = nullptr;
    cudaEvent_t myStop = nullptr;
    bool myRecorded = false;
    float myInferenceMs = 0.0f;

    std::string myError;
};

}
