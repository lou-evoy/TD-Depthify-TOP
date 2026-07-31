#pragma once

#include "backend.h"

#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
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
    void buildOrLoadEngine(const EngineKey& key) override;
    bool publish() override;

    bool building() const override { return myBuilding; }
    bool ready() const override { return myEngine != nullptr; }
    bool failed() const override { return myFailed; }

    bool enqueue(int slot, cudaStream_t stream) override;
    bool complete(int slot) override;

    float* inputBinding(int slot) override { return mySlots[slot].input; }
    float* outputBinding(int slot) override { return mySlots[slot].output; }

    float lastInferenceMs() const override { return myInferenceMs; }
    size_t deviceBytes() const override { return myDeviceBytes; }
    const char* lastError() const override { return myError.c_str(); }

    const std::vector<std::string>& log() const;

private:
    struct Slot
    {
        nvinfer1::IExecutionContext* context = nullptr;
        float* input = nullptr;
        float* output = nullptr;
        cudaEvent_t start = nullptr;
        cudaEvent_t stop = nullptr;
        bool recorded = false;
    };

    void release();
    void join();
    std::vector<uint8_t> buildPlan(const EngineKey& key);

    std::unique_ptr<TrtLogger> myLogger;
    const uint8_t* myOnnx = nullptr;
    size_t myOnnxBytes = 0;

    nvinfer1::IRuntime* myRuntime = nullptr;
    nvinfer1::ICudaEngine* myEngine = nullptr;
    Slot mySlots[kSlots];

    std::thread myWorker;
    std::atomic<bool> myBuilding{false};
    std::atomic<bool> myFailed{false};
    std::mutex myPlanLock;
    std::vector<uint8_t> myPlan;
    EngineKey myPending{};
    std::string myPendingId;

    size_t myDeviceBytes = 0;
    float myInferenceMs = 0.0f;
    std::string myError;
};

}
