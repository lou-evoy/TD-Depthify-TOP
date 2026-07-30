#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

namespace depthify {

enum class Precision
{
    FP16,
    FP32,
    INT8,
};

struct EngineKey
{
    const char* modelId;
    int height;
    int width;
    Precision precision;
};

class IDepthBackend
{
public:
    virtual ~IDepthBackend() = default;

    virtual bool load(const uint8_t* onnx, size_t bytes) = 0;
    virtual bool buildOrLoadEngine(const EngineKey& key) = 0;
    virtual bool enqueue(cudaStream_t stream) = 0;

    virtual float* inputBinding() = 0;
    virtual float* outputBinding() = 0;
    virtual float lastInferenceMs() const = 0;

    virtual const char* lastError() const = 0;
};

}
