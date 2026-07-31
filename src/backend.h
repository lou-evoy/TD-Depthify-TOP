#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

namespace depthify {

constexpr int kSlots = 3;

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

    // returns immediately; the engine appears on a later call to publish()
    virtual void buildOrLoadEngine(const EngineKey& key) = 0;

    // must run inside the host's cuda window: deserializes and allocates once the
    // background build has produced a plan. true when an engine became available.
    virtual bool publish() = 0;

    virtual bool building() const = 0;
    virtual bool ready() const = 0;
    virtual bool failed() const = 0;

    virtual bool enqueue(int slot, cudaStream_t stream) = 0;
    virtual bool complete(int slot) = 0;

    virtual float* inputBinding(int slot) = 0;
    virtual float* outputBinding(int slot) = 0;

    virtual float lastInferenceMs() const = 0;
    virtual size_t deviceBytes() const = 0;
    virtual const char* lastError() const = 0;
};

}
