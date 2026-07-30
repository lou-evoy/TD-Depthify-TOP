#pragma once

namespace depthify {

// nvinfer_10.dll and friends live in TouchDesigner's bin directory; hosts other than
// TouchDesigner must add it before the first delay-loaded TensorRT symbol is touched
bool useTouchDesignerRuntime();

}
