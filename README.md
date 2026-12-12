# dpdetect

## 项目简介

`dpdetect` 是一个基于 OpenCV和ONNX的深度学习推理封装类库，旨在尽可能多对流行的深度学习模型进行[加载模型->输入图片数据->完成推理并解析]这一过程封装。

## 目录结构

- `demo.cpp` - 演示程序入口
- `dp/` - 推理封装类库
- `log/` - 演示程序使用的 spdlog 日志适配模块（`dp` 不依赖）

## 日志输出

`dp` 默认将 debug、info 日志写到 `std::cout`，warn 写到 `std::clog`，
error 写到 `std::cerr`；默认输出加锁，每条日志带级别前缀。
可使用 `dp::setLogLevel(dp::Warn)` 设置最低输出级别（包含该级别），
`dp::getLogLevel()` 获取当前级别；默认是 `dp::Info`。
被过滤的日志不会拼接消息或调用输出函数，但调用参数仍会被求值。
可包含 `dplog.h`，分别调用 `dp::setDebugLogger`、`dp::setInfoLogger`、
`dp::setWarnLogger`、`dp::setErrorLogger` 设置对应级别的输出函数：

```cpp
#include "dplog.h"

void myInfoLogger(const std::string& message) {
    // 将拼接后的消息交给应用程序的日志系统
}

dp::setInfoLogger(myInfoLogger);
// dp::setInfoLogger(nullptr);  // 恢复默认控制台输出
```

输出函数接收不含级别前缀的完整消息；可以设置为空函数来忽略某级日志。
设置输出函数和日志级别不是线程安全的：应在推理运行前完成配置，不要在推理运行中设置。
如需更改，必须确保没有其他线程同时设置相关配置、读取日志级别或输出日志。
自定义输出函数可能被多个线程同时调用，其线程安全及异常处理由调用方负责。
输出函数应在程序运行期间保持有效。
日志参数按顺序拼接，不解析格式占位符。支持字符串、数值、
`vector<int/int64_t/float/double>` 和 `cv::Size`；向量及尺寸输出为
`(1,2)`，浮点数最多保留六位小数并去掉末尾的零。其他类型（包括流格式控制符）
输出 `#!unknown!#`；空的 C 字符串指针输出 `(null)`。
例如 `dp::log_info("类别数：", 3)` 输出 `类别数：3`。
项目当前的 CMake 构建使用 C++17。
`dp` 不再需要 spdlog 或原来的 `log` 静态库。
演示程序会在推理前将四个输出函数设置为 spdlog 适配器，构建演示程序需要 spdlog。
仅构建 `dp` 时可通过 CMake 设置 `-DBUILD_DEMO=OFF`，无需查找 spdlog。

## 设计文档

- [`dp` 模块设计说明](docx/DP-DESIGN.md)

## 目前支持

- onnx运行推理
  -  yolov8的检测、实例分割和OBB旋转框检测支持，使用"#include <yolov8.h>"
  
### 使用示例

```cpp
#include "yolov8.h"
#include <opencv2/imgcodecs.hpp>

using namespace dp;

const int classNum = 2;
Yolov8OnnxDetector detector(
    classNum,
    std::vector<float>{0.25f, 0.25f});

detector.setDeviceType(DeviceType::CPU);
detector.loadModel("model/detect.onnx");

cv::Mat image = cv::imread("test/test.jpg", cv::IMREAD_COLOR);
DetectResArray results = detector.run(std::vector<cv::Mat>{image});

const auto& batch = results.batchAt(0);
const std::vector<DetectRes>& category = batch.classAt(0);
// 或：const auto& category = results.batchClassAt(0, 0);
for (const DetectRes& result : category) {
    // result.box / result.score
}
```

检测和分割结果均按批次、类别、检测项组织。每个 `DetectRes` 包含一个检测框和分数；每个 `SegmentRes` 还包含对应检测框区域的掩膜。访问下标越界时，`batchAt`、`classAt` 和 `batchClassAt` 抛出 `std::out_of_range`。

实例分割使用 `Yolov8OnnxSegmenter`，返回 `SegmentResArray`。如模型输入是动态尺寸，应在加载或运行前调用 `setDynamicInputSize` 指定预处理尺寸。完整的设备配置和动态批次示例可参考仓库中的 `demo.cpp`。

OBB检测使用 `Yolov8OnnxOBBDetector`，返回 `OBBResArray`，按批次、类别、检测项组织。模型输出应为 `[B, 4 + C + 1, N]`，最后一个通道是弧度角；`OBBRes::box` 是原图坐标下的 `cv::RotatedRect`，角度为度。旋转框不裁剪到图像边界，可能有顶点位于图像外；NMS按类别计算旋转矩形的交并比。OBB解析只支持等比例letterbox缩放。

`Yolov8OnnxNmmDetector` 和 `Yolov8OnnxNmmSegmenter` 分别提供 NMM 检测和分割。五个类型通过 `yolov8.h` 提供普通类接口，调用方需链接 `dp` 库；设备使用 `DeviceType::CPU`、`DeviceType::NV_CUDA` 或 `DeviceType::OpenVINO_CPU` 设置。类型不可复制或移动。

