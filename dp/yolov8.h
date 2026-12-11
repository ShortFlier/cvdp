#pragma once

#include "result.h"

#include <memory>
#include <vector>

NAMESPACE_DP_BEGIN

/// ONNX Runtime 推理设备；默认使用 NV_CUDA。
enum class DeviceType { CPU, NV_CUDA, OpenVINO_CPU };

/// YOLOv8 检测模型，使用 NMS 处理检测框。
class Yolov8OnnxDetector {
public:
	/// 指定模型类别数和各类别分数阈值；未提供的阈值补为 0.5。
	Yolov8OnnxDetector();
	explicit Yolov8OnnxDetector(int classNum, const std::vector<float>& thresholds = {});
	~Yolov8OnnxDetector();
	Yolov8OnnxDetector(const Yolov8OnnxDetector&) = delete;
	Yolov8OnnxDetector& operator=(const Yolov8OnnxDetector&) = delete;

	/// 设置推理设备；在加载模型前设置。
	void setDeviceType(DeviceType device);
	/// 设置 CPU intra/inter 并发数；intra 为 0 时使用 CPU 线程数的一半，inter 为 0 时不设置并行执行。
	void setCPUParams(unsigned short intra, unsigned short inter = 0);
	/// 设置 OpenVINO CPU 线程数和流数；threads 为 0 时使用 CPU 线程数的一半，streams 为 0 时使用默认值。
	void setOpenVINOCPUParams(unsigned short threads, unsigned short streams = 0);
	/// 设置 CUDA 推理设备 ID。
	void setCUDAParams(unsigned short deviceId);
	/// 设置图像预处理缩放系数，默认为 1/255。
	void setScaleFactor(float scale);
	/// 设置 LetterBox 填充颜色，默认为 (114, 114, 114)。
	void setFillColor(const cv::Scalar& color);
	/// 设置预处理时是否交换 B/R 通道，默认为 true。
	void setSwapRB(bool swap);
	/// 按类别设置 IoU 阈值；未提供的类别使用默认值 0.4。
	void setIouThreshold(const std::vector<float>& thresholds);
	/// 设置类别数；修改后应重新设置与类别数匹配的分数阈值。
	void setClassNum(int classNum);
	/// 按类别设置分数阈值；未提供的类别补为 0.5。
	void setScoreThreshs(const std::vector<float>& thresholds);
	/// 为动态尺寸模型指定预处理输入宽高。
	void setDynamicInputSize(const cv::Size& size);
	/// 加载 ONNX 模型并读取输入、输出信息；cfg 在当前 ONNX 实现中不使用。
	void loadModel(const char* path, const char* cfg = nullptr);
	/// 对图像批次执行推理，结果按图像批次、类别、检测项组织。
	DetectResArray run(const std::vector<cv::Mat>& images);

private:
	class Impl;
	std::unique_ptr<Impl> impl_;
};

/// YOLOv8 旋转框检测模型，使用 NMS 处理检测框。
class Yolov8OnnxOBBDetector {
public:
	/// 指定模型类别数和各类别分数阈值；未提供的阈值补为 0.5。
	Yolov8OnnxOBBDetector();
	explicit Yolov8OnnxOBBDetector(int classNum, const std::vector<float>& thresholds = {});
	~Yolov8OnnxOBBDetector();
	Yolov8OnnxOBBDetector(const Yolov8OnnxOBBDetector&) = delete;
	Yolov8OnnxOBBDetector& operator=(const Yolov8OnnxOBBDetector&) = delete;

	/// 设置推理设备；在加载模型前设置。
	void setDeviceType(DeviceType device);
	/// 设置 CPU intra/inter 并发数；intra 为 0 时使用 CPU 线程数的一半，inter 为 0 时不设置并行执行。
	void setCPUParams(unsigned short intra, unsigned short inter = 0);
	/// 设置 OpenVINO CPU 线程数和流数；threads 为 0 时使用 CPU 线程数的一半，streams 为 0 时使用默认值。
	void setOpenVINOCPUParams(unsigned short threads, unsigned short streams = 0);
	/// 设置 CUDA 推理设备 ID。
	void setCUDAParams(unsigned short deviceId);
	/// 设置图像预处理缩放系数，默认为 1/255。
	void setScaleFactor(float scale);
	/// 设置 LetterBox 填充颜色，默认为 (114, 114, 114)。
	void setFillColor(const cv::Scalar& color);
	/// 设置预处理时是否交换 B/R 通道，默认为 true。
	void setSwapRB(bool swap);
	/// 按类别设置 IoU 阈值；未提供的类别使用默认值 0.4。
	void setIouThreshold(const std::vector<float>& thresholds);
	/// 设置类别数；修改后应重新设置与类别数匹配的分数阈值。
	void setClassNum(int classNum);
	/// 按类别设置分数阈值；未提供的类别补为 0.5。
	void setScoreThreshs(const std::vector<float>& thresholds);
	/// 为动态尺寸模型指定预处理输入宽高。
	void setDynamicInputSize(const cv::Size& size);
	/// 加载 ONNX 模型并读取输入、输出信息；cfg 在当前 ONNX 实现中不使用。
	void loadModel(const char* path, const char* cfg = nullptr);
	/// 对图像批次执行推理，结果按图像批次、类别、检测项组织。
	OBBResArray run(const std::vector<cv::Mat>& images);

private:
	class Impl;
	std::unique_ptr<Impl> impl_;
};

/// YOLOv8 实例分割模型，使用 NMS 处理检测框。
class Yolov8OnnxSegmenter {
public:
	/// 指定模型类别数和各类别分数阈值；未提供的阈值补为 0.5。
	Yolov8OnnxSegmenter();
	explicit Yolov8OnnxSegmenter(int classNum, const std::vector<float>& thresholds = {});
	~Yolov8OnnxSegmenter();
	Yolov8OnnxSegmenter(const Yolov8OnnxSegmenter&) = delete;
	Yolov8OnnxSegmenter& operator=(const Yolov8OnnxSegmenter&) = delete;

	/// 设置推理设备；在加载模型前设置。
	void setDeviceType(DeviceType device);
	/// 设置 CPU intra/inter 并发数；intra 为 0 时使用 CPU 线程数的一半，inter 为 0 时不设置并行执行。
	void setCPUParams(unsigned short intra, unsigned short inter = 0);
	/// 设置 OpenVINO CPU 线程数和流数；threads 为 0 时使用 CPU 线程数的一半，streams 为 0 时使用默认值。
	void setOpenVINOCPUParams(unsigned short threads, unsigned short streams = 0);
	/// 设置 CUDA 推理设备 ID。
	void setCUDAParams(unsigned short deviceId);
	/// 设置图像预处理缩放系数，默认为 1/255。
	void setScaleFactor(float scale);
	/// 设置 LetterBox 填充颜色，默认为 (114, 114, 114)。
	void setFillColor(const cv::Scalar& color);
	/// 设置预处理时是否交换 B/R 通道，默认为 true。
	void setSwapRB(bool swap);
	/// 按类别设置 IoU 阈值；未提供的类别使用默认值 0.4。
	void setIouThreshold(const std::vector<float>& thresholds);
	/// 设置类别数；修改后应重新设置与类别数匹配的分数阈值。
	void setClassNum(int classNum);
	/// 按类别设置分数阈值；未提供的类别补为 0.5。
	void setScoreThreshs(const std::vector<float>& thresholds);
	/// 为动态尺寸模型指定预处理输入宽高。
	void setDynamicInputSize(const cv::Size& size);
	/// 加载 ONNX 模型并读取输入、输出信息；cfg 在当前 ONNX 实现中不使用。
	void loadModel(const char* path, const char* cfg = nullptr);
	/// 对图像批次执行推理，结果按图像批次、类别、检测项组织。
	SegmentResArray run(const std::vector<cv::Mat>& images);

private:
	class Impl;
	std::unique_ptr<Impl> impl_;
};

/// YOLOv8 检测模型，使用 NMM 合并检测框。
class Yolov8OnnxNmmDetector {
public:
	/// 指定模型类别数和各类别分数阈值；未提供的阈值补为 0.5。
	Yolov8OnnxNmmDetector();
	explicit Yolov8OnnxNmmDetector(int classNum, const std::vector<float>& thresholds = {});
	~Yolov8OnnxNmmDetector();
	Yolov8OnnxNmmDetector(const Yolov8OnnxNmmDetector&) = delete;
	Yolov8OnnxNmmDetector& operator=(const Yolov8OnnxNmmDetector&) = delete;

	/// 设置推理设备；在加载模型前设置。
	void setDeviceType(DeviceType device);
	/// 设置 CPU intra/inter 并发数；intra 为 0 时使用 CPU 线程数的一半，inter 为 0 时不设置并行执行。
	void setCPUParams(unsigned short intra, unsigned short inter = 0);
	/// 设置 OpenVINO CPU 线程数和流数；threads 为 0 时使用 CPU 线程数的一半，streams 为 0 时使用默认值。
	void setOpenVINOCPUParams(unsigned short threads, unsigned short streams = 0);
	/// 设置 CUDA 推理设备 ID。
	void setCUDAParams(unsigned short deviceId);
	/// 设置图像预处理缩放系数，默认为 1/255。
	void setScaleFactor(float scale);
	/// 设置 LetterBox 填充颜色，默认为 (114, 114, 114)。
	void setFillColor(const cv::Scalar& color);
	/// 设置预处理时是否交换 B/R 通道，默认为 true。
	void setSwapRB(bool swap);
	/// 按类别设置 IoU 阈值；未提供的类别使用默认值 0.4。
	void setIouThreshold(const std::vector<float>& thresholds);
	/// 设置类别数；修改后应重新设置与类别数匹配的分数阈值。
	void setClassNum(int classNum);
	/// 按类别设置分数阈值；未提供的类别补为 0.5。
	void setScoreThreshs(const std::vector<float>& thresholds);
	/// 为动态尺寸模型指定预处理输入宽高。
	void setDynamicInputSize(const cv::Size& size);
	/// 加载 ONNX 模型并读取输入、输出信息；cfg 在当前 ONNX 实现中不使用。
	void loadModel(const char* path, const char* cfg = nullptr);
	/// 对图像批次执行推理，结果按图像批次、类别、检测项组织。
	DetectResArray run(const std::vector<cv::Mat>& images);

private:
	class Impl;
	std::unique_ptr<Impl> impl_;
};

/// YOLOv8 实例分割模型，使用 NMM 合并检测框。
class Yolov8OnnxNmmSegmenter {
public:
	/// 指定模型类别数和各类别分数阈值；未提供的阈值补为 0.5。
	Yolov8OnnxNmmSegmenter();
	explicit Yolov8OnnxNmmSegmenter(int classNum, const std::vector<float>& thresholds = {});
	~Yolov8OnnxNmmSegmenter();
	Yolov8OnnxNmmSegmenter(const Yolov8OnnxNmmSegmenter&) = delete;
	Yolov8OnnxNmmSegmenter& operator=(const Yolov8OnnxNmmSegmenter&) = delete;

	/// 设置推理设备；在加载模型前设置。
	void setDeviceType(DeviceType device);
	/// 设置 CPU intra/inter 并发数；intra 为 0 时使用 CPU 线程数的一半，inter 为 0 时不设置并行执行。
	void setCPUParams(unsigned short intra, unsigned short inter = 0);
	/// 设置 OpenVINO CPU 线程数和流数；threads 为 0 时使用 CPU 线程数的一半，streams 为 0 时使用默认值。
	void setOpenVINOCPUParams(unsigned short threads, unsigned short streams = 0);
	/// 设置 CUDA 推理设备 ID。
	void setCUDAParams(unsigned short deviceId);
	/// 设置图像预处理缩放系数，默认为 1/255。
	void setScaleFactor(float scale);
	/// 设置 LetterBox 填充颜色，默认为 (114, 114, 114)。
	void setFillColor(const cv::Scalar& color);
	/// 设置预处理时是否交换 B/R 通道，默认为 true。
	void setSwapRB(bool swap);
	/// 按类别设置 IoU 阈值；未提供的类别使用默认值 0.4。
	void setIouThreshold(const std::vector<float>& thresholds);
	/// 设置类别数；修改后应重新设置与类别数匹配的分数阈值。
	void setClassNum(int classNum);
	/// 按类别设置分数阈值；未提供的类别补为 0.5。
	void setScoreThreshs(const std::vector<float>& thresholds);
	/// 为动态尺寸模型指定预处理输入宽高。
	void setDynamicInputSize(const cv::Size& size);
	/// 加载 ONNX 模型并读取输入、输出信息；cfg 在当前 ONNX 实现中不使用。
	void loadModel(const char* path, const char* cfg = nullptr);
	/// 对图像批次执行推理，结果按图像批次、类别、检测项组织。
	SegmentResArray run(const std::vector<cv::Mat>& images);

private:
	class Impl;
	std::unique_ptr<Impl> impl_;
};

NAMESPACE_DP_END
