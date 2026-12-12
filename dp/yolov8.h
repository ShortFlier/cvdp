#pragma once

#include "result.h"

#include <memory>
#include <vector>

NAMESPACE_DP_BEGIN

/// ONNX Runtime 推理设备；默认使用 NV_CUDA。
enum class DeviceType { CPU, NV_CUDA, OpenVINO_CPU };

/*
	@Constructor
		classNum，模型类别数。
		thresholds，各类别分数阈值，未提供的类别使用 0.5。

	@setDeviceType
		device，推理设备，默认为 NV_CUDA；CUDA 或 OpenVINO 执行提供器设置失败时回退到 CPU。
		应在加载模型前设置。

	@setCPUParams
		intra，CPU 推理的算子内部线程数，0 表示使用 CPU 线程数的一半。
		inter，算子间并发数，默认 0 表示不设置并行执行。

	@setOpenVINOCPUParams
		threads，OpenVINO CPU 线程数，0 表示使用 CPU 线程数的一半。
		streams，OpenVINO 流数，默认 0 表示使用默认值。

	@setCUDAParams
		deviceId，CUDA 设备 ID，默认为 0。

	@setScaleFactor
		scale，图像预处理缩放系数，默认为 1/255。

	@setFillColor
		color，LetterBox 填充颜色，默认为 (114,114,114)。

	@setSwapRB
		swap，预处理时是否交换 B/R 通道，默认为 true。

	@setLetterBoxParams
		keepScaleRatio，是否保持宽高比，默认为 true；OBB 解析仅支持等比例缩放。
		scaleUp，是否允许放大图像，默认为 false。
		centerAnchor，是否居中填充，默认为 true；false 时图像左上角对齐。

	@setInputTensorIndex
		index，图像输入张量索引，默认 -1 表示自动选择第一个四维输入。
		预处理器只生成一个输入张量，多输入模型仍需自定义预处理器。

	@setIouThreshold
		thresholds，各类别 IoU 阈值，未提供的类别使用 0.4。

	@setClassNum
		classNum，模型类别数；修改后应重新设置与类别数匹配的分数阈值。

	@setScoreThreshs
		thresholds，各类别分数阈值，未提供的类别使用 0.5。

	@setDynamicInputSize
		size，动态尺寸模型的预处理输入宽高。

	@loadModel
		path，ONNX 模型路径。
		cfg，配置文件路径，当前 ONNX 实现不使用。

	@run
		images，输入图像批次。
		返回值，按图像批次、类别、检测项组织的结果。
*/
#define DP_DECLARE_YOLOV8_CLASS(Class, Result) \
class Class { \
public: \
	Class(); \
	explicit Class(int classNum, const std::vector<float>& thresholds = {}); \
	~Class(); \
	Class(const Class&) = delete; \
	Class& operator=(const Class&) = delete; \
	void setDeviceType(DeviceType device); \
	void setCPUParams(unsigned short intra, unsigned short inter = 0); \
	void setOpenVINOCPUParams(unsigned short threads, unsigned short streams = 0); \
	void setCUDAParams(unsigned short deviceId); \
	void setScaleFactor(float scale); \
	void setFillColor(const cv::Scalar& color); \
	void setSwapRB(bool swap); \
	void setLetterBoxParams(bool keepScaleRatio, bool scaleUp, bool centerAnchor); \
	void setInputTensorIndex(int index); \
	void setIouThreshold(const std::vector<float>& thresholds); \
	void setClassNum(int classNum); \
	void setScoreThreshs(const std::vector<float>& thresholds); \
	void setDynamicInputSize(const cv::Size& size); \
	void loadModel(const char* path, const char* cfg = nullptr); \
	Result run(const std::vector<cv::Mat>& images); \
private: \
	class Impl; \
	std::unique_ptr<Impl> impl_; \
};

/// YOLOv8 检测模型，使用 NMS 处理检测框。
DP_DECLARE_YOLOV8_CLASS(Yolov8OnnxDetector, DetectResArray)
/// YOLOv8 旋转框检测模型，使用 NMS 处理检测框。
DP_DECLARE_YOLOV8_CLASS(Yolov8OnnxOBBDetector, OBBResArray)
/// YOLOv8 实例分割模型，使用 NMS 处理检测框。
DP_DECLARE_YOLOV8_CLASS(Yolov8OnnxSegmenter, SegmentResArray)
/// YOLOv8 检测模型，使用 NMM 合并检测框。
DP_DECLARE_YOLOV8_CLASS(Yolov8OnnxNmmDetector, DetectResArray)
/// YOLOv8 实例分割模型，使用 NMM 合并检测框。
DP_DECLARE_YOLOV8_CLASS(Yolov8OnnxNmmSegmenter, SegmentResArray)

#undef DP_DECLARE_YOLOV8_CLASS

NAMESPACE_DP_END
