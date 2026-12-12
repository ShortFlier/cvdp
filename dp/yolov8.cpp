#include "yolov8.h"

#include "onnx.h"
#include "yolov8parser.h"

#include <stdexcept>

NAMESPACE_DP_BEGIN


namespace {
	
using Preprocessor = LetterBoxPreprocessor;
using ParseImpl = LetterBoxParseImpl;
using DetectParser = Yolov8DetectLetterBoxResultParser<ParseImpl, NmsPolicy>;
using OBBParser = Yolov8OBBLetterBoxResultParser<ParseImpl>;
using SegmentParser = Yolov8SegmentLetterBoxResultParser<ParseImpl, NmsPolicy>;
using NmmDetectParser = Yolov8DetectLetterBoxResultParser<ParseImpl, NmmPolicy>;
using NmmSegmentParser = Yolov8SegmentLetterBoxResultParser<ParseImpl, NmmPolicy>;

OnnxLoader::DeviceType toOnnxDevice(DeviceType device) {
	switch (device) {
	case DeviceType::CPU: return OnnxLoader::CPU;
	case DeviceType::NV_CUDA: return OnnxLoader::NV_CUDA;
	case DeviceType::OpenVINO_CPU: return OnnxLoader::OpenVINO_CPU;
	}
	return OnnxLoader::CPU;
}

}

// Each public class owns its original pipeline specialization.
#define DEFINE_YOLOV8_CLASS(Class, Pipeline, Result) \
	class Class::Impl { \
	public: \
		Impl(){} \
		Impl(int classNum, const std::vector<float>& thresholds) : pipeline(classNum, thresholds) {} \
		Pipeline pipeline; \
	}; \
	Class::Class(int classNum, const std::vector<float>& thresholds) \
		: impl_(std::make_unique<Impl>(classNum, thresholds)) {} \
	Class::~Class() = default; \
	void Class::setDeviceType(DeviceType device) { impl_->pipeline._modelLoader.setDeviceType(toOnnxDevice(device)); } \
	void Class::setCPUParams(unsigned short intra, unsigned short inter) { impl_->pipeline._modelLoader.setCPUParams(intra, inter); } \
	void Class::setOpenVINOCPUParams(unsigned short threads, unsigned short streams) { impl_->pipeline._modelLoader.setOpenVINOCPUParams(threads, streams); } \
	void Class::setCUDAParams(unsigned short deviceId) { impl_->pipeline._modelLoader.setCUDAParams(deviceId); } \
	void Class::setScaleFactor(float scale) { impl_->pipeline._preprocessor.setScaleFactor(scale); } \
	void Class::setFillColor(const cv::Scalar& color) { impl_->pipeline._preprocessor.setFillColor(color); } \
	void Class::setSwapRB(bool swap) { impl_->pipeline._preprocessor.setSwapRB(swap); } \
	void Class::setLetterBoxParams(bool keepScaleRatio, bool scaleUp, bool centerAnchor) { impl_->pipeline._preprocessor.setLetterBoxParams(keepScaleRatio, scaleUp, centerAnchor); } \
	void Class::setInputTensorIndex(int index) { impl_->pipeline._preprocessor.setInputTensorIndex(index); } \
	void Class::setIouThreshold(const std::vector<float>& thresholds) { impl_->pipeline._parser.iouThresholds = thresholds; } \
	void Class::setClassNum(int classNum) { impl_->pipeline.setClassNum(classNum); } \
	void Class::setScoreThreshs(const std::vector<float>& thresholds) { impl_->pipeline.setScoreThreshs(thresholds); } \
	void Class::setDynamicInputSize(const cv::Size& size) { impl_->pipeline.setDynamicInputSize(size); } \
	void Class::loadModel(const char* path, const char* cfg) { impl_->pipeline.loadModel(path, cfg); } \
	Result Class::run(const std::vector<cv::Mat>& images) { return impl_->pipeline.run(images); }

using DetectPipeline = DPDetector<OnnxLoader, Preprocessor, OnnxRunner, DetectParser>;
using OBBPipeline = DPOBBDetector<OnnxLoader, Preprocessor, OnnxRunner, OBBParser>;
using SegmentPipeline = DPSegmentor<OnnxLoader, Preprocessor, OnnxRunner, SegmentParser>;
using NmmDetectPipeline = DPDetector<OnnxLoader, Preprocessor, OnnxRunner, NmmDetectParser>;
using NmmSegmentPipeline = DPSegmentor<OnnxLoader, Preprocessor, OnnxRunner, NmmSegmentParser>;

DEFINE_YOLOV8_CLASS(Yolov8OnnxDetector, DetectPipeline, DetectResArray)
DEFINE_YOLOV8_CLASS(Yolov8OnnxOBBDetector, OBBPipeline, OBBResArray)
DEFINE_YOLOV8_CLASS(Yolov8OnnxSegmenter, SegmentPipeline, SegmentResArray)
DEFINE_YOLOV8_CLASS(Yolov8OnnxNmmDetector, NmmDetectPipeline, DetectResArray)
DEFINE_YOLOV8_CLASS(Yolov8OnnxNmmSegmenter, NmmSegmentPipeline, SegmentResArray)

#undef DEFINE_YOLOV8_CLASS

NAMESPACE_DP_END
