#include "yolov8.h"
#include "dplog.h"

#ifdef ORT_API_VERSION
#error "The public YOLOv8 header must not include ONNX Runtime headers"
#endif
// #ifdef NAMESPACE_DP_BEGIN
// #error "The public YOLOv8 header must not include pipeline implementation headers"
// #endif

#include <stdexcept>
#include <type_traits>
#include <utility>

namespace {
std::string infoMessage;
std::string debugMessage;
void captureInfo(const std::string& message) { infoMessage = message; }
void captureDebug(const std::string& message) { debugMessage = message; }
}

template<typename Detector, typename Result>
void checkPublicInterface() {
	static_assert(std::is_same_v<decltype(std::declval<Detector&>().run(
		std::declval<const std::vector<cv::Mat>&>())), Result>);
	static_assert(!std::is_copy_constructible_v<Detector>);
	static_assert(!std::is_move_constructible_v<Detector>);

	Detector detector(2, { 0.3f, 0.4f });
	detector.setDeviceType(dp::DeviceType::CPU);
	detector.setDeviceType(dp::DeviceType::NV_CUDA);
	detector.setDeviceType(dp::DeviceType::OpenVINO_CPU);
	detector.setCPUParams(1);
	detector.setOpenVINOCPUParams(1);
	detector.setCUDAParams(0);
	detector.setScaleFactor(1.0f / 255.0f);
	detector.setFillColor(cv::Scalar(114, 114, 114));
	detector.setSwapRB(true);
	detector.setLetterBoxParams(true, false, true);
	detector.setInputTensorIndex(-1);
	detector.setInputTensorIndex(0);
	detector.setIouThreshold({ 0.4f, 0.4f });
	detector.setClassNum(2);
	detector.setScoreThreshs({ 0.3f, 0.4f });
	detector.setDynamicInputSize(cv::Size(640, 640));

	try {
		detector.setDeviceType(static_cast<dp::DeviceType>(-1));
		throw std::runtime_error("invalid device was accepted");
	} catch (const std::invalid_argument&) {
	}
}

int main() {
	dp::setLogLevel(dp::Debug);
	dp::setInfoLogger(captureInfo);
	dp::setDebugLogger(captureDebug);
	dp::Yolov8OnnxDetector detector(3, { 0.25f });
	if (infoMessage != "DP类别数：3") {
		throw std::runtime_error("detector did not use configured logger");
	}
	if (debugMessage != "DP分数阈值：(0.25,0.5,0.5)") {
		throw std::runtime_error("detector did not format thresholds for the logger");
	}
	dp::setInfoLogger(nullptr);
	dp::setDebugLogger(nullptr);

	checkPublicInterface<dp::Yolov8OnnxDetector, dp::DetectResArray>();
	checkPublicInterface<dp::Yolov8OnnxOBBDetector, dp::OBBResArray>();
	checkPublicInterface<dp::Yolov8OnnxSegmenter, dp::SegmentResArray>();
	checkPublicInterface<dp::Yolov8OnnxNmmDetector, dp::DetectResArray>();
	checkPublicInterface<dp::Yolov8OnnxNmmSegmenter, dp::SegmentResArray>();
}
