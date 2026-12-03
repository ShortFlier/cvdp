#include "yolov8.h"

#ifdef ORT_API_VERSION
#error "The public YOLOv8 header must not include ONNX Runtime headers"
#endif
#ifdef NAMESPACE_DP_BEGIN
#error "The public YOLOv8 header must not include pipeline implementation headers"
#endif

#include <stdexcept>
#include <type_traits>
#include <utility>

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
	checkPublicInterface<dp::Yolov8OnnxDetector, dp::DetectResArray>();
	checkPublicInterface<dp::Yolov8OnnxOBBDetector, dp::OBBResArray>();
	checkPublicInterface<dp::Yolov8OnnxSegmenter, dp::SegmentResArray>();
	checkPublicInterface<dp::Yolov8OnnxNmmDetector, dp::DetectResArray>();
	checkPublicInterface<dp::Yolov8OnnxNmmSegmenter, dp::SegmentResArray>();
}
