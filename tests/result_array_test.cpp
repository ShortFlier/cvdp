#include "yolov8.h"
#include "yolov8parser.h"

#include <cmath>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace {

void check(bool condition) {
	if (!condition) {
		throw std::runtime_error("result array test failed");
	}
}

template<typename Function>
void checkOutOfRange(Function function) {
	try {
		function();
	} catch (const std::out_of_range&) {
		return;
	}
	throw std::runtime_error("expected std::out_of_range");
}

template<typename Array>
void checkAccess(Array& results) {
	check(&results.batchAt(0).classAt(0) == &results.batchClassAt(0, 0));
	const Array& constResults = results;
	check(&constResults.batchAt(0).classAt(0) == &constResults.batchClassAt(0, 0));
	checkOutOfRange([&] { results.batchAt(-1); });
	checkOutOfRange([&] { constResults.batchClassAt(2, 0); });
	checkOutOfRange([&] { results.batchAt(0).classAt(-1); });
	checkOutOfRange([&] { constResults.batchClassAt(0, 2); });
}

dp::Tensor predictions(bool segmentation) {
	const int channels = segmentation ? 7 : 6;
	const int dimensions[] = { 2, channels, 3 };
	dp::Tensor result{ { "predictions", { 2, channels, 3 } },
		cv::Mat(3, dimensions, CV_32F, cv::Scalar(0)) };
	for (int batch = 0; batch < 2; ++batch) {
		for (int index = 0; index < 3; ++index) {
			*result.tensor.ptr<float>(batch, 0, index) = 4.0f + index * 4.0f;
			*result.tensor.ptr<float>(batch, 1, index) = 4.0f;
			*result.tensor.ptr<float>(batch, 2, index) = 2.0f;
			*result.tensor.ptr<float>(batch, 3, index) = 2.0f;
			if (segmentation) {
				*result.tensor.ptr<float>(batch, 6, index) = index == 1 ? -2.0f : 2.0f;
			}
		}
	}
	*result.tensor.ptr<float>(0, 4, 0) = 0.9f;
	*result.tensor.ptr<float>(0, 4, 1) = 0.8f;
	*result.tensor.ptr<float>(0, 5, 2) = 0.7f;
	*result.tensor.ptr<float>(1, 5, 1) = 0.6f;
	return result;
}

template<typename Result>
void checkItem(const Result& item, const cv::Rect& box, float score) {
	check(item.box == box);
	check(std::abs(item.score - score) < 0.0001f);
}

template<typename Policy>
void testParsers() {
	using ParseImpl = dp::LetterBoxParseImpl<dp::LetterBox<>>;
	const ParseImpl letterboxes(2, dp::LetterBox<>(cv::Size(16, 16), cv::Size(16, 16)));
	const std::vector<float> thresholds{ 0.5f, 0.5f };
	dp::Yolov8DetectLetterBoxResultParser<ParseImpl, Policy> detectParser;
	auto detections = detectParser.parse({ predictions(false) }, letterboxes, 2, thresholds);
	checkAccess(detections);
	check(detections.size() == 2 && detections.batchAt(0).size() == 2);
	check(detections.batchClassAt(0, 0).size() == 2);
	checkItem(detections.batchClassAt(0, 0)[0], cv::Rect(3, 3, 2, 2), 0.9f);
	checkItem(detections.batchClassAt(0, 0)[1], cv::Rect(7, 3, 2, 2), 0.8f);
	checkItem(detections.batchClassAt(0, 1).at(0), cv::Rect(11, 3, 2, 2), 0.7f);
	check(detections.batchClassAt(1, 0).empty());
	checkItem(detections.batchClassAt(1, 1).at(0), cv::Rect(7, 3, 2, 2), 0.6f);

	const int protoDimensions[] = { 2, 1, 16, 16 };
	dp::Tensor protos{ { "protos", { 2, 1, 16, 16 } },
		cv::Mat(4, protoDimensions, CV_32F, cv::Scalar(1)) };
	dp::Yolov8SegmentLetterBoxResultParser<ParseImpl, Policy> segmentParser;
	auto segments = segmentParser.parse({ predictions(true), protos }, letterboxes, 2, thresholds);
	checkAccess(segments);
	check(segments.size() == 2 && segments.batchAt(0).size() == 2);
	check(segments.batchClassAt(0, 0).size() == 2);
	const auto& first = segments.batchClassAt(0, 0)[0];
	const auto& second = segments.batchClassAt(0, 0)[1];
	checkItem(first, cv::Rect(3, 3, 2, 2), 0.9f);
	checkItem(second, cv::Rect(7, 3, 2, 2), 0.8f);
	check(first.mask.type() == CV_8UC1 && first.mask.size() == first.box.size());
	check(second.mask.type() == CV_8UC1 && second.mask.size() == second.box.size());
	check(first.mask.at<unsigned char>(0, 0) > 200);
	check(second.mask.at<unsigned char>(0, 0) < 50);
	checkItem(segments.batchClassAt(0, 1).at(0), cv::Rect(11, 3, 2, 2), 0.7f);
	check(segments.batchClassAt(1, 0).empty());
	checkItem(segments.batchClassAt(1, 1).at(0), cv::Rect(7, 3, 2, 2), 0.6f);
}

void testRotatedNms() {
	const auto box = [](float width, float height, float angle) {
		return cv::RotatedRect(cv::Point2f(10, 10), cv::Size2f(width, height), angle);
	};
	const std::vector<dp::RotatedBoxCandidate> candidates{
		{ { box(10, 2, 0), 0.9f }, 0 },
		{ { box(10, 2, 0), 0.8f }, 1 },
		{ { box(10, 2, 90), 0.7f }, 2 },
		{ { box(2, 1, 0), 0.6f }, 3 }
	};
	dp::RotatedNmsPolicy nms;
	const auto selected = nms.apply(candidates, 0.5f, 0.4f);
	check(selected.size() == 3);
	check(selected[0].predictionIndex == 0);
	check(selected[1].predictionIndex == 2);
	check(selected[2].predictionIndex == 3);
	check(nms.apply(candidates, 0.9f, 0.4f).empty());
	check(nms.apply(candidates, 0.5f, 0.05f).size() == 1);
	const std::vector<dp::RotatedBoxCandidate> partial{
		{ { box(10, 2, 0), 0.9f }, 0 },
		{ { box(10, 2, 45), 0.8f }, 1 }
	};
	check(nms.apply(partial, 0.5f, 0.1f).size() == 1);
	check(nms.apply(partial, 0.5f, 0.3f).size() == 2);
}

void testObbParser() {
	using Box = dp::LetterBox<>;
	using ParseImpl = dp::LetterBoxParseImpl<Box>;
	const ParseImpl letterboxes{
		Box(cv::Size(32, 16), cv::Size(16, 16)),
		Box(cv::Size(16, 16), cv::Size(16, 16))
	};
	auto tensor = predictions(true);
	for (int batch = 0; batch < 2; ++batch) {
		for (int index = 0; index < 3; ++index) {
			*tensor.tensor.ptr<float>(batch, 0, index) = 8.25f;
			*tensor.tensor.ptr<float>(batch, 1, index) = 8.5f;
			*tensor.tensor.ptr<float>(batch, 2, index) = 8.0f;
			*tensor.tensor.ptr<float>(batch, 3, index) = 4.0f;
			*tensor.tensor.ptr<float>(batch, 6, index) = static_cast<float>(CV_PI / 4);
		}
	}
	dp::Yolov8OBBLetterBoxResultParser<ParseImpl> parser;
	const std::vector<float> thresholds{ 0.5f, 0.5f };
	auto results = parser.parse({ tensor }, letterboxes, 2, thresholds);
	checkAccess(results);
	check(results.size() == 2);
	check(results.batchClassAt(0, 0).size() == 1);
	check(results.batchClassAt(0, 1).size() == 1);
	const auto& first = results.batchClassAt(0, 0)[0];
	check(std::abs(first.score - 0.9f) < 0.0001f);
	check(std::abs(first.box.center.x - 16.5f) < 0.0001f);
	check(std::abs(first.box.center.y - 9.0f) < 0.0001f);
	check(std::abs(first.box.size.width - 16.0f) < 0.0001f);
	check(std::abs(first.box.size.height - 8.0f) < 0.0001f);
	check(std::abs(first.box.angle - 45.0f) < 0.0001f);
	check(results.batchClassAt(1, 0).empty());
	check(results.batchClassAt(1, 1).size() == 1);
	check(std::abs(results.batchClassAt(1, 1)[0].box.center.x - 8.25f) < 0.0001f);
	parser.iouThresholds = { 1.0f };
	check(parser.parse({ tensor }, letterboxes, 2, thresholds).batchClassAt(0, 0).size() == 2);
	check(parser.parse({ tensor }, letterboxes, 1, { 0.5f }).empty());
	check(parser.parse({ tensor }, letterboxes, 2, { 0.5f }).empty());
	check(parser.parse({}, letterboxes, 2, thresholds).empty());
	auto invalidTensor = tensor;
	invalidTensor.info.shape[2] = 4;
	check(parser.parse({ invalidTensor }, letterboxes, 2, thresholds).empty());
	*tensor.tensor.ptr<float>(0, 3, 0) = 0.0f;
	check(parser.parse({ tensor }, letterboxes, 2, thresholds).batchClassAt(0, 0).size() == 1);

	using StretchBox = dp::LetterBox<false, true>;
	using StretchParseImpl = dp::LetterBoxParseImpl<StretchBox>;
	dp::Yolov8OBBLetterBoxResultParser<StretchParseImpl> stretchParser;
	const StretchParseImpl stretchBoxes(2, StretchBox(cv::Size(32, 16), cv::Size(16, 16)));
	check(stretchParser.parse({ tensor }, stretchBoxes, 2, thresholds).empty());
}

}

int main() {
	static_assert(std::is_same_v<decltype(std::declval<dp::DetectResArray&>().batchClassAt(0, 0)),
		std::vector<dp::DetectRes>&>);
	static_assert(std::is_same_v<decltype(std::declval<const dp::SegmentResArray&>().batchClassAt(0, 0)),
		const std::vector<dp::SegmentRes>&>);
	static_assert(std::is_same_v<decltype(std::declval<dp::Yolov8OnnxOBBDetector&>().run(
		std::declval<const std::vector<cv::Mat>&>())), dp::OBBResArray>);
	testParsers<dp::NmsPolicy>();
	testParsers<dp::NmmPolicy>();
	testRotatedNms();
	testObbParser();
}
