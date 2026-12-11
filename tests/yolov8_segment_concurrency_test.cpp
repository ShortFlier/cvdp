#include "yolov8.h"
#include "dplog.h"

#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <exception>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>

namespace {
constexpr int sliceCount = 4;
constexpr int classCount = 2;
std::atomic<bool> cudaEnabled{false};
std::atomic<int> errors{0};
std::mutex outputMutex;

void captureInfo(const std::string& message) {
	if (message.find("Onnx推理模式: CUDA") != std::string::npos) {
		cudaEnabled = true;
	}
}

void captureError(const std::string& message) {
	++errors;
	std::lock_guard<std::mutex> lock(outputMutex);
	std::cerr << message << '\n';
}

void checkResult(const dp::SegmentResArray& result, size_t expectedBatch) {
	if (result.size() != expectedBatch) {
		throw std::runtime_error("Unexpected result batch size");
	}
	for (const auto& batch : result) {
		if (batch.size() != classCount) {
			throw std::runtime_error("Unexpected result class count");
		}
	}
	if (errors.load() != 0) {
		throw std::runtime_error("Inference logged an error");
	}
}

struct Comparison {
	size_t detections = 0;
	size_t countMismatches = 0;
	size_t boxMismatches = 0;
	size_t scoreMismatches = 0;
	size_t maskMismatches = 0;
	size_t maskPixels = 0;
	size_t maskPixelsOverOne = 0;
	double maxScoreDifference = 0;
	double maxMaskDifference = 0;

	bool passed() const {
		return countMismatches == 0 && boxMismatches == 0 &&
			scoreMismatches == 0 && maskMismatches == 0;
	}

	void print(const char* label) const {
		std::cout << label << ": detections=" << detections
			<< ", count mismatches=" << countMismatches
			<< ", box mismatches=" << boxMismatches
			<< ", score mismatches=" << scoreMismatches
			<< ", max score diff=" << maxScoreDifference
			<< ", mask mismatches=" << maskMismatches
			<< ", max mask diff=" << maxMaskDifference
			<< ", mask pixels diff>1=" << maskPixelsOverOne << "/" << maskPixels << '\n';
	}
};

void compare(const dp::ResultBatch<dp::SegmentRes>& expected,
			 const dp::ResultBatch<dp::SegmentRes>& actual,
			 Comparison& comparison) {
	for (int c = 0; c < classCount; ++c) {
		if (expected[c].size() != actual[c].size()) {
			++comparison.countMismatches;
			continue;
		}
		for (size_t i = 0; i < expected[c].size(); ++i) {
			const auto& a = expected[c][i];
			const auto& b = actual[c][i];
			++comparison.detections;
			if (a.box != b.box) {
				++comparison.boxMismatches;
			}
			const double scoreDifference = std::abs(a.score - b.score);
			comparison.maxScoreDifference = std::max(comparison.maxScoreDifference, scoreDifference);
			if (!std::isfinite(scoreDifference) || scoreDifference > 1e-4) {
				++comparison.scoreMismatches;
			}
			if (a.mask.size() != b.mask.size() || a.mask.type() != b.mask.type() ||
				a.mask.type() != CV_8UC1 || a.mask.empty()) {
				++comparison.maskMismatches;
				continue;
			}
			cv::Mat difference;
			cv::absdiff(a.mask, b.mask, difference);
			const double maskDifference = cv::norm(difference, cv::NORM_INF);
			comparison.maxMaskDifference = std::max(comparison.maxMaskDifference, maskDifference);
			comparison.maskPixels += difference.total();
			if (maskDifference > 1.0) {
				++comparison.maskMismatches;
				comparison.maskPixelsOverOne += static_cast<size_t>(cv::countNonZero(difference > 1));
			}
		}
	}
}

void runTest(dp::DeviceType device, int rounds) {
	const cv::Mat source = cv::imread("test\\t4x4.jpg", cv::IMREAD_COLOR);
	if (source.empty() || source.size() != cv::Size(2448, 2048)) {
		throw std::runtime_error("Cannot read test\\t4x4.jpg at 2448x2048");
	}
	const cv::Size sliceSize(1600, 1600);
	const std::array<cv::Point, sliceCount> origins{{
		{0, 0}, {0, 448}, {848, 0}, {848, 448}
	}};
	std::vector<cv::Mat> slices;
	for (const auto& origin : origins) {
		slices.push_back(source(cv::Rect(origin, sliceSize)).clone());
	}

	dp::Yolov8OnnxSegmenter segmenter(classCount);
	segmenter.setDeviceType(device);
	segmenter.setDynamicInputSize(cv::Size(640, 640));
	if (device == dp::DeviceType::CPU) {
		segmenter.setCPUParams(2, 0);
	}
	segmenter.loadModel("model\\dynseg.onnx");
	if (device == dp::DeviceType::NV_CUDA && !cudaEnabled.load()) {
		throw std::runtime_error("CUDA was not enabled; refusing to test a CPU fallback");
	}

	if (device == dp::DeviceType::NV_CUDA) {
		const auto warmup = segmenter.run({slices[0]});
		checkResult(warmup, 1);
		std::cout << "CUDA warmup completed\n";
	}

	const auto batch = segmenter.run(slices);
	checkResult(batch, sliceCount);
	std::array<dp::SegmentResArray, sliceCount> baseline;
	Comparison batchComparison;
	Comparison sequentialComparison;
	Comparison concurrentComparison;
	for (int i = 0; i < sliceCount; ++i) {
		baseline[i] = segmenter.run({slices[i]});
		checkResult(baseline[i], 1);
		compare(batch[i], baseline[i][0], batchComparison);
		size_t detections = 0;
		for (const auto& classResults : baseline[i][0]) {
			detections += classResults.size();
		}
		std::cout << "Slice " << i << ": " << detections << " detections\n";
	}
	for (int repeat = 0; repeat < 5; ++repeat) {
		for (int i = 0; i < sliceCount; ++i) {
			const auto result = segmenter.run({slices[i]});
			checkResult(result, 1);
			compare(baseline[i][0], result[0], sequentialComparison);
		}
	}
	batchComparison.print("Batch vs sequential");
	sequentialComparison.print("Repeated sequential vs sequential");

	const auto start = std::chrono::steady_clock::now();
	for (int round = 0; round < rounds; ++round) {
		std::mutex mutex;
		std::condition_variable ready;
		int waiting = 0;
		bool go = false;
		std::array<dp::SegmentResArray, sliceCount> results;
		std::array<std::exception_ptr, sliceCount> exceptions{};
		std::array<std::thread, sliceCount> workers;
		int started = 0;
		try {
			for (int i = 0; i < sliceCount; ++i) {
				workers[i] = std::thread([&, i] {
					{
						std::unique_lock<std::mutex> lock(mutex);
						++waiting;
						ready.notify_all();
						ready.wait(lock, [&] { return go; });
					}
					try {
						results[i] = segmenter.run({slices[i]});
					} catch (...) {
						exceptions[i] = std::current_exception();
					}
				});
				++started;
			}
		} catch (...) {
			{
				std::lock_guard<std::mutex> lock(mutex);
				go = true;
			}
			ready.notify_all();
			for (int i = 0; i < started; ++i) {
				workers[i].join();
			}
			throw;
		}
		{
			std::unique_lock<std::mutex> lock(mutex);
			ready.wait(lock, [&] { return waiting == sliceCount; });
			go = true;
		}
		ready.notify_all();
		for (auto& worker : workers) {
			worker.join();
		}
		for (int i = 0; i < sliceCount; ++i) {
			if (exceptions[i]) {
				std::rethrow_exception(exceptions[i]);
			}
			checkResult(results[i], 1);
			compare(baseline[i][0], results[i][0], concurrentComparison);
		}
		if ((round + 1) % 10 == 0) {
			std::cout << "Completed rounds: " << round + 1 << '\n';
		}
	}
	const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
	concurrentComparison.print("Concurrent vs sequential");
	if (!batchComparison.passed() || !sequentialComparison.passed() || !concurrentComparison.passed()) {
		throw std::runtime_error("Results exceeded comparison tolerances");
	}
	std::cout << "PASS: " << rounds << " rounds, " << rounds * sliceCount
		<< " concurrent calls, elapsed " << elapsed << " s\n";
}
}

int main(int argc, char** argv) {
	try {
		std::cout << std::unitbuf;
		if (argc < 2 || argc > 3 || (std::string(argv[1]) != "cpu" && std::string(argv[1]) != "cuda")) {
			throw std::runtime_error("Usage: yolov8_segment_concurrency_test cpu|cuda [rounds]");
		}
		const int rounds = argc == 3 ? std::stoi(argv[2]) : 30;
		if (rounds <= 0) {
			throw std::runtime_error("Rounds must be positive");
		}
		dp::setLogLevel(dp::Info);
		dp::setInfoLogger(captureInfo);
		dp::setErrorLogger(captureError);
		const auto device = std::string(argv[1]) == "cpu" ? dp::DeviceType::CPU : dp::DeviceType::NV_CUDA;
		std::cout << "Device: " << argv[1] << ", rounds: " << rounds << '\n';
		runTest(device, rounds);
		return 0;
	} catch (const std::exception& e) {
		std::cerr << "FAIL: " << e.what() << '\n';
		return 1;
	}
}
