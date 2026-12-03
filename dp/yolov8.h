#pragma once

#include "result.h"

#include <memory>
#include <vector>

namespace dp {

enum class DeviceType { CPU, NV_CUDA, OpenVINO_CPU };

class Yolov8OnnxDetector {
public:
	explicit Yolov8OnnxDetector(int classNum, const std::vector<float>& thresholds = {});
	~Yolov8OnnxDetector();
	Yolov8OnnxDetector(const Yolov8OnnxDetector&) = delete;
	Yolov8OnnxDetector& operator=(const Yolov8OnnxDetector&) = delete;

	void setDeviceType(DeviceType device);
	void setCPUParams(unsigned short intra, unsigned short inter = 0);
	void setOpenVINOCPUParams(unsigned short threads, unsigned short streams = 0);
	void setCUDAParams(unsigned short deviceId);
	void setScaleFactor(float scale);
	void setFillColor(const cv::Scalar& color);
	void setSwapRB(bool swap);
	void setIouThreshold(const std::vector<float>& thresholds);
	void setClassNum(int classNum);
	void setScoreThreshs(const std::vector<float>& thresholds);
	void setDynamicInputSize(const cv::Size& size);
	void loadModel(const char* path, const char* cfg = nullptr);
	DetectResArray run(const std::vector<cv::Mat>& images);

private:
	class Impl;
	std::unique_ptr<Impl> impl_;
};

class Yolov8OnnxOBBDetector {
public:
	explicit Yolov8OnnxOBBDetector(int classNum, const std::vector<float>& thresholds = {});
	~Yolov8OnnxOBBDetector();
	Yolov8OnnxOBBDetector(const Yolov8OnnxOBBDetector&) = delete;
	Yolov8OnnxOBBDetector& operator=(const Yolov8OnnxOBBDetector&) = delete;

	void setDeviceType(DeviceType device);
	void setCPUParams(unsigned short intra, unsigned short inter = 0);
	void setOpenVINOCPUParams(unsigned short threads, unsigned short streams = 0);
	void setCUDAParams(unsigned short deviceId);
	void setScaleFactor(float scale);
	void setFillColor(const cv::Scalar& color);
	void setSwapRB(bool swap);
	void setIouThreshold(const std::vector<float>& thresholds);
	void setClassNum(int classNum);
	void setScoreThreshs(const std::vector<float>& thresholds);
	void setDynamicInputSize(const cv::Size& size);
	void loadModel(const char* path, const char* cfg = nullptr);
	OBBResArray run(const std::vector<cv::Mat>& images);

private:
	class Impl;
	std::unique_ptr<Impl> impl_;
};

class Yolov8OnnxSegmenter {
public:
	explicit Yolov8OnnxSegmenter(int classNum, const std::vector<float>& thresholds = {});
	~Yolov8OnnxSegmenter();
	Yolov8OnnxSegmenter(const Yolov8OnnxSegmenter&) = delete;
	Yolov8OnnxSegmenter& operator=(const Yolov8OnnxSegmenter&) = delete;

	void setDeviceType(DeviceType device);
	void setCPUParams(unsigned short intra, unsigned short inter = 0);
	void setOpenVINOCPUParams(unsigned short threads, unsigned short streams = 0);
	void setCUDAParams(unsigned short deviceId);
	void setScaleFactor(float scale);
	void setFillColor(const cv::Scalar& color);
	void setSwapRB(bool swap);
	void setIouThreshold(const std::vector<float>& thresholds);
	void setClassNum(int classNum);
	void setScoreThreshs(const std::vector<float>& thresholds);
	void setDynamicInputSize(const cv::Size& size);
	void loadModel(const char* path, const char* cfg = nullptr);
	SegmentResArray run(const std::vector<cv::Mat>& images);

private:
	class Impl;
	std::unique_ptr<Impl> impl_;
};

class Yolov8OnnxNmmDetector {
public:
	explicit Yolov8OnnxNmmDetector(int classNum, const std::vector<float>& thresholds = {});
	~Yolov8OnnxNmmDetector();
	Yolov8OnnxNmmDetector(const Yolov8OnnxNmmDetector&) = delete;
	Yolov8OnnxNmmDetector& operator=(const Yolov8OnnxNmmDetector&) = delete;

	void setDeviceType(DeviceType device);
	void setCPUParams(unsigned short intra, unsigned short inter = 0);
	void setOpenVINOCPUParams(unsigned short threads, unsigned short streams = 0);
	void setCUDAParams(unsigned short deviceId);
	void setScaleFactor(float scale);
	void setFillColor(const cv::Scalar& color);
	void setSwapRB(bool swap);
	void setIouThreshold(const std::vector<float>& thresholds);
	void setClassNum(int classNum);
	void setScoreThreshs(const std::vector<float>& thresholds);
	void setDynamicInputSize(const cv::Size& size);
	void loadModel(const char* path, const char* cfg = nullptr);
	DetectResArray run(const std::vector<cv::Mat>& images);

private:
	class Impl;
	std::unique_ptr<Impl> impl_;
};

class Yolov8OnnxNmmSegmenter {
public:
	explicit Yolov8OnnxNmmSegmenter(int classNum, const std::vector<float>& thresholds = {});
	~Yolov8OnnxNmmSegmenter();
	Yolov8OnnxNmmSegmenter(const Yolov8OnnxNmmSegmenter&) = delete;
	Yolov8OnnxNmmSegmenter& operator=(const Yolov8OnnxNmmSegmenter&) = delete;

	void setDeviceType(DeviceType device);
	void setCPUParams(unsigned short intra, unsigned short inter = 0);
	void setOpenVINOCPUParams(unsigned short threads, unsigned short streams = 0);
	void setCUDAParams(unsigned short deviceId);
	void setScaleFactor(float scale);
	void setFillColor(const cv::Scalar& color);
	void setSwapRB(bool swap);
	void setIouThreshold(const std::vector<float>& thresholds);
	void setClassNum(int classNum);
	void setScoreThreshs(const std::vector<float>& thresholds);
	void setDynamicInputSize(const cv::Size& size);
	void loadModel(const char* path, const char* cfg = nullptr);
	SegmentResArray run(const std::vector<cv::Mat>& images);

private:
	class Impl;
	std::unique_ptr<Impl> impl_;
};

}
