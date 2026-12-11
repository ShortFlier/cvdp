#pragma once

#include <opencv2/core.hpp>
#include <vector>

#include "dpcom.h"

NAMESPACE_DP_BEGIN

struct OBBRes {
	cv::RotatedRect box;
	float score;
};

struct DetectRes {
	cv::Rect box;
	float score;
};

struct SegmentRes {
	cv::Rect box;
	float score;
	cv::Mat mask;
};

template<typename Result>
class ResultBatch : public std::vector<std::vector<Result>> {
public:
	using ClassResults = std::vector<Result>;
	using std::vector<ClassResults>::vector;

	ClassResults& classAt(int classIndex) {
		return this->at(classIndex);
	}

	const ClassResults& classAt(int classIndex) const {
		return this->at(classIndex);
	}
};

template<typename Result>
class ResultArray : public std::vector<ResultBatch<Result>> {
public:
	using Batch = ResultBatch<Result>;
	using ClassResults = typename Batch::ClassResults;
	using std::vector<Batch>::vector;

	Batch& batchAt(int batchIndex) {
		return this->at(batchIndex);
	}

	const Batch& batchAt(int batchIndex) const {
		return this->at(batchIndex);
	}

	ClassResults& batchClassAt(int batchIndex, int classIndex) {
		return batchAt(batchIndex).classAt(classIndex);
	}

	const ClassResults& batchClassAt(int batchIndex, int classIndex) const {
		return batchAt(batchIndex).classAt(classIndex);
	}
};

// 结果按图像批次、类别、检测项组织。
using DetectResArray = ResultArray<DetectRes>;
using SegmentResArray = ResultArray<SegmentRes>;
using OBBResArray = ResultArray<OBBRes>;

NAMESPACE_DP_END
