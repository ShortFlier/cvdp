#pragma once

#include "dp.h"

#include "letterbox.h"

#include "policy.h"

#include <utility>

NAMESPACE_DP_BEGIN

class Yolov8OutputDecoder {
public:
	bool decode(const Tensor& output,
				int batchIndex,
				int classNum,
				const std::vector<float>& scoreThresholds,
				std::vector<std::vector<BoxCandidate>>& candidates,
				const cv::Size& boxBounds = cv::Size(),
				int maskCoefficientCount = 0) const {
		return decodeCandidates(output, batchIndex, classNum, scoreThresholds, candidates,
			maskCoefficientCount, [&boxBounds](float cx, float cy, float width, float height, int,
											   cv::Rect& box) {
				box = rect(cx, cy, width, height);
				if (boxBounds.width > 0 && boxBounds.height > 0) {
					box = rectValidate(box, boxBounds);
					return !box.empty();
				}
				return true;
			});
	}

	bool decodeRotated(const Tensor& output,
					   int batchIndex,
					   int classNum,
					   const std::vector<float>& scoreThresholds,
					   std::vector<std::vector<RotatedBoxCandidate>>& candidates) const {
		return decodeCandidates(output, batchIndex, classNum, scoreThresholds, candidates, 1,
			[&output, batchIndex, classNum](float cx, float cy, float width, float height,
											int predictionIndex, cv::RotatedRect& box) {
				const float angle = *output.tensor.ptr<float>(batchIndex, 4 + classNum, predictionIndex);
				if (!std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(width)
					|| !std::isfinite(height) || !std::isfinite(angle) || width <= 0 || height <= 0) {
					return false;
				}
				box = cv::RotatedRect(cv::Point2f(cx, cy), cv::Size2f(width, height),
					angle * static_cast<float>(180.0 / CV_PI));
				return true;
			});
	}

private:
	template<typename Candidate, typename MakeBox>
	bool decodeCandidates(const Tensor& output,
						  int batchIndex,
						  int classNum,
						  const std::vector<float>& scoreThresholds,
						  std::vector<std::vector<Candidate>>& candidates,
						  int extraChannels,
						  MakeBox makeBox) const {
		candidates.clear();
		if (output.info.shape.size() != 3) {
			log_error("YOLOv8预测信息张量维度应为3, 当前为", output.info.shape.size());
			return false;
		}

		const int predictedClassNum = static_cast<int>(output.info.shape[1]) - 4 - extraChannels;
		if (predictedClassNum != classNum) {
			log_error("YOLOv8模型类别数与传入类别数不一致: 模型为",
				predictedClassNum, ", 传入为", classNum);
			return false;
		}

		const int predictionCount = static_cast<int>(output.info.shape[2]);
		candidates.resize(classNum);

		for (int predictionIndex = 0; predictionIndex < predictionCount; ++predictionIndex) {
			const float cx = *output.tensor.ptr<float>(batchIndex, 0, predictionIndex);
			const float cy = *output.tensor.ptr<float>(batchIndex, 1, predictionIndex);
			const float width = *output.tensor.ptr<float>(batchIndex, 2, predictionIndex);
			const float height = *output.tensor.ptr<float>(batchIndex, 3, predictionIndex);
			decltype(std::declval<Candidate>().result.box) box;
			if (!makeBox(cx, cy, width, height, predictionIndex, box)) {
				continue;
			}

			for (int classIndex = 0; classIndex < classNum; ++classIndex) {
				const float score = *output.tensor.ptr<float>(batchIndex, 4 + classIndex, predictionIndex);
				if (score >= scoreThresholds[classIndex]) {
					candidates[classIndex].push_back({ { box, score }, predictionIndex });
				}
			}
		}

		return true;
	}
};

template<typename _ParseImpl>
class Yolov8OBBLetterBoxResultParser : public ParserBase<
	Yolov8OBBLetterBoxResultParser<_ParseImpl>, _ParseImpl, OBBResArray> {
public:
	OBBResArray parse(const std::vector<Tensor>& outputs,
					  const _ParseImpl& letterboxParseImpl,
					  int classNum,
					  const std::vector<float>& scoreThresholds) {
		if (outputs.size() != 1 || outputs[0].info.shape.size() != 3) {
			log_error("YOLOv8 OBB需要一个三维输出张量");
			return {};
		}
		const auto& output = outputs[0];
		if (output.tensor.dims != 3 || output.tensor.type() != CV_32F
			|| output.info.shape[0] <= 0 || output.info.shape[1] <= 0 || output.info.shape[2] <= 0
			|| output.info.shape[0] != output.tensor.size[0]
			|| output.info.shape[1] != output.tensor.size[1]
			|| output.info.shape[2] != output.tensor.size[2]) {
			log_error("YOLOv8 OBB输出张量的形状或数据类型无效");
			return {};
		}
		const int batch = static_cast<int>(output.info.shape[0]);
		if (classNum <= 0 || scoreThresholds.size() < static_cast<size_t>(classNum)
			|| batch < 0 || letterboxParseImpl.size() < static_cast<size_t>(batch)) {
			log_error("YOLOv8 OBB类别、阈值或批次参数无效");
			return {};
		}
		OBBResArray results(batch);
		Yolov8OutputDecoder decoder;
		RotatedNmsPolicy nms;
		for (int batchIndex = 0; batchIndex < batch; ++batchIndex) {
			const auto& params = letterboxParseImpl[batchIndex].params();
			if (!std::isfinite(params[0]) || !std::isfinite(params[1])
				|| !std::isfinite(params[2]) || !std::isfinite(params[3])
				|| params[0] <= 0 || params[1] <= 0 || params[0] != params[1]) {
				log_error("YOLOv8 OBB仅支持等比例letterbox缩放");
				return {};
			}
			std::vector<std::vector<RotatedBoxCandidate>> candidates;
			if (!decoder.decodeRotated(output, batchIndex, classNum, scoreThresholds, candidates)) {
				return {};
			}
			ResultBatch<OBBRes> classResults(classNum);
			for (int classIndex = 0; classIndex < classNum; ++classIndex) {
				const float iouThreshold = classIndex < static_cast<int>(iouThresholds.size())
					? iouThresholds[classIndex] : DP_DEFAULT_IOU_THRESHOLD;
				const auto selected = nms.apply(candidates[classIndex], scoreThresholds[classIndex], iouThreshold);
				for (const auto& candidate : selected) {
					cv::RotatedRect box = candidate.result.box;
					box.center.x = static_cast<float>((box.center.x - params[2]) / params[0]);
					box.center.y = static_cast<float>((box.center.y - params[3]) / params[1]);
					box.size.width = static_cast<float>(box.size.width / params[0]);
					box.size.height = static_cast<float>(box.size.height / params[1]);
					classResults[classIndex].push_back({ box, candidate.result.score });
				}
			}
			results[batchIndex] = std::move(classResults);
		}
		return results;
	}

	std::vector<float> iouThresholds;
};

template<typename _ParseImpl, typename _OutputPolicy = NmsPolicy>
class Yolov8DetectLetterBoxResultParser : public ParserBase<
	Yolov8DetectLetterBoxResultParser<_ParseImpl, _OutputPolicy>, _ParseImpl, DetectResArray> {
public:
	DetectResArray parse(const std::vector<Tensor>& outputs,
						 const _ParseImpl& letterboxParseImpl,
						 int classNum,
						 const std::vector<float>& scoreThresholds) {
		if (outputs.size() != 1) {
			log_error("Yolov8DetectLetterBoxResultParser接受输出张量数量应为1, 当前为", outputs.size());
			return DetectResArray();
		}

		const auto& output = outputs[0];
		if (output.info.shape.size() != 3) {
			log_error("YOLOv8预测信息张量维度应为3, 当前为", output.info.shape.size());
			return DetectResArray();
		}

		const int batch = static_cast<int>(output.info.shape[0]);
		DetectResArray results(batch);
		Yolov8OutputDecoder decoder;
		_OutputPolicy outputPolicy;

		for (int batchIndex = 0; batchIndex < batch; ++batchIndex) {
			std::vector<std::vector<BoxCandidate>> candidatesByClass;
			if (!decoder.decode(
				output, batchIndex, classNum, scoreThresholds, candidatesByClass)) {
				return DetectResArray();
			}
			ResultBatch<DetectRes> classResults(classNum);

			for (int classIndex = 0; classIndex < classNum; ++classIndex) {
				const float iouThreshold = classIndex < static_cast<int>(iouThresholds.size())
					? iouThresholds[classIndex]
					: DP_DEFAULT_IOU_THRESHOLD;
				auto groups = outputPolicy.apply(
					candidatesByClass[classIndex],
					scoreThresholds[classIndex],
					iouThreshold);

				for (const auto& group : groups) {
					classResults[classIndex].push_back({
						letterboxParseImpl[batchIndex].enRect(group.result.box), group.result.score });
				}
			}

			results[batchIndex] = std::move(classResults);
		}

		return results;
	}

	std::vector<float> iouThresholds;
};

template<typename _ParseImpl, typename _OutputPolicy = NmsPolicy>
class Yolov8SegmentLetterBoxResultParser : public ParserBase<
	Yolov8SegmentLetterBoxResultParser<_ParseImpl, _OutputPolicy>, _ParseImpl, SegmentResArray> {
public:
	SegmentResArray parse(const std::vector<Tensor>& outputs,
						  const _ParseImpl& letterboxParseImpl,
						  int classNum,
						  const std::vector<float>& scoreThresholds) {
		if (outputs.size() != 2) {
			log_error("Yolov8SegmentLetterBoxResultParser接受输出张量数量应为2, 当前为", outputs.size());
			return SegmentResArray();
		}

		const auto& detections = outputs[0];
		const auto& protos = outputs[1];
		if (detections.info.shape.size() != 3) {
			log_error("YOLOv8预测信息张量维度应为3, 当前为", detections.info.shape.size());
			return SegmentResArray();
		}
		if (protos.info.shape.size() != 4) {
			log_error("YOLOv8原型掩膜张量维度应为4, 当前为", protos.info.shape.size());
			return SegmentResArray();
		}

		const int batch = static_cast<int>(detections.info.shape[0]);
		const int predictionInfo = static_cast<int>(detections.info.shape[1]);
		const int maskChannels = static_cast<int>(protos.info.shape[1]);
		const int maskHeight = static_cast<int>(protos.info.shape[2]);
		const int maskWidth = static_cast<int>(protos.info.shape[3]);
		const std::vector<int> protoShape{ 1, maskChannels, maskHeight, maskWidth };

		SegmentResArray results;
		results.reserve(batch);
		Yolov8OutputDecoder decoder;
		_OutputPolicy outputPolicy;
		OrMatPolicy orMatPolicy;

		for (int batchIndex = 0; batchIndex < batch; ++batchIndex) {
			const auto& letterbox = letterboxParseImpl[batchIndex];
			const cv::Size inputSize = letterbox.targetSize();
			std::vector<std::vector<BoxCandidate>> candidatesByClass;
			if (!decoder.decode(
				detections,
				batchIndex,
				classNum,
				scoreThresholds,
				candidatesByClass,
				inputSize,
				maskChannels)) {
				return SegmentResArray();
			}
			std::vector<std::vector<BoxCandidateGroup>> groupsByClass(classNum);

			for (int classIndex = 0; classIndex < classNum; ++classIndex) {
				const float iouThreshold = classIndex < static_cast<int>(iouThresholds.size())
					? iouThresholds[classIndex]
					: DP_DEFAULT_IOU_THRESHOLD;
				groupsByClass[classIndex] = outputPolicy.apply(
					candidatesByClass[classIndex],
					scoreThresholds[classIndex],
					iouThreshold);
			}

			bool hasSelectedCandidates = false;
			for (const auto& classGroups : groupsByClass) {
				hasSelectedCandidates = hasSelectedCandidates || !classGroups.empty();
			}

			ResultBatch<SegmentRes> classResults(classNum);
			if (hasSelectedCandidates) {
				cv::Mat maskProtos(
					protoShape,
					CV_32F,
					const_cast<float*>(protos.tensor.ptr<float>(batchIndex)));
				const auto& letterboxParams = letterbox.params();

				for (int classIndex = 0; classIndex < classNum; ++classIndex) {
					for (const auto& group : groupsByClass[classIndex]) {
						const cv::Rect groupBox = letterbox.enRect(group.result.box);
						if (groupBox.empty()) {
							continue;
						}

						std::vector<SegmentRes> memberMasks;
						memberMasks.reserve(group.members.size());
						for (const auto& member : group.members) {
							const cv::Rect memberBox = letterbox.enRect(member.result.box);
							if (memberBox.empty()) {
								continue;
							}

							SegmentRes mask = decodeRawMask(
								detections,
								batchIndex,
								member.predictionIndex,
								member.result.score,
								classNum,
								predictionInfo,
								maskProtos,
								maskChannels,
								maskHeight,
								maskWidth,
								inputSize,
								letterboxParams,
								memberBox);
							memberMasks.push_back(std::move(mask));
						}

						if (memberMasks.empty()) {
							continue;
						}

						SegmentRes rawMask;
						if (!orMatPolicy.apply(memberMasks, rawMask)) {
							log_error("NMM原型掩膜合并失败：成员掩膜类型或尺寸不一致");
							return SegmentResArray();
						}

						SegmentRes finalMask = decodeMask(
							rawMask,
							maskHeight,
							maskWidth,
							inputSize,
							letterbox);
						if (finalMask.mask.empty() || finalMask.box.empty()) {
							continue;
						}

						classResults[classIndex].push_back({
							finalMask.box, group.result.score, std::move(finalMask.mask) });
					}
				}
			}

			results.push_back(std::move(classResults));
		}

		return results;
	}

	std::vector<float> iouThresholds;

private:
	static SegmentRes decodeRawMask(const Tensor& detections,
								 int batchIndex,
								 int predictionIndex,
								 float score,
								 int classNum,
								 int predictionInfo,
								 const cv::Mat& maskProtos,
								 int maskChannels,
								 int maskHeight,
								 int maskWidth,
								 const cv::Size& inputSize,
								 const cv::Vec4d& letterboxParams,
								 const cv::Rect& originalBox) {
		const int netWidth = inputSize.width;
		const int netHeight = inputSize.height;
		int rangeX = static_cast<int>(std::floor(
			(originalBox.x * letterboxParams[0] + letterboxParams[2]) / netWidth * maskWidth));
		int rangeY = static_cast<int>(std::floor(
			(originalBox.y * letterboxParams[1] + letterboxParams[3]) / netHeight * maskHeight));
		int rangeWidth = static_cast<int>(std::ceil(
			((originalBox.x + originalBox.width) * letterboxParams[0] + letterboxParams[2])
			/ netWidth * maskWidth)) - rangeX;
		int rangeHeight = static_cast<int>(std::ceil(
			((originalBox.y + originalBox.height) * letterboxParams[1] + letterboxParams[3])
			/ netHeight * maskHeight)) - rangeY;

		rangeWidth = std::max(rangeWidth, 1);
		rangeHeight = std::max(rangeHeight, 1);
		if (rangeX + rangeWidth > maskWidth) {
			if (maskWidth - rangeX > 0) {
				rangeWidth = maskWidth - rangeX;
			} else {
				rangeX -= 1;
			}
		}
		if (rangeY + rangeHeight > maskHeight) {
			if (maskHeight - rangeY > 0) {
				rangeHeight = maskHeight - rangeY;
			} else {
				rangeY -= 1;
			}
		}

		std::vector<cv::Range> protoRanges{
			cv::Range(0, 1),
			cv::Range::all(),
			cv::Range(rangeY, rangeY + rangeHeight),
			cv::Range(rangeX, rangeX + rangeWidth)
		};
		cv::Mat croppedProtos = maskProtos(protoRanges).clone();
		croppedProtos = croppedProtos.reshape(0, { maskChannels, rangeWidth * rangeHeight });

		std::vector<cv::Range> coefficientRanges{
			cv::Range(batchIndex, batchIndex + 1),
			cv::Range(4 + classNum, predictionInfo),
			cv::Range(predictionIndex, predictionIndex + 1)
		};
		cv::Mat coefficients = detections.tensor(coefficientRanges).clone();
		coefficients = coefficients.reshape(0, { 1, predictionInfo - (4 + classNum) });

		cv::Mat maskFeatures = coefficients * croppedProtos;
		maskFeatures = maskFeatures.reshape(0, rangeHeight);
		cv::Mat probabilities;
		cv::exp(-maskFeatures, probabilities);
		probabilities = 1.0 / (1.0 + probabilities);
		cv::Mat rawMask;
		probabilities.convertTo(rawMask, CV_8UC1, 255);
		return { cv::Rect(rangeX, rangeY, rangeWidth, rangeHeight), score, std::move(rawMask) };
	}

	template<typename _LetterBox>
	static SegmentRes decodeMask(const SegmentRes& rawMask,
							  int maskHeight,
							  int maskWidth,
							  const cv::Size& inputSize,
							  const _LetterBox& letterbox) {
		const cv::Rect inputBox = scaleRect(rawMask.box, cv::Size(maskWidth, maskHeight), inputSize);
		const cv::Rect originalBox = letterbox.enRect(inputBox);
		if (originalBox.empty()) {
			return {};
		}

		cv::Mat originalMask;
		cv::resize(rawMask.mask, originalMask, originalBox.size(), 0, 0, cv::INTER_LINEAR);
		return { originalBox, rawMask.score, std::move(originalMask) };
	}
};



NAMESPACE_DP_END