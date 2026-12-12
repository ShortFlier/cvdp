#pragma once

#include "dputility.h"

#include "dp.h"

#include <stdexcept>

NAMESPACE_DP_BEGIN

/*
	@Constructor
		@keepScaleRatio，是否保持宽高比
		@scaleUp =false只缩小不放大
		@centerAnchor true，图像居中对齐；false，图像左上角对齐

	@set
		@srcSize 输入图像尺寸
		@targetSize 目标尺寸
		@color 填充颜色
*/
class LetterBox {
public:
	explicit LetterBox(bool keepScaleRatio = true, bool scaleUp = false, bool centerAnchor = true);

	void set(cv::Size srcSize, cv::Size targetSize,
		const cv::Scalar& color);

	// [ratio_x, ratio_y, pad_x, pad_y]
	const cv::Vec4d& params() const {
		return _params;
	}

	const cv::Size& targetSize() const {
		return _targetSize;
	}

	const cv::Size& srcSize() const {
		return _srcSize;
	}

	cv::Mat apply(const cv::Mat& srcMat) const;

	// 将检测框从 letterbox 后的坐标系反算回原图坐标系。
	cv::Rect enRect(const cv::Rect& rect) const;

private:
	bool _keepScaleRatio;
	bool _scaleUp;
	bool _centerAnchor;
	cv::Size _srcSize;
	cv::Size _targetSize;
	cv::Scalar _color;
	/*
		[ratio_x, ratio_y, pad_x, pad_y]
		ratio_x: 水平方向缩放比例
		ratio_y: 垂直方向缩放比例
		pad_x: 水平方向补边像素数
		pad_y: 垂直方向补边像素数
	*/
	cv::Vec4d _params;
};

inline LetterBox::LetterBox(bool keepScaleRatio, bool scaleUp, bool centerAnchor)
	: _keepScaleRatio(keepScaleRatio), _scaleUp(scaleUp), _centerAnchor(centerAnchor) {}

inline void LetterBox::set(cv::Size srcSize, cv::Size targetSize,
	const cv::Scalar& color)
{
	if (srcSize.width <= 0 || srcSize.height <= 0 || targetSize.width <= 0 || targetSize.height <= 0) {
		log_error("LetterBox参数设置不正确，srcSize", srcSize, "，targetSize", targetSize);
		throw std::invalid_argument("LetterBox::set传入非法srcSize或targetSize");
	}
	_srcSize = srcSize;
	_targetSize = targetSize;
	_color = color;

	float ratio[2] = {
		static_cast<float>(_targetSize.width) / static_cast<float>(_srcSize.width),
		static_cast<float>(_targetSize.height) / static_cast<float>(_srcSize.height)
	};
	if (_keepScaleRatio) {
		// 统一缩放比例，保证原图完整显示。
		const float ratioValue = std::min(ratio[0], ratio[1]);
		ratio[0] = ratioValue;
		ratio[1] = ratioValue;
	}
	if (!_scaleUp) {
		// 只缩小不放大，避免小图被强行拉大带来失真。
		ratio[0] = std::min(ratio[0], 1.0f);
		ratio[1] = std::min(ratio[1], 1.0f);
	}

	// 记录缩放后的宽高，后续据此计算需要补边的像素数。
	int new_un_pad[2] = {
		static_cast<int>(std::round((float)_srcSize.width * ratio[0])),
		static_cast<int>(std::round((float)_srcSize.height * ratio[1]))
	};

	// 目标尺寸与缩放后尺寸的差值就是需要填充的空白区域。
	int dw = _targetSize.width - new_un_pad[0];
	int dh = _targetSize.height - new_un_pad[1];

	if (_centerAnchor) {
		// 左右、上下各分一半，保证补边居中。
		dw /= 2;
		dh /= 2;
	} else {
		dw = 0;
		dh = 0;
	}

	// 保存缩放比例和左上角补边量，供结果坐标反算使用。
	int top = static_cast<int>(std::round(dh - 0.1f));
	int left = static_cast<int>(std::round(dw - 0.1f));

	_params = cv::Vec4d(ratio[0], ratio[1], left, top);
}

inline cv::Mat LetterBox::apply(const cv::Mat& srcMat) const
{
	const int newW = static_cast<int>(std::round(_srcSize.width * _params[0]));
	const int newH = static_cast<int>(std::round(_srcSize.height * _params[1]));
	const int padLeft = static_cast<int>(_params[2]);
	const int padTop = static_cast<int>(_params[3]);

	cv::Mat resized;
	if (srcMat.size() != cv::Size(newW, newH)) {
		cv::resize(srcMat, resized, cv::Size(newW, newH), 0, 0, cv::INTER_LINEAR);
	}
	else {
		resized = srcMat;
	}

	cv::Mat dst(_targetSize.height, _targetSize.width, srcMat.type(), _color);
	cv::Rect roi(padLeft, padTop, newW, newH);
	resized.copyTo(dst(roi));

	return dst;
}

inline cv::Rect LetterBox::enRect(const cv::Rect& rect) const
{
	// 将检测框从 letterbox 后的坐标系反算回原图坐标系。
	int ltx = static_cast<int>(std::floor((rect.x - _params[2]) / _params[0]));
	int lty = static_cast<int>(std::floor((rect.y - _params[3]) / _params[1]));

	int rbx = static_cast<int>(std::ceil((rect.x + rect.width - _params[2]) / _params[0]));
	int rby = static_cast<int>(std::ceil((rect.y + rect.height - _params[3]) / _params[1]));

	int width = rbx - ltx;
	int height = rby - lty;

	// 再裁剪到原图有效范围内，避免越界。
	cv::Rect oriRect(ltx, lty, width, height);
	return rectValidate(oriRect, _srcSize);
}










using LetterBoxParseImpl=std::vector<LetterBox>;
/*
	LetterBox预处理器
	处理后返回指定大小，并且归一化到[0,1]的浮点图像。
		输入索引默认为 -1，自动选择第一个四维输入。
*/
class LetterBoxPreprocessor: public PreprocessBase<LetterBoxPreprocessor, LetterBoxParseImpl>{
private:
	float _scalefactor = 1.0f/255.0f;
	cv::Scalar _fillColor = cv::Scalar(114, 114, 114);
	bool _swapRB = true;
	int _index = -1;
	LetterBox _letterBox;

public:
	void setLetterBoxParams(bool keepScaleRatio, bool scaleUp, bool centerAnchor) {
		_letterBox = LetterBox(keepScaleRatio, scaleUp, centerAnchor);
	}

	void setInputTensorIndex(int index) {
		_index = index;
	}

	void setScaleFactor(float scalefactor) {
		_scalefactor = scalefactor;
	}

	void setFillColor(const cv::Scalar& fillColor) {
		_fillColor = fillColor;
	}

	void setSwapRB(bool swapRB) {
		_swapRB = swapRB;
	}

	std::vector<Tensor> preprocess(const std::vector<cv::Mat>& srcMats,
		 							const std::vector<TensorInfo>& inputSize,
									const cv::Size& dynamicInputSize,
									LetterBoxParseImpl& letterBoxs) {

		//获取模型图片输入尺寸
		//如果为动态尺寸，使用 dynamicInputSize 作为目标尺寸。								
		cv::Size targetSize;
		if (_index >= 0 && (static_cast<size_t>(_index) >= inputSize.size() || inputSize[_index].shape.size() != 4)) {
			log_error("输入张量索引错误：", _index);
			return {};
		}
		const int index = getImageInputSize(inputSize, targetSize, _index);
		if (index < 0) {
			log_error("没有找到合适的输入张量！");
			return {};
		}
		if(targetSize.width <= 0 || targetSize.height <= 0){
			targetSize = dynamicInputSize;
		}
		
		
		Tensor tensor;
		tensor.info=inputSize[index];
		
		//创建对应LetterBox实例
		LetterBoxParseImpl _letterBoxs(srcMats.size(), _letterBox);

		//使用LetterBox缩放指定尺寸
		std::vector<cv::Mat> letterBoxMats;
		for(int i=0; i<srcMats.size(); i++){
			LetterBox& _letterBox = _letterBoxs[i];
			const cv::Mat& srcMat = srcMats[i];
			_letterBox.set(srcMat.size(), targetSize, _fillColor);
			cv::Mat mat = _letterBox.apply(srcMat);

			letterBoxMats.push_back(mat);
		}

		letterBoxs=_letterBoxs;

		//转为张量
		tensor.tensor=cv::dnn::blobFromImages(letterBoxMats, _scalefactor, cv::Size(), cv::Scalar(), _swapRB, false);
		tensor.info.shape={tensor.tensor.size[0], tensor.tensor.size[1], tensor.tensor.size[2], tensor.tensor.size[3]};			

		return std::vector<Tensor>{tensor};
	}


};


NAMESPACE_DP_END