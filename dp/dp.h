#pragma once

#include <opencv2/opencv.hpp>

#include "dplog.h"
#include "result.h"


#include <chrono>

#define ELAPSED(str, exe, log_fun)                                                     \
    do {                                                                      \
        auto __start = std::chrono::high_resolution_clock::now();             \
        exe;                                                                   \
        auto __end = std::chrono::high_resolution_clock::now();               \
        auto __duration = std::chrono::duration_cast<std::chrono::microseconds>(__end - __start).count(); \
        log_fun(str, "耗时：", __duration / 1000.0, "ms"); \
    } while(0)


#define NAMESPACE_DP_BEGIN namespace dp{
#define NAMESPACE_DP_END };

NAMESPACE_DP_BEGIN

//张量名称、形状信息
struct TensorInfo{
	std::string name;
    std::vector<int64_t> shape;
};

//张量信息和实际数据
struct Tensor{
	TensorInfo info;
	cv::Mat tensor;
};



//禁止拷贝复制
class nocopy{
public:
	nocopy()=default;
	~nocopy()=default;

	nocopy(const nocopy&) = delete;
    nocopy& operator=(const nocopy&) = delete;

    nocopy(nocopy&&) = delete;
    nocopy& operator=(nocopy&&) = delete;
};


/*
	深度学习模型加载类
		load,函数loadImpl，加载模型
		get,函数getImpl，返回可用模型
		getSize,函数getSizeImpl， 返回模型输入输出尺寸
*/

template<typename _ModelLoader, typename _Model>
class ModelLoaderBase:nocopy{
private:
	ModelLoaderBase()=default;
	friend _ModelLoader;
public:
	void load(const char* path, const char* cfg = nullptr){
		static_cast<_ModelLoader*>(this)->loadImpl(path, cfg);
	}

	_Model& get(){
		return static_cast<_ModelLoader*>(this)->getImpl();
	}

	//返回模型声明的输入、输出张量大小，带-1表示动态维度，需要在图片预处理或者推理后获取
	void getSize(std::vector<TensorInfo>& inputTensorInfos, std::vector<TensorInfo>& outputTensorInfos){
		static_cast<_ModelLoader*>(this)->getSizeImpl(inputTensorInfos, outputTensorInfos);
	}
};


/*
	@图像预处理器，对原始输入图像进行预处理，返回模型所需的输入张量，返回结果解析辅助接口
	@_Preprocess，图像预处理类
	@_ParseImpl, 结果解析辅助接口，在结果解析恢复box框大小等时候使用
	@operator(),函数preprocess，图像预处理，预备输入数据，转为张量输入集
*/
template<typename _Preprocess, typename _ParseImpl>
class PreprocessBase:nocopy{
private:
	PreprocessBase()=default;
	friend _Preprocess;
public:

	using ParseImplType=_ParseImpl;

	/*
		operator()，函数preprocess，图像预处理，预备输入数据，转为张量输入集
		@src 输入图像数组
		@inputTensorInfos 模型输入张量信息
		@dynamicInputSize 为动态输入模型指定图片大小 
		@parseImpl 输出，结果解析辅助接口
	*/
	std::vector<Tensor> operator()( const std::vector<cv::Mat>& src,
									const std::vector<TensorInfo>& inputTensorInfos,
									const cv::Size& dynamicInputSize,
									ParseImplType& parseImpl ){
		return static_cast<_Preprocess*>(this)->preprocess(src, inputTensorInfos, dynamicInputSize, parseImpl);
	}

};


/*
	模型运行器
		operator()，函数run，使用模型进行推理，返回结果张量
*/
template<typename _Runner, typename _Model>
class RunnerBase:nocopy{
private:
	RunnerBase()=default;
	friend _Runner;
public:
	//使用模型进行推理，返回结果张量
	std::vector<Tensor> operator()(_Model& model, const std::vector<Tensor>& inputTensors){
		return static_cast<_Runner*>(this)->run(model, inputTensors);
	}

};


/*
	结果解析器
		operator()，函数parse，解析模型输出的结果张量，返回结果数组

*/
template<typename _Parser, typename _ParseImpl, typename _Result>
class ParserBase:nocopy{
private:
	ParserBase()=default;
	friend _Parser;
public:
	/*
		operator()，函数parse，解析模型输出的结果张量，返回结果数组
		@outputs 模型输出的结果张量
		@parseImpl 结果解析辅助接口，在结果解析恢复box框大小等时候使用
		@classNum 类别数
		@socreThreshs 分数阈值
	*/
	typename _Result operator()(const std::vector<Tensor>& outputs,
								const _ParseImpl& parseImpl,
								int classNum,
								const std::vector<float>& socreThreshs){
		return static_cast<_Parser*>(this)->parse(outputs, parseImpl, classNum, socreThreshs);
	}

};

#define DP_DEFAULT_SCORE_THRESHOLD 0.5

/*
	深度学习检测模型功能类

	@_ModelLoader 模型加载器
		参考 ModelLoaderBase 自定义，必须可以调用load，get，getSize函数



	@_Preprocess图像预处理器
		必须是可以调用的函数对象，参考 PreprocessBase


	@_Runner运行器，返回结果张量
		必须是可以调用的函数对象，参考 RunnerBase


	@_Parser解析器，，返回结果数组
		必须是可以调用的函数对象，参考 ParserBase

	@_Result结果数组类型，DetectResArray或SegmentResArray
*/
template<typename _ModelLoader,
	typename _Preprocessor,
	typename _Runner,
	typename _Parser,
	typename _Result>
class _DPBase:nocopy{
	public:
		_ModelLoader _modelLoader;
		_Preprocessor _preprocessor;
		_Runner _runner;
		_Parser _parser;

		//输入张量大小
		std::vector<TensorInfo> _inputTensorInfos;
		//输出张量大小
		std::vector<TensorInfo> _outputTensorInfos;

		//类别数
		int _classNum;
		//分数阈值
		std::vector<float> _scoreThreshs;

		//动态输入指定大小
		cv::Size _dynamicInputSize=cv::Size(0,0);

	public:
		_DPBase(){}

		//传入的分数阈值为空，设置为默认的DP_DEFAULT_SCORE_THRESHOLD
		//传入的分数阈值数量不足classNum，使用默认值补全
		_DPBase(int classNum, const std::vector<float>& threshs = std::vector<float>()){
				setClassNum(classNum);
				setScoreThreshs(threshs);
		}

		void setClassNum(int classNum) {
			_classNum = classNum;

			log_info("DP类别数：", _classNum);
		}

		void setScoreThreshs(const std::vector<float>& threshs) {
			_scoreThreshs.clear();
			_scoreThreshs = threshs;
			int needThresh = _classNum - static_cast<int>(_scoreThreshs.size());
			for (int i = 0; i < needThresh; ++i) {
				_scoreThreshs.push_back(DP_DEFAULT_SCORE_THRESHOLD);
			}

			log_debug("DP分数阈值：", detail::joinLogValues(_scoreThreshs, ","));
		}

		//为动态输入指定输入大小
		void setDynamicInputSize(const cv::Size& size){
			_dynamicInputSize=size;

			log_info("指定动态输入宽高：( ", _dynamicInputSize.width, " , ", _dynamicInputSize.height, " )");
		}

		//加载模型
		void loadModel(const char* path, const char* cfg=nullptr) {

			log_info("DP加载模型: ", path);

			_modelLoader.load(path, cfg);

			//获取模型输入、输出信息
			_modelLoader.getSize(_inputTensorInfos, _outputTensorInfos);

			
			log_info("模型输入数：", _inputTensorInfos.size(), ": ");
			for (size_t i = 0; i < _inputTensorInfos.size(); ++i) {
				log_info("输入", i, "，", _inputTensorInfos[i].name, ": ", detail::joinLogValues(_inputTensorInfos[i].shape, ","));
			}
			
			log_info("模型输出数：", _outputTensorInfos.size(), ": ");
			for (size_t i = 0; i < _outputTensorInfos.size(); ++i) {
				log_info("输出", i, "，", _outputTensorInfos[i].name, ": ", detail::joinLogValues(_outputTensorInfos[i].shape, ","));
			}
		}

		//推理，获取结果
		_Result run(const std::vector<cv::Mat>& srcMats) {
			_Result res;

			ELAPSED("DP总推理",

				//图像预处理
				log_info("DP图像预处理");
				typename _Preprocessor::ParseImplType parseImpl;
				std::vector<Tensor> inputDatas;
				ELAPSED("DP图像预处理", inputDatas = _preprocessor(srcMats, _inputTensorInfos, _dynamicInputSize, parseImpl), log_debug);

				for (size_t i = 0; i < inputDatas.size(); ++i) {
					log_debug("DP图像预处理, 输入张量", i, "，", inputDatas[i].info.name, ": ", detail::joinLogValues(inputDatas[i].info.shape, ","));
				}

				//运行
				log_info("DP模型推理");
				std::vector<Tensor> resTensor;
				ELAPSED("DP模型推理", resTensor = _runner(_modelLoader.get(), inputDatas), log_debug);

				for (size_t i = 0; i < resTensor.size(); ++i) {
					log_debug("DP模型推理, 输出张量", i, "，", resTensor[i].info.name, ": ", detail::joinLogValues(resTensor[i].info.shape, ","));
				}

				//解析结果
				log_info("DP解析结果");
				ELAPSED("DP解析结果", res = _parser(resTensor, parseImpl, _classNum, _scoreThreshs), log_debug);
			, log_info);

			return res;
		}
};

template<typename _ModelLoader,
	typename _Preprocessor,
	typename _Runner,
	typename _Parser>
using DPDetector = _DPBase<_ModelLoader, _Preprocessor, _Runner, _Parser, DetectResArray>;

template<typename _ModelLoader,
	typename _Preprocessor,
	typename _Runner,
	typename _Parser>
using DPOBBDetector = _DPBase<_ModelLoader, _Preprocessor, _Runner, _Parser, OBBResArray>;

template<typename _ModelLoader,
	typename _Preprocessor,
	typename _Runner,
	typename _Parser>
using DPSegmentor = _DPBase<_ModelLoader, _Preprocessor, _Runner, _Parser, SegmentResArray>;

NAMESPACE_DP_END