#include "yolov8.h"
#include "yolov8parser.h"
#include "onnx.h"

#include "dplog.h"
#include "log.h"

#include <windows.h>
#include <iomanip>
#include <random>
#include <algorithm>
#include <numeric>
#include <sstream>

using namespace dp;

cv::Scalar_<uchar> randomColor(int seed) {
    // 使用 classId 作为种子，同类颜色一致
    // std::mt19937 rng(seed * 1000);  // 乘以一个常数让相邻 classId 颜色差异更大
    // std::uniform_int_distribution<int> dist(0, 255);
    // return cv::Scalar(cv::saturate_cast<uchar>(dist(rng)), cv::saturate_cast<uchar>(dist(rng)), cv::saturate_cast<uchar>(dist(rng)));

	cv::Scalar rgb[]={cv::Scalar(0, 0, 255), cv::Scalar(0, 255, 0), cv::Scalar(255, 0, 0)};
	return rgb[seed%3];
}


/// 绘制检测结果
void showDetectRes(const std::vector<cv::Mat>& img, const DetectResArray& resArr) {

	log_info("detect result batch: ", resArr.size());
	for(int i=0; i<img.size(); ++i){
		std::string windowName = "det_batch_" + std::to_string(i);
		
		cv::Mat resImg = img[i].clone();

		auto& res = resArr.batchAt(i);
		//每个类别
		for(int j=0; j<res.size(); ++j) {
			auto color = randomColor(j);

			const auto& classRes = res.classAt(j);
			for(const auto& detection : classRes) {
				cv::rectangle(resImg, detection.box, color, 2);
			}

		}

		cv::namedWindow(windowName, cv::WINDOW_NORMAL);
		cv::imshow(windowName, resImg);
	}
}

/// 绘制旋转框检测结果
void showObbDetectRes(const std::vector<cv::Mat>& img, const OBBResArray& resArr) {
	log_info("obb detect result batch: ", resArr.size());
	for (int i = 0; i < img.size(); ++i) {
		std::string windowName = "obb_batch_" + std::to_string(i);
		cv::Mat resImg = img[i].clone();

		const auto& res = resArr.batchAt(i);
		for (int j = 0; j < res.size(); ++j) {
			auto color = randomColor(j);
			for (const auto& detection : res.classAt(j)) {
				cv::Point2f vertices[4];
				detection.box.points(vertices);
				for (int k = 0; k < 4; ++k) {
					cv::line(resImg, vertices[k], vertices[(k + 1) % 4], color, 2);
				}
			}
		}

		cv::namedWindow(windowName, cv::WINDOW_NORMAL);
		cv::imshow(windowName, resImg);
	}
}

/// 绘制分割结果
void showSegmentRes(const std::vector<cv::Mat>& img, const SegmentResArray& resArr) {

	for(int i=0; i<img.size(); ++i){
		std::string windowName = "seg_batch_" + std::to_string(i);
		
		cv::Mat resImg = img[i].clone();

		auto& res = resArr.batchAt(i);
		//每个类别
		for(int j=0; j<res.size(); ++j) {
			auto color = randomColor(j);

			const auto& classRes = res.classAt(j);
			for(const auto& detection : classRes) {
				const cv::Mat& mask = detection.mask;
				int roff=detection.box.y;
				int coff=detection.box.x;
				for(int r=0; r<mask.rows; ++r) {
					for(int c=0; c<mask.cols; ++c) {
						if(mask.at<uchar>(r, c) > (0.6*255)) {
							cv::Vec3b& v = resImg.at<cv::Vec3b>(r+roff, c+coff);
							v = cv::Vec3b(v[0] | color[0], v[1] | color[1], v[2] | color[2]);
						}
					}
				}
				cv::rectangle(resImg, detection.box, color, 2);
			}

		}

		cv::namedWindow(windowName, cv::WINDOW_NORMAL);
		cv::imshow(windowName, resImg);
	}
}


//耗时检测
template<typename Dp>
void elapsedTime(Dp& dp, const std::vector<cv::Mat>& imgs, int iterations) {
	std::vector<int> mses;
	for(int i=0; i<iterations; ++i){
		auto start = std::chrono::high_resolution_clock::now();
		dp.run(imgs);
		auto end = std::chrono::high_resolution_clock::now();
		int elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
		mses.push_back(elapsed);
	}
	int max, min, avg;
	max = *std::max_element(mses.begin(), mses.end());
	min = *std::min_element(mses.begin(), mses.end());
	avg = std::accumulate(mses.begin(), mses.end(), 0) / mses.size();
	log_debug("Elapsed times (ms): ", dp::detail::joinLogValues(mses, ", "));
	log_info("Elapsed time: max = ", max, " ms, min = ", min, " ms, avg = ", avg, " ms");
}

//const char* imgPath="test/wtest.png";
const char* imgPath="test/test.jpg";

const char* detectModelPath="model/detect.onnx";
const int detectClassNum=1;

//const char* detectModelPath="model/wdetect4cls.onnx";
// const char* detectModelPath="model/wdetect4cls1c.onnx";
// const int detectClassNum=4;

const char* segmentModelPath="model/segment.onnx";
//const char* segmentModelPath="model/dynseg.onnx";
const int segmentClassNum=2;



void testDetectorCPU() {
	const char* modelPath = detectModelPath;

	Yolov8OnnxDetector detector(detectClassNum, std::vector<float>({ 0.25f }));
	detector.setIouThreshold(std::vector<float>(detectClassNum, 0.4));
	//设置为使用CPU推理
	detector.setDeviceType(DeviceType::CPU);
	//detector.setCPUParams(2, 0);

	detector.loadModel(modelPath);
	
	cv::Mat img = cv::imread(imgPath, cv::IMREAD_COLOR);
	auto resArr = detector.run(std::vector<cv::Mat>({img}));

	showDetectRes(std::vector<cv::Mat>({img}), resArr);

	//elapsedTime(detector, std::vector<cv::Mat>({img}), 10);
}

void testSegmenterCPU() {
	const char* modelPath = segmentModelPath;
	Yolov8OnnxSegmenter segmenter(segmentClassNum);
	segmenter.setIouThreshold(std::vector<float>(segmentClassNum, 0.4));
	//设置为使用CPU推理
	segmenter.setDeviceType(DeviceType::CPU);

	segmenter.setDynamicInputSize(cv::Size(640, 640)); 

	//segmenter.setCPUParams(2,0);

	segmenter.loadModel(modelPath);
	cv::Mat img = cv::imread(imgPath, cv::IMREAD_COLOR);

	auto resArr = segmenter.run(std::vector<cv::Mat>({img}));

	showSegmentRes(std::vector<cv::Mat>({img}), resArr);

	
}

void testDetectorCUDA() {
	
	const char* modelPath = detectModelPath;

	Yolov8OnnxDetector detector(detectClassNum, std::vector<float>({ 0.25f }));
	detector.setIouThreshold(std::vector<float>(detectClassNum, 0.4));
	detector.loadModel(modelPath);
		cv::Mat img = cv::imread(imgPath, cv::IMREAD_COLOR);

		//运行1次预热
		auto resArr = detector.run(std::vector<cv::Mat>({img}));

		resArr = detector.run(std::vector<cv::Mat>({img}));
		showDetectRes(std::vector<cv::Mat>({img}), resArr);
}

void testSegmenterCUDA() {
	
	const char* modelPath = segmentModelPath;
	Yolov8OnnxSegmenter segmenter(segmentClassNum, std::vector<float>({ 0.5f, 0.5f }));
	
	segmenter.setIouThreshold(std::vector<float>(segmentClassNum, 0.4));

	segmenter.loadModel(modelPath);
	cv::Mat img = cv::imread(imgPath, cv::IMREAD_COLOR);

	
	//预热一次
	segmenter.run(std::vector<cv::Mat>({img}));

	auto resArr = segmenter.run(std::vector<cv::Mat>({img}));

	showSegmentRes(std::vector<cv::Mat>({img}), resArr);
}


void testSegmenterOpenVINO() {
	
	const char* modelPath = segmentModelPath;
	Yolov8OnnxSegmenter segmenter(segmentClassNum, std::vector<float>({ 0.5f, 0.5f }));
	
	segmenter.setIouThreshold(std::vector<float>(segmentClassNum, 0.4));
	segmenter.setDeviceType(DeviceType::OpenVINO_CPU);
	segmenter.setOpenVINOCPUParams(0, 1);

	segmenter.loadModel(modelPath);
	cv::Mat img = cv::imread(imgPath, cv::IMREAD_COLOR);

	
	//预热一次
	segmenter.run(std::vector<cv::Mat>({img}));
	log_info("预热完成");

	auto resArr = segmenter.run(std::vector<cv::Mat>({img}));
	showSegmentRes(std::vector<cv::Mat>({img}), resArr);

}

//对比单输入与动态输入运行速度
void compareDynAndSta(){
	const char* imgDir="test/imgs";

	const char* dynModel="model/dynseg.onnx";
	const char* staModel="model/segment.onnx";

	const int classNum = 2;
	const int warmupRuns = 1;
	const int measureRuns = 5;

	//获取所有图片
	std::vector<cv::Mat> imgs;
	std::vector<cv::String> imagePaths;
	cv::glob(std::string(imgDir) + "/*", imagePaths, false);
	for (const auto& imagePath : imagePaths) {
		cv::Mat image = cv::imread(imagePath, cv::IMREAD_COLOR);
		if (image.empty()) {
			log_warn("无法读取图片，跳过：", imagePath);
			continue;
		}
		imgs.push_back(std::move(image));
	}

	if (imgs.empty()) {
		log_error("目录中没有可用于对比的图片：", imgDir);
		return;
	}

	//初始化模型
	Yolov8OnnxSegmenter staticSegmenter(classNum);
	Yolov8OnnxSegmenter dynamicSegmenter(classNum);

	staticSegmenter.setIouThreshold(std::vector<float>(classNum, 0.4));
	dynamicSegmenter.setIouThreshold(std::vector<float>(classNum, 0.4));

	dynamicSegmenter.setDynamicInputSize(cv::Size(640, 640));

	staticSegmenter.loadModel(staModel);
	dynamicSegmenter.loadModel(dynModel);

	//预热，避免把首次运行的初始化开销计入结果
	for (int i = 0; i < warmupRuns; ++i) {
		for (const auto& image : imgs) {
			staticSegmenter.run(std::vector<cv::Mat>{image});
		}
		dynamicSegmenter.run(imgs);
	}

	const auto measure = [&imgs, measureRuns](auto& segmenter, bool batchInput) {
		const auto start = std::chrono::steady_clock::now();
		for (int run = 0; run < measureRuns; ++run) {
			if (batchInput) {
				segmenter.run(imgs);
			} else {
				for (const auto& image : imgs) {
					segmenter.run(std::vector<cv::Mat>{image});
				}
			}
		}
		const auto end = std::chrono::steady_clock::now();
		return std::chrono::duration<double, std::milli>(end - start).count();
	};

	const double staticElapsedMs = measure(staticSegmenter, false);
	const double dynamicElapsedMs = measure(dynamicSegmenter, true);
	const double staticAverageMs = staticElapsedMs / measureRuns;
	const double dynamicAverageMs = dynamicElapsedMs / measureRuns;

	//打印时间对比
	const auto formatTime = [](double value, int precision) {
		std::ostringstream stream;
		stream << std::fixed << std::setprecision(precision) << value;
		return stream.str();
	};
	log_info("图片数量：", imgs.size(), "，测量次数：", measureRuns);
	log_info("静态模型单张输入：总耗时 ", formatTime(staticElapsedMs, 3),
		" ms，平均每批 ", formatTime(staticAverageMs, 3), " ms");
	log_info("动态模型批量输入：总耗时 ", formatTime(dynamicElapsedMs, 3),
		" ms，平均每批 ", formatTime(dynamicAverageMs, 3), " ms");
	if (dynamicElapsedMs > 0.0) {
		log_info("动态批量相对静态逐张加速：",
			formatTime(staticElapsedMs / dynamicElapsedMs, 2), "x");
	}
}


void test(){
	const char* modelPath=R"(test\mdi\model\best.onnx)";
	const char* imgPath=R"(test\mdi\testimg\20261108_074042_601_004.png)";
	const int classNum=12;
	cv::Size size(640, 640);

	cv::Mat mat=cv::imread(imgPath, cv::IMREAD_COLOR);

	using Preprocessor = LetterBoxPreprocessor;
	using Parser = Yolov8SegmentLetterBoxResultParser<LetterBoxParseImpl>;
	DPSegmentor<OnnxLoader, Preprocessor, OnnxRunner, Parser> segmenter(classNum);
	segmenter._modelLoader.setDeviceType(OnnxLoader::CPU);
	segmenter.setDynamicInputSize(size);
	segmenter.loadModel(modelPath);

	typename decltype(segmenter._preprocessor)::ParseImplType parseImpl;

	auto __start = std::chrono::high_resolution_clock::now();
	std::vector<Tensor> inputDatas = segmenter._preprocessor({mat}, segmenter._inputTensorInfos, size, parseImpl);
	auto __end = std::chrono::high_resolution_clock::now();
	auto __duration = std::chrono::duration_cast<std::chrono::microseconds>(__end - __start).count();
    log_info("单独预处理耗时：", __duration / 1000.0, "ms");

	segmenter.run({mat});
}

void testOBB(){
	const char* modelPath=R"(model\obb1.onnx)";
	const int classNum=1;
	const char* imgPath=R"(test/obbimg.jpg)";

	Yolov8OnnxOBBDetector obbD(classNum, {0.4});
	obbD.setDeviceType(DeviceType::CPU);
	obbD.loadModel(modelPath);
	
	cv::Mat src=cv::imread(imgPath);
	auto res=obbD.run({src});

	showObbDetectRes({src}, res);
}


void testSlice(){
	const char* imgPath="test/t4x4.jpg";	//2448*2048
	const char* modelPath="model/dynseg.onnx";
	const int classNum=2;

	cv::Size srcSize(2448, 2048);
	cv::Size sliceSize(1600, 1600);
	constexpr int dx=2448-1600;
	constexpr int dy=2048-1600;

	cv::Mat srcMat=cv::imread(imgPath);
	if(srcMat.size()!=srcSize){
		log_error("图片尺寸与预设尺寸不符");
		return;
	}

	Yolov8OnnxSegmenter segmenter(classNum);
	segmenter.setDynamicInputSize(cv::Size(640, 640));
	segmenter.loadModel(modelPath);

	std::vector<cv::Mat> mats;
	mats.push_back(srcMat(cv::Rect(cv::Point(0,0), sliceSize)).clone());
	mats.push_back(srcMat(cv::Rect(cv::Point(0,dy), sliceSize)).clone());
	mats.push_back(srcMat(cv::Rect(cv::Point(dx,0), sliceSize)).clone());
	mats.push_back(srcMat(cv::Rect(cv::Point(dx,dy), sliceSize)).clone());

	auto res=segmenter.run(mats);

	showSegmentRes(mats, res);
}

void testdiff(){
	const char* imgPath="testdiff/20261202_093410_457_006.png";
	
	const char* modelPath="testdiff/best.onnx";
	const int cNum=12;

	Yolov8OnnxNmmSegmenter ser(cNum);
	//Yolov8OnnxSegmenter ser(cNum);
	ser.setDynamicInputSize(cv::Size(640,640));
	ser.setDeviceType(dp::DeviceType::CPU);
	ser.setIouThreshold(std::vector<float>(cNum,0.2));
	ser.loadModel(modelPath);

	cv::Mat mat=cv::imread(imgPath);

	auto res=ser.run({mat});

	showSegmentRes({mat}, res);
}

int main()
{
	SetConsoleOutputCP(CP_UTF8);

	logInit(Log_Level::debug);

	dp::setLogLevel(dp::Debug);
	dp::setDebugLogger(spdlogDebug);
	dp::setInfoLogger(spdlogInfo);
	dp::setWarnLogger(spdlogWarn);
	dp::setErrorLogger(spdlogError);

	//test();

	// testDetectorCPU();
	// testSegmenterCPU();
	// testDetectorCUDA();
	// testSegmenterCUDA();
	// testSegmenterOpenVINO();
	// testOBB();

	// compareDynAndSta();

	// testSlice();

	// testdiff();

	log_info("程序结束....");
	cv::waitKey();

	return 0;
}