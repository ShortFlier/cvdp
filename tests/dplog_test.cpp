#include "dplog.h"

#include <opencv2/core/types.hpp>

#include <cstdint>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

struct ThrowOnStream {};
struct Unstreamable {};

std::ostream& operator<<(std::ostream&, const ThrowOnStream&) {
    throw std::runtime_error("filtered log was concatenated");
}

namespace {

std::vector<std::string> messages;

void debugLogger(const std::string& msg) { messages.push_back("debug:" + msg); }
void infoLogger(const std::string& msg) { messages.push_back("info:" + msg); }
void warnLogger(const std::string& msg) { messages.push_back("warn:" + msg); }
void errorLogger(const std::string& msg) { messages.push_back("error:" + msg); }
void reentrantInfoLogger(const std::string& msg) {
    messages.push_back("reentrant:" + msg);
    dp::log_warn("nested");
}

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

}

int main() {
    require(dp::getLogLevel() == dp::Info, "default log level");
    dp::setLogLevel(dp::Debug);
    std::ostringstream console;
    std::ostringstream warnings;
    std::ostringstream errors;
    auto* originalOut = std::cout.rdbuf(console.rdbuf());
    auto* originalLog = std::clog.rdbuf(warnings.rdbuf());
    auto* originalErr = std::cerr.rdbuf(errors.rdbuf());
    dp::log_debug("debug message");
    dp::log_info("info message");
    dp::log_warn("warn message");
    dp::log_error("error message");
    std::cout.rdbuf(originalOut);
    std::clog.rdbuf(originalLog);
    std::cerr.rdbuf(originalErr);
    require(console.str() == "[debug] debug message\n[info] info message\n", "default stdout");
    require(warnings.str() == "[warn] warn message\n", "default clog");
    require(errors.str() == "[error] error message\n", "default stderr");

    dp::setDebugLogger(debugLogger);
    dp::setInfoLogger(infoLogger);
    dp::setWarnLogger(warnLogger);
    dp::setErrorLogger(errorLogger);
    dp::log_debug("value ", 42);
    dp::log_info("name ", "test", " (", 1.25, ")");
    dp::log_warn(std::string("literal {braces}"));
    dp::log_error("failure");
    require(messages == std::vector<std::string>{
        "debug:value 42", "info:name test (1.25)",
        "warn:literal {braces}", "error:failure"
    }, "custom output or concatenation");

    messages.clear();
    const char* text = "text";
    char mutableText[] = "mutable";
    const char* nullText = nullptr;
    dp::log_debug("strings:", std::string("abc"), ",", text, ",", mutableText, ",", nullText);
    dp::log_info(std::vector<int>{1, -2}, " ", std::vector<std::int64_t>{1234567890123LL});
    dp::log_warn(std::vector<float>{1.25f, -0.5f}, " ",
                 std::vector<double>{3.14159265, 1234567.25, 0.0000004}, " ",
                 std::vector<int>{});
    dp::log_error(cv::Size(640, 480), " ", 12.3456789, " ", 1000000.25);
    dp::log_info(Unstreamable{}, " ", ThrowOnStream{}, " ", std::vector<std::string>{"x"});
    dp::log_warn("flags:", std::fixed, std::setprecision(3), " ", 3.14159265, " ", char16_t(65));
    require(messages == std::vector<std::string>{
        "debug:strings:abc,text,mutable,(null)",
        "info:(1,-2) (1234567890123)",
        "warn:(1.25,-0.5) (3.141593,1234567.25,0) ()",
        "error:(640,480) 12.345679 1000000.25",
        "info:#!unknown!# #!unknown!# #!unknown!#",
        "warn:flags:#!unknown!##!unknown!# 3.141593 65"
    }, "typed log formatting");

    messages.clear();
    dp::log_debug("DP模型推理, 输出张量", 0, "，", "output", ": ",
                  std::vector<int>{1, 2, 3});
    require(messages == std::vector<std::string>{"debug:DP模型推理, 输出张量0，output: (1,2,3)"},
            "tensor log concatenation");

    const std::vector<dp::LogLevel> levels{dp::Debug, dp::Info, dp::Warn, dp::Error};
    const std::vector<std::vector<std::string>> expected{
        {"debug:plain", "debug:value 1", "info:plain", "info:value 2",
         "warn:plain", "warn:value 3", "error:plain", "error:value 4"},
        {"info:plain", "info:value 2", "warn:plain", "warn:value 3", "error:plain", "error:value 4"},
        {"warn:plain", "warn:value 3", "error:plain", "error:value 4"},
        {"error:plain", "error:value 4"}
    };
    for (std::size_t i = 0; i < levels.size(); ++i) {
        dp::setLogLevel(levels[i]);
        require(dp::getLogLevel() == levels[i], "get configured log level");
        messages.clear();
        dp::log_debug("plain");
        dp::log_debug("value ", 1);
        dp::log_info("plain");
        dp::log_info("value ", 2);
        dp::log_warn("plain");
        dp::log_warn("value ", 3);
        dp::log_error("plain");
        dp::log_error("value ", 4);
        require(messages == expected[i], "log level filtering");
    }
    dp::setLogLevel(dp::Warn);
    dp::log_debug("filtered ", ThrowOnStream{});
    dp::log_info("filtered ", ThrowOnStream{});
    dp::setLogLevel(dp::Debug);

    warnings.str("");
    warnings.clear();
    originalLog = std::clog.rdbuf(warnings.rdbuf());
    dp::setWarnLogger(nullptr);
    dp::setInfoLogger(reentrantInfoLogger);
    dp::log_info("outer");
    std::clog.rdbuf(originalLog);
    require(messages.back() == "reentrant:outer" && warnings.str() == "[warn] nested\n",
            "custom logger must be callable without a logging lock");

    dp::setDebugLogger(nullptr);
    dp::setInfoLogger(nullptr);
    dp::setWarnLogger(nullptr);
    dp::setErrorLogger(nullptr);
    console.str("");
    console.clear();
    warnings.str("");
    warnings.clear();
    errors.str("");
    errors.clear();
    originalOut = std::cout.rdbuf(console.rdbuf());
    originalLog = std::clog.rdbuf(warnings.rdbuf());
    originalErr = std::cerr.rdbuf(errors.rdbuf());
    dp::log_debug("restored");
    dp::log_info("restored");
    dp::log_warn("restored");
    dp::log_error("restored");
    std::cout.rdbuf(originalOut);
    std::clog.rdbuf(originalLog);
    std::cerr.rdbuf(originalErr);
    require(console.str() == "[debug] restored\n[info] restored\n", "reset stdout");
    require(warnings.str() == "[warn] restored\n", "reset clog");
    require(errors.str() == "[error] restored\n", "reset stderr");
}
