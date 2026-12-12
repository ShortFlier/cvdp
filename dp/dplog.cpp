#include "dplog.h"

#include <opencv2/core/types.hpp>

#include <iostream>
#include <mutex>
#include <stdexcept>

NAMESPACE_DP_BEGIN

void detail::LogFormatter<cv::Size_<int>>::append(std::ostringstream& stream, const cv::Size_<int>& value) {
    stream << '(' << value.width << ',' << value.height << ')';
}


namespace {

void consoleLog(std::ostream& stream, const char* level, const std::string& msg) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);
    stream << '[' << level << "] " << msg << std::endl;
}

void defaultDebugLogger(const std::string& msg) { consoleLog(std::cout, "debug", msg); }
void defaultInfoLogger(const std::string& msg) { consoleLog(std::cout, "info", msg); }
void defaultWarnLogger(const std::string& msg) { consoleLog(std::clog, "warn", msg); }
void defaultErrorLogger(const std::string& msg) { consoleLog(std::cerr, "error", msg); }

Logger debugLogger{defaultDebugLogger};
Logger infoLogger{defaultInfoLogger};
Logger warnLogger{defaultWarnLogger};
Logger errorLogger{defaultErrorLogger};
LogLevel logLevel = Info;

}

void setLogLevel(LogLevel level) {
    switch (level) {
    case Debug:
    case Info:
    case Warn:
    case Error:
        logLevel = level;
        return;
    }
}

LogLevel getLogLevel() { return logLevel; }

void setDebugLogger(Logger logger) { debugLogger = logger ? logger : defaultDebugLogger; }
void setInfoLogger(Logger logger) { infoLogger = logger ? logger : defaultInfoLogger; }
void setWarnLogger(Logger logger) { warnLogger = logger ? logger : defaultWarnLogger; }
void setErrorLogger(Logger logger) { errorLogger = logger ? logger : defaultErrorLogger; }

void log_debug(const std::string& msg) { if (logLevel <= Debug) debugLogger(msg); }
void log_info(const std::string& msg) { if (logLevel <= Info) infoLogger(msg); }
void log_warn(const std::string& msg) { if (logLevel <= Warn) warnLogger(msg); }
void log_error(const std::string& msg) { if (logLevel <= Error) errorLogger(msg); }

NAMESPACE_DP_END