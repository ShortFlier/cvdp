#pragma once

#include <sstream>
#include <string>
#include <utility>

#include "dpcom.h"

NAMESPACE_DP_BEGIN

    enum LogLevel { Debug = 0, Info = 1, Warn = 2, Error = 3 };

    void setLogLevel(LogLevel level);
    LogLevel getLogLevel();

    typedef void (*Logger)(const std::string&);

    //非线程安全，在程序开始前调用
    void setDebugLogger(Logger logger);
    void setInfoLogger(Logger logger);
    void setWarnLogger(Logger logger);
    void setErrorLogger(Logger logger);

    void log_debug(const std::string& msg);
    void log_info(const std::string& msg);
    void log_warn(const std::string& msg);
    void log_error(const std::string& msg);

    namespace detail {
        template<typename... Args>
        std::string concatenateLogValues(const std::string& message, Args&&... args) {
            std::ostringstream stream;
            stream << message;
            using Expand = int[];
            (void)Expand{0, ((void)(stream << std::forward<Args>(args)), 0)...};
            return stream.str();
        }

        template<typename Range>
        std::string joinLogValues(const Range& values, const std::string& separator) {
            std::ostringstream stream;
            stream << '(';
            bool first = true;
            for (const auto& value : values) {
                if (!first) {
                    stream << separator;
                }
                stream << value;
                first = false;
            }
            stream << ')';
            return stream.str();
        }
    }

    template<typename First, typename... Args>
    void log_debug(const std::string& message, First&& first, Args&&... args) {
        if (getLogLevel() <= Debug) {
            log_debug(detail::concatenateLogValues(message, std::forward<First>(first), std::forward<Args>(args)...));
        }
    }

    template<typename First, typename... Args>
    void log_info(const std::string& message, First&& first, Args&&... args) {
        if (getLogLevel() <= Info) {
            log_info(detail::concatenateLogValues(message, std::forward<First>(first), std::forward<Args>(args)...));
        }
    }

    template<typename First, typename... Args>
    void log_warn(const std::string& message, First&& first, Args&&... args) {
        if (getLogLevel() <= Warn) {
            log_warn(detail::concatenateLogValues(message, std::forward<First>(first), std::forward<Args>(args)...));
        }
    }

    template<typename First, typename... Args>
    void log_error(const std::string& message, First&& first, Args&&... args) {
        if (getLogLevel() <= Error) {
            log_error(detail::concatenateLogValues(message, std::forward<First>(first), std::forward<Args>(args)...));
        }
    }

NAMESPACE_DP_END
