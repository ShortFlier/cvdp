#pragma once

#include <cstdint>
#include <iomanip>
#include <locale>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "dpcom.h"

namespace cv {
    template<typename T> class Size_;
}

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
        template<typename T, typename Enable = void>
        struct LogFormatter {
            static void append(std::ostringstream& stream, const T&) {
                stream << "#!unknown!#";
            }
        };

        template<typename T>
        struct LogFormatter<T, typename std::enable_if<std::is_integral<T>::value>::type> {
            static void append(std::ostringstream& stream, T value) {
                stream << +value;
            }
        };

        template<>
        struct LogFormatter<char> {
            static void append(std::ostringstream& stream, char value) {
                stream << value;
            }
        };

        template<typename T>
        struct LogFormatter<T, typename std::enable_if<std::is_floating_point<T>::value>::type> {
            static void append(std::ostringstream& stream, T value) {
                std::ostringstream number;
                number.imbue(std::locale::classic());
                number << std::fixed << std::setprecision(6) << value;
                std::string formatted = number.str();
                const std::string::size_type dot = formatted.find('.');
                if (dot != std::string::npos) {
                    formatted.erase(formatted.find_last_not_of('0') + 1);
                    if (formatted.back() == '.') {
                        formatted.pop_back();
                    }
                }
                stream << formatted;
            }
        };

        template<>
        struct LogFormatter<std::string> {
            static void append(std::ostringstream& stream, const std::string& value) {
                stream << value;
            }
        };

        template<>
        struct LogFormatter<const char*> {
            static void append(std::ostringstream& stream, const char* value) {
                stream << (value ? value : "(null)");
            }
        };

        template<>
        struct LogFormatter<char*> : LogFormatter<const char*> {};

        template<typename T, typename Allocator>
        struct LogFormatter<std::vector<T, Allocator>, typename std::enable_if<
            std::is_same<T, int>::value || std::is_same<T, std::int64_t>::value ||
            std::is_same<T, float>::value || std::is_same<T, double>::value>::type> {
            static void append(std::ostringstream& stream, const std::vector<T, Allocator>& values) {
                stream << '(';
                bool first = true;
                for (const auto& value : values) {
                    if (!first) {
                        stream << ',';
                    }
                    LogFormatter<T>::append(stream, value);
                    first = false;
                }
                stream << ')';
            }
        };

        template<>
        struct LogFormatter<cv::Size_<int>> {
            static void append(std::ostringstream& stream, const cv::Size_<int>& value);
        };

        template<typename T>
        void appendLogValue(std::ostringstream& stream, T&& value) {
            LogFormatter<typename std::decay<T>::type>::append(stream, std::forward<T>(value));
        }

        template<typename... Args>
        std::string concatenateLogValues(Args&&... args) {
            std::ostringstream stream;
            stream.imbue(std::locale::classic());
            using Expand = int[];
            (void)Expand{0, ((void)appendLogValue(stream, std::forward<Args>(args)), 0)...};
            return stream.str();
        }

    }

    template<typename First, typename... Args>
    void log_debug(First&& first, Args&&... args) {
        if (getLogLevel() <= Debug) {
            const std::string message = detail::concatenateLogValues(std::forward<First>(first), std::forward<Args>(args)...);
            log_debug(message);
        }
    }

    template<typename First, typename... Args>
    void log_info(First&& first, Args&&... args) {
        if (getLogLevel() <= Info) {
            const std::string message = detail::concatenateLogValues(std::forward<First>(first), std::forward<Args>(args)...);
            log_info(message);
        }
    }

    template<typename First, typename... Args>
    void log_warn(First&& first, Args&&... args) {
        if (getLogLevel() <= Warn) {
            const std::string message = detail::concatenateLogValues(std::forward<First>(first), std::forward<Args>(args)...);
            log_warn(message);
        }
    }

    template<typename First, typename... Args>
    void log_error(First&& first, Args&&... args) {
        if (getLogLevel() <= Error) {
            const std::string message = detail::concatenateLogValues(std::forward<First>(first), std::forward<Args>(args)...);
            log_error(message);
        }
    }

NAMESPACE_DP_END
