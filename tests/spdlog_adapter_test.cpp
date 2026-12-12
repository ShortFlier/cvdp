#include "dplog.h"
#include "log.h"

#include <spdlog/pattern_formatter.h>
#include <spdlog/sinks/ostream_sink.h>

#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>

int main() {
    dp::setLogLevel(dp::Debug);
    logInit(Log_Level::debug);
    if (spdlog::default_logger()->level() != Log_Level::debug) {
        throw std::runtime_error("initial log level");
    }
    auto originalLogger = spdlog::default_logger();

    std::ostringstream output;
    auto sink = std::make_shared<spdlog::sinks::ostream_sink_mt>(output);
    auto logger = std::make_shared<spdlog::logger>("test", sink);
    logger->set_formatter(std::make_unique<spdlog::pattern_formatter>(
        "%l:%v", spdlog::pattern_time_type::local, "\n"));
    logger->set_level(spdlog::level::debug);
    spdlog::set_default_logger(logger);

    dp::setDebugLogger(spdlogDebug);
    dp::setInfoLogger(spdlogInfo);
    dp::setWarnLogger(spdlogWarn);
    dp::setErrorLogger(spdlogError);
    dp::log_debug("debug ", 42);
    dp::log_info(std::string("literal {braces}"));
    dp::log_warn("warning");
    dp::log_error("error");
    if (output.str() != "debug:debug 42\ninfo:literal {braces}\n"
                        "warning:warning\nerror:error\n") {
        throw std::runtime_error("spdlog levels or messages");
    }

    output.str("");
    output.clear();
    logger->set_level(spdlog::level::warn);
    dp::log_debug("hidden");
    dp::log_info("hidden");
    dp::log_warn("visible");
    if (output.str() != "warning:visible\n") {
        throw std::runtime_error("spdlog level filtering");
    }

    dp::setDebugLogger(nullptr);
    dp::setInfoLogger(nullptr);
    dp::setWarnLogger(nullptr);
    dp::setErrorLogger(nullptr);
    spdlog::set_default_logger(originalLogger);
}
