#include "log.h"
#include <spdlog/sinks/stdout_color_sinks.h>

void logInit(Log_Level level) {
    auto console_sink = std::make_shared<spdlog::sinks::stdout_color_sink_mt>();
    auto logger = std::make_shared<spdlog::logger>("console", console_sink);
    // 设置格式：[2026-05-08 14:30:25.123 INFO 12345]
    logger->set_pattern("[%Y-%m-%d %H:%M:%S.%e %^%l%$ %t] %v");
    logger->set_level(level);
    spdlog::set_default_logger(logger);
}

void spdlogDebug(const std::string& msg) { spdlog::debug("{}", msg); }
void spdlogInfo(const std::string& msg) { spdlog::info("{}", msg); }
void spdlogWarn(const std::string& msg) { spdlog::warn("{}", msg); }
void spdlogError(const std::string& msg) { spdlog::error("{}", msg); }