#pragma once

#include <spdlog/spdlog.h>
#include <string>

using Log_Level = spdlog::level::level_enum;

void logInit(Log_Level level);
void spdlogDebug(const std::string& msg);
void spdlogInfo(const std::string& msg);
void spdlogWarn(const std::string& msg);
void spdlogError(const std::string& msg);
