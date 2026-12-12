#ifdef _WIN32
#include <windows.h>
#endif

#include "dplog.h"

#include <stdexcept>
#include <string>
#include <vector>

namespace {
std::vector<std::string> messages;
void capture(const std::string& message) { messages.push_back(message); }
}

int main() {
    dp::setLogLevel(dp::Debug);
    dp::setDebugLogger(capture);
    dp::setInfoLogger(capture);
    dp::setWarnLogger(capture);
    dp::setErrorLogger(capture);

    const std::string prefix = "values: ";
    dp::log_debug(prefix, 42, ", ", 1.5);
    dp::log_info("literal {}", 7);
    dp::log_warn("message");
    dp::log_error("error ", std::string("detail"), '!');
    dp::log_info("DP总推理", "耗时：", 4308.67, "ms");
    dp::log_debug("shape: ", std::vector<int>{1, 2, 3});
    dp::log_info("vector: ", std::vector<double>{3.14159265, 1234567.25});
    if (messages != std::vector<std::string>{
        "values: 42, 1.5", "literal {}7", "message", "error detail!",
        "DP总推理耗时：4308.67ms", "shape: (1,2,3)", "vector: (3.141593,1234567.25)"
    }) {
        throw std::runtime_error("legacy log concatenation");
    }

    dp::setLogLevel(dp::Warn);
    const std::size_t messageCount = messages.size();
    dp::log_debug("hidden ", 42);
    dp::log_info("hidden ", 42);
    dp::log_warn("visible ", 3);
    if (dp::getLogLevel() != dp::Warn || messages.size() != messageCount + 1 ||
        messages.back() != "visible 3") {
        throw std::runtime_error("legacy log level filtering");
    }
    dp::setLogLevel(dp::Debug);

    dp::setDebugLogger(nullptr);
    dp::setInfoLogger(nullptr);
    dp::setWarnLogger(nullptr);
    dp::setErrorLogger(nullptr);
}
