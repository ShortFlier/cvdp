
add_compile_options("$<$<CXX_COMPILER_ID:MSVC>:/utf-8>")

add_library(dp STATIC
    dp.h
    result.h
    policy.h
    letterbox.h
    dputility.h     dputility.cpp
    yolov8.h        yolov8.cpp
    yolov8parser.h
    onnx.h  onnx.cpp
    dplog.h     dplog.cpp
    dpcom.h
)

target_include_directories(dp PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})