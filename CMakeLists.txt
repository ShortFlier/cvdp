cmake_minimum_required(VERSION 3.12)

project("dpdetect")

include(CTest)

enable_language(CXX)

# 如果支持，请为 MSVC 编译器启用热重载。
if (POLICY CMP0141)
  cmake_policy(SET CMP0141 NEW)
  set(CMAKE_MSVC_DEBUG_INFORMATION_FORMAT "$<IF:$<AND:$<C_COMPILER_ID:MSVC>,$<CXX_COMPILER_ID:MSVC>>,$<$<CONFIG:Debug,RelWithDebInfo>:EditAndContinue>,$<$<CONFIG:Debug,RelWithDebInfo>:ProgramDatabase>>")
endif()


add_compile_options("$<$<CXX_COMPILER_ID:MSVC>:/utf-8>")

#opencv4.8 msvc版本
include_directories("D:\\gw\\opencv\\opencv\\build\\include")
link_directories("D:\\gw\\opencv\\opencv\\build\\x64\\vc16\\lib")
set(OPENCV_WORLD_LIB
    $<$<CONFIG:Debug>:opencv_world480d.lib>
    $<$<NOT:$<CONFIG:Debug>>:opencv_world480.lib>
)

# onnxruntime c++ CPU
# set(ONNX_DLL_DIR "D:/gw/clib/onnxruntime-win-x64-gpu-1.24.1/lib")
# include_directories("D:\\gw\\clib\\onnxruntime-win-x64-gpu-1.24.1\\include")
# link_directories(${ONNX_DLL_DIR})

# # onnxruntime c++ GPU
set(ONNX_DLL_DIR "D:/gw/clib/onnxruntime-win-x64-gpu-1.18.0/lib")
include_directories("D:/gw/clib/onnxruntime-win-x64-gpu-1.18.0/include")
link_directories(${ONNX_DLL_DIR})

project("dpdetect")
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_subdirectory(dp)

option(BUILD_DEMO "Build the spdlog-based demo" ON)
if(BUILD_DEMO)
    find_package(spdlog CONFIG REQUIRED
        HINTS "D:\\gw\\clib\\spdlog\\spdlog-1.15.1\\bulid\\install\\lib\\cmake\\spdlog")
    add_subdirectory(log)

    add_executable(dpdetect demo.cpp)
    target_link_libraries(dpdetect PRIVATE
        dp
        log
        ${OPENCV_WORLD_LIB}
        onnxruntime.lib
        onnxruntime_providers_shared.lib
    )

    # 拷贝dll到exe文件目录
    add_custom_command(TARGET dpdetect POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${ONNX_DLL_DIR}/onnxruntime.dll"
            "$<TARGET_FILE_DIR:dpdetect>/"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${ONNX_DLL_DIR}/onnxruntime_providers_shared.dll"
            "$<TARGET_FILE_DIR:dpdetect>/"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${ONNX_DLL_DIR}/onnxruntime_providers_cuda.dll"
            "$<TARGET_FILE_DIR:dpdetect>/"
        COMMENT "Copying ONNX Runtime DLLs to output directory..."
    )
endif()

if(BUILD_TESTING)
    if(BUILD_DEMO)
        add_executable(spdlog_adapter_test tests/spdlog_adapter_test.cpp)
        target_link_libraries(spdlog_adapter_test PRIVATE dp log)
        add_test(NAME spdlog_adapter_test COMMAND spdlog_adapter_test)
    endif()

    add_executable(dplog_test tests/dplog_test.cpp)
    target_link_libraries(dplog_test PRIVATE dp)
    add_test(NAME dplog_test COMMAND dplog_test)

    foreach(standard 11 14 17)
        add_executable(dplog_cpp${standard}_test tests/dplog_legacy_test.cpp dp/dplog.cpp)
        target_include_directories(dplog_cpp${standard}_test PRIVATE ${CMAKE_SOURCE_DIR}/dp)
        set_target_properties(dplog_cpp${standard}_test PROPERTIES
            CXX_STANDARD ${standard} CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
        add_test(NAME dplog_cpp${standard}_test COMMAND dplog_cpp${standard}_test)
    endforeach()

    add_executable(dplog_cpp20_test tests/dplog_test.cpp dp/dplog.cpp)
    target_include_directories(dplog_cpp20_test PRIVATE ${CMAKE_SOURCE_DIR}/dp)
    set_target_properties(dplog_cpp20_test PROPERTIES
        CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
    add_test(NAME dplog_cpp20_test COMMAND dplog_cpp20_test)

    add_executable(result_array_test tests/result_array_test.cpp)
    target_link_libraries(result_array_test PRIVATE dp ${OPENCV_WORLD_LIB} onnxruntime.lib)
    add_test(NAME result_array_test COMMAND result_array_test)

    add_executable(yolov8_public_test tests/yolov8_public_test.cpp)
    target_link_libraries(yolov8_public_test PRIVATE dp ${OPENCV_WORLD_LIB} onnxruntime.lib)
    add_custom_command(TARGET yolov8_public_test POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${ONNX_DLL_DIR}/onnxruntime.dll"
            "$<TARGET_FILE_DIR:yolov8_public_test>/"
    )
    add_test(NAME yolov8_public_test COMMAND yolov8_public_test)

    add_executable(yolov8_segment_concurrency_test tests/yolov8_segment_concurrency_test.cpp)
    target_link_libraries(yolov8_segment_concurrency_test PRIVATE dp ${OPENCV_WORLD_LIB} onnxruntime.lib)
    add_custom_command(TARGET yolov8_segment_concurrency_test POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${ONNX_DLL_DIR}/onnxruntime.dll"
            "$<TARGET_FILE_DIR:yolov8_segment_concurrency_test>/"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${ONNX_DLL_DIR}/onnxruntime_providers_shared.dll"
            "$<TARGET_FILE_DIR:yolov8_segment_concurrency_test>/"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${ONNX_DLL_DIR}/onnxruntime_providers_cuda.dll"
            "$<TARGET_FILE_DIR:yolov8_segment_concurrency_test>/"
    )
endif()
