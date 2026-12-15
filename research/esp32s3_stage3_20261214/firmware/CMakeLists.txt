cmake_minimum_required(VERSION 3.22)
set(COMPONENTS main)
set(EXTRA_COMPONENT_DIRS "${CMAKE_CURRENT_LIST_DIR}/../deps/esp-dl/esp-dl"
    "${CMAKE_CURRENT_LIST_DIR}/../../esp32s3_benchmark_20261212/firmware/managed_components/espressif__esp-tflite-micro"
    "${CMAKE_CURRENT_LIST_DIR}/../../esp32s3_benchmark_20261212/firmware/managed_components/espressif__esp-nn")
include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(acousticlab_stage3)
