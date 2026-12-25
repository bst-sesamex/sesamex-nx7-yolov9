cmake_minimum_required(VERSION 3.14)
project(yolov9_demo CXX)

# Common setup (OpenCV / libbsnnrt / sources) lives in tools/cmake.
include("${CMAKE_CURRENT_SOURCE_DIR}/tools/cmake/common_setup.cmake")
