# Common CMake setup for the YOLOV9 C++ demo (libbsnnrt 0.13).
# Links the system libbsnnrt / libbsrpc under /usr/lib and uses bsnn.h from
# /usr/include/bsnn, with a vendored fallback in this project's include/.

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenCV REQUIRED)

# Prefer the board-installed runtime (libbsnnrt.so / libbsrpc.so).
find_library(BSNN_LIB NAMES bsnnrt HINTS /usr/lib /usr/lib64 /lib NO_DEFAULT_PATH)
if(NOT BSNN_LIB)
    find_library(BSNN_LIB NAMES bsnnrt)
endif()
if(NOT BSNN_LIB)
    message(FATAL_ERROR "libbsnnrt.so not found. Install bsnnrt 0.13 into /usr/lib.")
endif()
# libbsrpc is optional: present on some rootfs (A2000U), absent on others
# (NX-7100-D032-L ships libbsnnrt 1.5.7 without it). Only link it when found.
find_library(BSRPC_LIB NAMES bsrpc HINTS /usr/lib /usr/lib64 /lib NO_DEFAULT_PATH)
if(NOT BSRPC_LIB)
    find_library(BSRPC_LIB NAMES bsrpc)
endif()
if(BSRPC_LIB)
    message(STATUS "BSRPC_LIB=${BSRPC_LIB}")
else()
    message(STATUS "BSRPC_LIB not found, linking without it")
endif()

message(STATUS "BSNN_LIB=${BSNN_LIB}")

include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    /usr/include/bsnn
    ${OpenCV_INCLUDE_DIRS}
)

# Collect sources from the src directory
aux_source_directory(${CMAKE_CURRENT_SOURCE_DIR}/src sources)

add_executable(yolov9_demo ${sources})

# fp16 keeps the half-precision conversions fast on aarch64
target_compile_options(yolov9_demo PRIVATE -O2 -march=armv8.2-a+fp16)

if(BSRPC_LIB)
    target_link_libraries(yolov9_demo ${OpenCV_LIBS} ${BSNN_LIB} ${BSRPC_LIB} pthread)
else()
    target_link_libraries(yolov9_demo ${OpenCV_LIBS} ${BSNN_LIB} pthread)
endif()
