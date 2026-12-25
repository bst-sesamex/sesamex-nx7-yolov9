# CMake helpers

`common_setup.cmake` holds the shared build setup for the demo:

- C++17, Release by default
- OpenCV via `find_package`
- `libbsnnrt` / `libbsrpc` from `/usr/lib` (board-installed BSNN runtime 0.13)
- include paths: `src/`, `include/` (vendored `bsnn.h` fallback), `/usr/include/bsnn`
- sources are picked up from `src/` with `aux_source_directory`

The top-level `CMakeLists.txt` only declares the project and includes this file.
