#ifndef BSNN_PROJECTS_UTILS_H
#define BSNN_PROJECTS_UTILS_H

#include <chrono>

// A single detected object, in original-image pixel coordinates.
struct ObjInfo {
    int classId;
    float score;
    float x1;
    float y1;
    float x2;
    float y2;
    float area;
};

class Timer {
public:
    Timer() : _begin(std::chrono::high_resolution_clock::now()) {}

    void reset() { _begin = std::chrono::high_resolution_clock::now(); }

    // time elapsed, default milliseconds
    template <typename Duration = std::chrono::milliseconds>
    int64_t elapsed() const {
        return std::chrono::duration_cast<Duration>(
                   std::chrono::high_resolution_clock::now() - _begin)
            .count();
    }

    int64_t elapsed_micro() const { return elapsed<std::chrono::microseconds>(); }
    int64_t elapsed_nano() const { return elapsed<std::chrono::nanoseconds>(); }
    int64_t elapsed_seconds() const { return elapsed<std::chrono::seconds>(); }

private:
    std::chrono::time_point<std::chrono::high_resolution_clock> _begin;
};

#endif
