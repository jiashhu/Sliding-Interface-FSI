#pragma once
#include <algorithm>
#include <thread>
#ifdef __linux__
#include <sched.h>
#endif

inline unsigned int fsi_thread_capacity() {
#ifdef __linux__
    cpu_set_t mask;
    if (sched_getaffinity(0, sizeof(mask), &mask) == 0)
        return static_cast<unsigned int>(CPU_COUNT(&mask));
#endif
    return std::max(1u, std::thread::hardware_concurrency());
}
inline bool fsi_valid_thread_count(int count) {
    return count > 0 && static_cast<unsigned int>(count) <= fsi_thread_capacity();
}
