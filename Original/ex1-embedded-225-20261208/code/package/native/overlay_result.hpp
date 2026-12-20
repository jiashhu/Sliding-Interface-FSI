#pragma once
#include <array>
#include <cstdint>
#include <vector>

namespace fsi_overlay {
using I = std::int64_t;
using V = std::array<double, 3>;
struct FaceResult {
    std::vector<V> points;
    std::vector<double> weights;
    std::vector<I> outer,ends;
};
struct Result {std::vector<FaceResult> faces;I points=0,patches=0;};
}
