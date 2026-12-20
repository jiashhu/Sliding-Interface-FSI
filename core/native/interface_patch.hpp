#pragma once
#include <cstdint>

void fsi_integrate_patch(
    std::int64_t first, std::int64_t last,
    const double* points, const double* weights,
    const std::int64_t* inner, const std::int64_t* outer,
    const double* ci, const double* co,
    const std::int64_t* vi, const std::int64_t* vo,
    const std::int64_t* pi, const std::int64_t* po,
    const double* velocity, const double* center,
    double radius, double viscosity, double penalty_over_h,
    double* matrix, std::int64_t* indices,
    const double* normals=nullptr, double velocity_skew_sign=1,bool curved=false);
