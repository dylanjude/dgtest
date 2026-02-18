#pragma once
#include <cmath>

namespace euler {

constexpr double gamma_ = 1.4;

inline double pressure(const double* q) {
    double rho = q[0];
    double ru  = q[1];
    double rv  = q[2];
    double E   = q[3];
    return (gamma_ - 1.0) * (E - 0.5 * (ru * ru + rv * rv) / rho);
}

inline double soundSpeed(const double* q) {
    double p = pressure(q);
    return std::sqrt(gamma_ * p / q[0]);
}

inline void flux(const double* q, double* fx, double* fy) {
    double rho = q[0];
    double u   = q[1] / rho;
    double v   = q[2] / rho;
    double p   = pressure(q);
    double E   = q[3];

    fx[0] = q[1];
    fx[1] = q[1] * u + p;
    fx[2] = q[1] * v;
    fx[3] = (E + p) * u;

    fy[0] = q[2];
    fy[1] = q[2] * u;
    fy[2] = q[2] * v + p;
    fy[3] = (E + p) * v;
}

// Maximum wavespeed for CFL
inline double maxWavespeed(const double* q) {
    double rho = q[0];
    double u   = std::abs(q[1] / rho);
    double v   = std::abs(q[2] / rho);
    double a   = soundSpeed(q);
    return u + v + a;
}

} // namespace euler
