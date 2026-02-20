#pragma once
#include <cmath>

namespace euler {

constexpr double gamma_ = 1.4;
constexpr int NVAR = 5;

// Variable layout: q[0]=rho, q[1]=rho*u, q[2]=rho*v, q[3]=rho*w, q[4]=E

inline double pressure(const double* q) {
    double rho = q[0];
    double ru  = q[1];
    double rv  = q[2];
    double rw  = q[3];
    double E   = q[4];
    return (gamma_ - 1.0) * (E - 0.5 * (ru * ru + rv * rv + rw * rw) / rho);
}

inline double soundSpeed(const double* q) {
    double p = pressure(q);
    return std::sqrt(gamma_ * p / q[0]);
}

inline void flux(const double* q, double* fx, double* fy, double* fz) {
    double rho = q[0];
    double u   = q[1] / rho;
    double v   = q[2] / rho;
    double w   = q[3] / rho;
    double p   = pressure(q);
    double E   = q[4];

    fx[0] = q[1];
    fx[1] = q[1] * u + p;
    fx[2] = q[1] * v;
    fx[3] = q[1] * w;
    fx[4] = (E + p) * u;

    fy[0] = q[2];
    fy[1] = q[2] * u;
    fy[2] = q[2] * v + p;
    fy[3] = q[2] * w;
    fy[4] = (E + p) * v;

    fz[0] = q[3];
    fz[1] = q[3] * u;
    fz[2] = q[3] * v;
    fz[3] = q[3] * w + p;
    fz[4] = (E + p) * w;
}

// Maximum wavespeed for CFL
inline double maxWavespeed(const double* q) {
    double rho = q[0];
    double u   = std::abs(q[1] / rho);
    double v   = std::abs(q[2] / rho);
    double w   = std::abs(q[3] / rho);
    double a   = soundSpeed(q);
    return u + v + w + a;
}

} // namespace euler
