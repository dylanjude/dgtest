#pragma once
#include <vector>

// Roe approximate Riemann solver for 3D Euler
// qL, qR: left/right states [rho, rho*u, rho*v, rho*w, E]
// nx, ny, nz: outward face normal
// flux: output numerical flux (5 components)
void roeFlux(const double* qL, const double* qR,
             double nx, double ny, double nz, double* flux);

// Compute volume integral contribution to RHS for all elements
// Q: solution array, RHS: right-hand side array (accumulated into)
// Np1: P+1 (number of 1D nodes)
// D: 1D differentiation matrix (Np1 x Np1, row-major)
// weights: 1D GLL weights
// Nx, Ny, Nz: number of elements
// dx, dy, dz: element sizes
void volumeIntegral(const double* Q, double* RHS,
                    int Np1, const double* D, const double* weights,
                    int Nx, int Ny, int Nz,
                    double dx, double dy, double dz);

// Compute surface integral contribution to RHS for all faces
// Q: solution array, RHS: right-hand side (accumulated into)
// Np1: P+1
// weights: 1D GLL weights
// Nx, Ny, Nz: number of elements
// dx, dy, dz: element sizes
void surfaceIntegral(const double* Q, double* RHS,
                     int Np1, const double* weights,
                     int Nx, int Ny, int Nz,
                     double dx, double dy, double dz);
