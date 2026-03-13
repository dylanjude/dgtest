#pragma once
#include <vector>

// Roe approximate Riemann solver for 3D Euler
// qL, qR: left/right states [rho, rho*u, rho*v, rho*w, E]
// nx, ny, nz: outward face normal
// flux: output numerical flux (5 components)
void roeFlux(const double* qL, const double* qR, double nx, double ny, double nz, double* flux);

// Compute volume integral contribution to RHS for all elements (modal weak form, 3D)
void volumeIntegral(const double* Q, double* RHS,
                    int Np1, int Nq,
                    const double* Phi, const double* dPhi,
                    const double* wq,
                    int Nx, int Ny, int Nz,
                    double dx, double dy, double dz);

// Compute surface integral contribution to RHS for all faces (modal weak form, 3D)
void surfaceIntegral(const double* Q, double* RHS,
                     int Np1, int Nq,
                     const double* Phi,
                     const double* PhiL, const double* PhiR,
                     const double* wq,
                     int Nx, int Ny, int Nz,
                     double dx, double dy, double dz);
