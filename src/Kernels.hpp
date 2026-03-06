#pragma once
#include <vector>

// Roe approximate Riemann solver for 2D Euler
// qL, qR: left/right states [rho, rho*u, rho*v, E]
// nx, ny: outward face normal
// flux: output numerical flux (4 components)
void roeFlux(const double* qL, const double* qR, double nx, double ny, double* flux);

// Compute volume integral contribution to RHS for all elements (modal weak form)
// Q: modal coefficients, RHS: right-hand side (accumulated into)
// Np1: P+1 (number of modes per direction)
// Nq: number of 1D GL quadrature nodes
// Phi: modal basis at GL points (Nq x Np1, row-major)
// dPhi: modal basis derivative at GL points (Nq x Np1, row-major)
// wq: GL quadrature weights (Nq)
// Nx, Ny: number of elements, dx, dy: element sizes
void volumeIntegral(const double* Q, double* RHS,
                    int Np1, int Nq,
                    const double* Phi, const double* dPhi,
                    const double* wq,
                    int Nx, int Ny, double dx, double dy);

// Compute surface integral contribution to RHS for all faces (modal weak form)
// Q: modal coefficients, RHS: right-hand side (accumulated into)
// Np1: P+1, Nq: number of 1D GL quadrature nodes
// Phi: modal basis at GL points (Nq x Np1)
// PhiL: modal basis at xi=-1 (Np1), PhiR: modal basis at xi=+1 (Np1)
// wq: GL quadrature weights (Nq)
void surfaceIntegral(const double* Q, double* RHS,
                     int Np1, int Nq,
                     const double* Phi,
                     const double* PhiL, const double* PhiR,
                     const double* wq,
                     int Nx, int Ny, double dx, double dy);
