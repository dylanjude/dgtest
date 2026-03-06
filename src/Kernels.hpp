#pragma once
#include <vector>

// Roe approximate Riemann solver for 2D Euler
// qL, qR: left/right states [rho, rho*u, rho*v, E]
// nx, ny: outward face normal
// flux: output numerical flux (4 components)
void roeFlux(const double* qL, const double* qR, double nx, double ny, double* flux);

// Compute volume integral contribution to RHS for all elements (weak form)
// Q: solution array (on GLL nodes), RHS: right-hand side array (accumulated into)
// Np1: P+1 (number of 1D solution nodes)
// Nq: number of 1D GL quadrature nodes
// Vq: interpolation matrix GLL->GL (Nq x Np1, row-major)
// Dq: differentiation-interpolation matrix GLL->GL (Nq x Np1, row-major)
// wq: GL quadrature weights (Nq)
// ws: GLL solution weights (Np1)
// Nx, Ny: number of elements
// dx, dy: element sizes
void volumeIntegral(const double* Q, double* RHS,
                    int Np1, int Nq,
                    const double* Vq, const double* Dq,
                    const double* wq, const double* ws,
                    int Nx, int Ny, double dx, double dy);

// Compute surface integral contribution to RHS for all faces (weak form)
// Q: solution array, RHS: right-hand side (accumulated into)
// Np1: P+1
// ws: 1D GLL weights
// Nx, Ny: number of elements
// dx, dy: element sizes
void surfaceIntegral(const double* Q, double* RHS,
                     int Np1, const double* ws,
                     int Nx, int Ny, double dx, double dy);
