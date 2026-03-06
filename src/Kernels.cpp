#include "Kernels.hpp"
#include "Euler.hpp"
#include <cmath>
#include <algorithm>
#include <vector>

// Index into solution array: Q[elem][var][j][i]
// elem = ey*Nx + ex, var=0..3, j=0..Np1-1, i=0..Np1-1
static inline int idx(int ex, int ey, int var, int j, int i, int Nx, int Np1) {
    int elem = ey * Nx + ex;
    return elem * 4 * Np1 * Np1 + var * Np1 * Np1 + j * Np1 + i;
}

void roeFlux(const double* qL, const double* qR, double nx, double ny, double* flux) {
    constexpr double gam = euler::gamma_;

    double rhoL = qL[0], uL = qL[1] / rhoL, vL = qL[2] / rhoL, EL = qL[3];
    double pL = (gam - 1.0) * (EL - 0.5 * rhoL * (uL * uL + vL * vL));
    double HL = (EL + pL) / rhoL;

    double rhoR = qR[0], uR = qR[1] / rhoR, vR = qR[2] / rhoR, ER = qR[3];
    double pR = (gam - 1.0) * (ER - 0.5 * rhoR * (uR * uR + vR * vR));
    double HR = (ER + pR) / rhoR;

    // Roe averages
    double sqrtRhoL = std::sqrt(rhoL);
    double sqrtRhoR = std::sqrt(rhoR);
    double denom = sqrtRhoL + sqrtRhoR;

    double u_hat = (sqrtRhoL * uL + sqrtRhoR * uR) / denom;
    double v_hat = (sqrtRhoL * vL + sqrtRhoR * vR) / denom;
    double H_hat = (sqrtRhoL * HL + sqrtRhoR * HR) / denom;
    double q2 = u_hat * u_hat + v_hat * v_hat;
    double a_hat = std::sqrt((gam - 1.0) * (H_hat - 0.5 * q2));

    // Normal velocity
    double Vn_hat = u_hat * nx + v_hat * ny;
    double VnL = uL * nx + vL * ny;
    double VnR = uR * nx + vR * ny;

    // Eigenvalues
    double lam1 = Vn_hat - a_hat;
    double lam2 = Vn_hat;
    double lam3 = Vn_hat;
    double lam4 = Vn_hat + a_hat;

    // Harten entropy fix
    double eps = 0.1 * a_hat;
    auto fix = [&](double lam) -> double {
        return (std::abs(lam) < eps) ? (lam * lam + eps * eps) / (2.0 * eps) : std::abs(lam);
    };
    lam1 = fix(lam1);
    lam2 = fix(lam2);
    lam3 = fix(lam3);
    lam4 = fix(lam4);

    // Jumps
    double drho = rhoR - rhoL;
    double du   = uR - uL;
    double dv   = vR - vL;
    double dp   = pR - pL;
    double dVn  = VnR - VnL;

    // Wave strengths
    double rho_hat = sqrtRhoL * sqrtRhoR; // geometric mean
    double w1 = (dp - rho_hat * a_hat * dVn) / (2.0 * a_hat * a_hat);
    double w4 = (dp + rho_hat * a_hat * dVn) / (2.0 * a_hat * a_hat);
    double w2 = drho - dp / (a_hat * a_hat);
    double dVt = du * (-ny) + dv * nx; // tangential velocity jump
    double w3 = rho_hat * dVt;

    // Physical fluxes
    double fxL[4], fyL[4], fxR[4], fyR[4];
    euler::flux(qL, fxL, fyL);
    euler::flux(qR, fxR, fyR);

    double FL[4], FR[4];
    for (int k = 0; k < 4; ++k) {
        FL[k] = fxL[k] * nx + fyL[k] * ny;
        FR[k] = fxR[k] * nx + fyR[k] * ny;
    }

    // Right eigenvectors
    double r1[4] = {1.0,
                    u_hat - a_hat * nx,
                    v_hat - a_hat * ny,
                    H_hat - a_hat * Vn_hat};

    double r2[4] = {1.0,
                    u_hat,
                    v_hat,
                    0.5 * q2};

    double r3[4] = {0.0,
                    -ny,
                    nx,
                    u_hat * (-ny) + v_hat * nx};

    double r4[4] = {1.0,
                    u_hat + a_hat * nx,
                    v_hat + a_hat * ny,
                    H_hat + a_hat * Vn_hat};

    for (int k = 0; k < 4; ++k) {
        double dissipation = lam1 * w1 * r1[k]
                           + lam2 * w2 * r2[k]
                           + lam3 * w3 * r3[k]
                           + lam4 * w4 * r4[k];
        flux[k] = 0.5 * (FL[k] + FR[k] - dissipation);
    }
}

// ---------------------------------------------------------------------------
// Over-integrated volume integral (direction-by-direction)
//
// Computes the strong-form flux divergence using GL over-integration:
//   1. For each 1D line of GLL nodes (fixing the transverse index),
//      interpolate u from GLL to GL, evaluate flux at GL points.
//   2. Compute the "over-integrated derivative" at each GLL node:
//      weak_deriv[i] = (1/ws[i]) * sum_p wq[p]*Dq[p][i]*F_GL[p]
//      This is the weak-form derivative (includes IBP boundary terms).
//   3. Subtract the IBP boundary contribution to get the strong-form divergence:
//      strong_deriv[i] = weak_deriv[i] - (F_R*delta_{i,N} - F_L*delta_{i,0})/ws[i]
//   4. Accumulate: RHS[j][i] -= (2/dx)*strong_deriv (negated for conservation law)
//
// The surface correction -(F*-F_int) is applied separately in surfaceIntegral.
// ---------------------------------------------------------------------------
void volumeIntegral(const double* Q, double* RHS,
                    int Np1, int Nq,
                    const double* Vq, const double* Dq,
                    const double* wq, const double* ws,
                    int Nx, int Ny, double dx, double dy) {

    std::vector<double> u_gl(4 * Nq);
    std::vector<double> F_gl(4 * Nq);

    double sx = 2.0 / dx;
    double sy = 2.0 / dy;

    for (int ey = 0; ey < Ny; ++ey) {
        for (int ex = 0; ex < Nx; ++ex) {

            // --- x-flux: for each GLL eta-row j ---
            for (int j = 0; j < Np1; ++j) {
                // Interpolate all 4 vars along xi: GLL -> GL
                for (int p = 0; p < Nq; ++p) {
                    for (int v = 0; v < 4; ++v) {
                        double s = 0.0;
                        for (int i = 0; i < Np1; ++i)
                            s += Vq[p * Np1 + i] * Q[idx(ex, ey, v, j, i, Nx, Np1)];
                        u_gl[v * Nq + p] = s;
                    }
                }
                // Evaluate Fx at GL points
                for (int p = 0; p < Nq; ++p) {
                    double qloc[4], fx[4], fy[4];
                    for (int v = 0; v < 4; ++v) qloc[v] = u_gl[v * Nq + p];
                    euler::flux(qloc, fx, fy);
                    for (int v = 0; v < 4; ++v) F_gl[v * Nq + p] = fx[v];
                }

                // Compute interior face fluxes for boundary subtraction
                double qL[4], qR[4], fxL[4], fyL[4], fxR[4], fyR[4];
                for (int v = 0; v < 4; ++v) {
                    qL[v] = Q[idx(ex, ey, v, j, 0, Nx, Np1)];
                    qR[v] = Q[idx(ex, ey, v, j, Np1 - 1, Nx, Np1)];
                }
                euler::flux(qL, fxL, fyL);
                euler::flux(qR, fxR, fyR);

                // Over-integrated derivative -> strong form
                for (int v = 0; v < 4; ++v) {
                    for (int i = 0; i < Np1; ++i) {
                        // Weak-form derivative: sum_p wq[p]*Dq[p][i]*F[p]
                        double s = 0.0;
                        for (int p = 0; p < Nq; ++p)
                            s += wq[p] * Dq[p * Np1 + i] * F_gl[v * Nq + p];

                        // Subtract IBP boundary: F_R*delta_{i,N} - F_L*delta_{i,0}
                        if (i == Np1 - 1) s -= fxR[v];
                        if (i == 0)       s += fxL[v];

                        // s is now -ws[i]*strong_divergence. So:
                        // RHS += sx * s / ws[i]  gives  -sx * divergence
                        RHS[idx(ex, ey, v, j, i, Nx, Np1)] += sx * s / ws[i];
                    }
                }
            }

            // --- y-flux: for each GLL xi-column i ---
            for (int i = 0; i < Np1; ++i) {
                // Interpolate all 4 vars along eta: GLL -> GL
                for (int q = 0; q < Nq; ++q) {
                    for (int v = 0; v < 4; ++v) {
                        double s = 0.0;
                        for (int j = 0; j < Np1; ++j)
                            s += Vq[q * Np1 + j] * Q[idx(ex, ey, v, j, i, Nx, Np1)];
                        u_gl[v * Nq + q] = s;
                    }
                }
                // Evaluate Fy at GL points
                for (int q = 0; q < Nq; ++q) {
                    double qloc[4], fx[4], fy[4];
                    for (int v = 0; v < 4; ++v) qloc[v] = u_gl[v * Nq + q];
                    euler::flux(qloc, fx, fy);
                    for (int v = 0; v < 4; ++v) F_gl[v * Nq + q] = fy[v];
                }

                // Compute interior face fluxes for boundary subtraction
                double qB[4], qT[4], fxB[4], fyB[4], fxT[4], fyT[4];
                for (int v = 0; v < 4; ++v) {
                    qB[v] = Q[idx(ex, ey, v, 0, i, Nx, Np1)];
                    qT[v] = Q[idx(ex, ey, v, Np1 - 1, i, Nx, Np1)];
                }
                euler::flux(qB, fxB, fyB);
                euler::flux(qT, fxT, fyT);

                // Over-integrated derivative -> strong form
                for (int v = 0; v < 4; ++v) {
                    for (int j = 0; j < Np1; ++j) {
                        double s = 0.0;
                        for (int q = 0; q < Nq; ++q)
                            s += wq[q] * Dq[q * Np1 + j] * F_gl[v * Nq + q];

                        if (j == Np1 - 1) s -= fyT[v];
                        if (j == 0)       s += fyB[v];

                        RHS[idx(ex, ey, v, j, i, Nx, Np1)] += sy * s / ws[j];
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Surface integral (correction form, compatible with over-integrated volume)
//
// Uses the strong-form correction: -(F*·n - F_int·n) / (ws_perp * h/2)
// applied only at boundary DOFs. This ensures consistency between the volume
// integral's implicit boundary contribution and the surface correction,
// regardless of the volume quadrature rule.
// ---------------------------------------------------------------------------
void surfaceIntegral(const double* Q, double* RHS,
                     int Np1, const double* ws,
                     int Nx, int Ny, double dx, double dy) {

    // --- Vertical faces (normal in x-direction) --------------------------
    for (int ey = 0; ey < Ny; ++ey) {
        for (int iface = 0; iface < Nx; ++iface) {
            int ex_L = (iface - 1 + Nx) % Nx;
            int ex_R = iface;

            for (int j = 0; j < Np1; ++j) {
                double qL[4], qR[4];
                for (int v = 0; v < 4; ++v) {
                    qL[v] = Q[idx(ex_L, ey, v, j, Np1 - 1, Nx, Np1)];
                    qR[v] = Q[idx(ex_R, ey, v, j, 0, Nx, Np1)];
                }

                double nflux[4];
                roeFlux(qL, qR, 1.0, 0.0, nflux);

                // Left element, right face (i=Np1-1), outward normal (+1,0)
                double fx_int[4], fy_int[4];
                euler::flux(qL, fx_int, fy_int);
                double corr_R = 2.0 / (ws[Np1 - 1] * dx);
                for (int v = 0; v < 4; ++v)
                    RHS[idx(ex_L, ey, v, j, Np1 - 1, Nx, Np1)] -=
                        corr_R * (nflux[v] - fx_int[v]);

                // Right element, left face (i=0), outward normal (-1,0)
                euler::flux(qR, fx_int, fy_int);
                double corr_L = 2.0 / (ws[0] * dx);
                for (int v = 0; v < 4; ++v)
                    RHS[idx(ex_R, ey, v, j, 0, Nx, Np1)] -=
                        corr_L * (-nflux[v] - (-fx_int[v]));
            }
        }
    }

    // --- Horizontal faces (normal in y-direction) ------------------------
    for (int ex = 0; ex < Nx; ++ex) {
        for (int jface = 0; jface < Ny; ++jface) {
            int ey_B = (jface - 1 + Ny) % Ny;
            int ey_T = jface;

            for (int i = 0; i < Np1; ++i) {
                double qB[4], qT[4];
                for (int v = 0; v < 4; ++v) {
                    qB[v] = Q[idx(ex, ey_B, v, Np1 - 1, i, Nx, Np1)];
                    qT[v] = Q[idx(ex, ey_T, v, 0, i, Nx, Np1)];
                }

                double nflux[4];
                roeFlux(qB, qT, 0.0, 1.0, nflux);

                // Bottom element, top face (j=Np1-1), outward normal (0,+1)
                double fx_int[4], fy_int[4];
                euler::flux(qB, fx_int, fy_int);
                double corr_T = 2.0 / (ws[Np1 - 1] * dy);
                for (int v = 0; v < 4; ++v)
                    RHS[idx(ex, ey_B, v, Np1 - 1, i, Nx, Np1)] -=
                        corr_T * (nflux[v] - fy_int[v]);

                // Top element, bottom face (j=0), outward normal (0,-1)
                euler::flux(qT, fx_int, fy_int);
                double corr_B = 2.0 / (ws[0] * dy);
                for (int v = 0; v < 4; ++v)
                    RHS[idx(ex, ey_T, v, 0, i, Nx, Np1)] -=
                        corr_B * (-nflux[v] - (-fy_int[v]));
            }
        }
    }
}
