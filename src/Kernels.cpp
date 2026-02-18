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
// Tensor-product volume integral (strong form)
//
// The 2D flux divergence decomposes into two independent 1D contractions:
//
//   dF/dx at node (j,i) = (2/dx) * sum_m D_{im} F(j,m)    [D applied along xi]
//   dG/dy at node (j,i) = (2/dy) * sum_m D_{jm} G(m,i)    [D applied along eta]
//
// Each is a 1D matrix-times-vector along one index while the other is held
// fixed — the hallmark of a tensor-product operator.
// ---------------------------------------------------------------------------
void volumeIntegral(const double* Q, double* RHS,
                    int Np1, const double* D, const double* /*weights*/,
                    int Nx, int Ny, double dx, double dy) {
    int Np2 = Np1 * Np1;
    // Per-element flux buffers: Fx[var][j][i], Gy[var][j][i]
    std::vector<double> Fx(4 * Np2), Gy(4 * Np2);
    // Intermediate result buffer for one variable slice
    std::vector<double> dFdx(Np2), dGdy(Np2);

    for (int ey = 0; ey < Ny; ++ey) {
        for (int ex = 0; ex < Nx; ++ex) {

            // --- Phase 0: evaluate physical fluxes at each node -----------
            for (int j = 0; j < Np1; ++j) {
                for (int i = 0; i < Np1; ++i) {
                    double q[4];
                    for (int v = 0; v < 4; ++v)
                        q[v] = Q[idx(ex, ey, v, j, i, Nx, Np1)];

                    double fx[4], fy[4];
                    euler::flux(q, fx, fy);

                    for (int v = 0; v < 4; ++v) {
                        Fx[v * Np2 + j * Np1 + i] = fx[v];
                        Gy[v * Np2 + j * Np1 + i] = fy[v];
                    }
                }
            }

            // --- Phase 1 & 2 per variable: two 1D tensor contractions ----
            double sx = 2.0 / dx;
            double sy = 2.0 / dy;

            for (int v = 0; v < 4; ++v) {
                const double* Fv = &Fx[v * Np2]; // Fv[j*Np1 + i]
                const double* Gv = &Gy[v * Np2]; // Gv[j*Np1 + i]

                // --- Pass 1: contract D along xi (x-derivative) ----------
                //   dFdx[j][i] = sum_m D[i][m] * Fv[j][m]
                // For fixed j, this is a 1D mat-vec: dFdx_row = D * Fv_row
                for (int j = 0; j < Np1; ++j) {
                    const double* Frow = &Fv[j * Np1];
                    for (int i = 0; i < Np1; ++i) {
                        double s = 0.0;
                        for (int m = 0; m < Np1; ++m)
                            s += D[i * Np1 + m] * Frow[m];
                        dFdx[j * Np1 + i] = s;
                    }
                }

                // --- Pass 2: contract D along eta (y-derivative) ---------
                //   dGdy[j][i] = sum_m D[j][m] * Gv[m][i]
                // For fixed i, this is a 1D mat-vec: dGdy_col = D * Gv_col
                for (int i = 0; i < Np1; ++i) {
                    for (int j = 0; j < Np1; ++j) {
                        double s = 0.0;
                        for (int m = 0; m < Np1; ++m)
                            s += D[j * Np1 + m] * Gv[m * Np1 + i];
                        dGdy[j * Np1 + i] = s;
                    }
                }

                // --- Accumulate into RHS ---------------------------------
                for (int n = 0; n < Np2; ++n) {
                    int j = n / Np1, i = n % Np1;
                    RHS[idx(ex, ey, v, j, i, Nx, Np1)] -=
                        sx * dFdx[n] + sy * dGdy[n];
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Tensor-product surface integral
//
// Each element face is a 1D line of (P+1) GLL nodes.  The numerical flux
// (Roe) is evaluated independently at each 1D face node, and the strong-form
// correction  -(F*·n - F_int·n) / (w_perp * Delta_perp/2)  is applied only
// to the boundary DOF in the normal direction.
//
// Vertical faces (x-normal): loop over 1D GLL nodes in eta (j = 0..P)
// Horizontal faces (y-normal): loop over 1D GLL nodes in xi  (i = 0..P)
// ---------------------------------------------------------------------------
void surfaceIntegral(const double* Q, double* RHS,
                     int Np1, const double* weights,
                     int Nx, int Ny, double dx, double dy) {

    // --- Vertical faces (normal in x-direction) --------------------------
    // Each face is a 1D line of Np1 nodes in the eta direction.
    for (int ey = 0; ey < Ny; ++ey) {
        for (int iface = 0; iface < Nx; ++iface) {
            int ex_L = (iface - 1 + Nx) % Nx; // periodic left neighbor
            int ex_R = iface;                  // right element

            // 1D loop over face nodes (eta direction)
            for (int j = 0; j < Np1; ++j) {
                // Extract left/right states at this 1D face node
                double qL[4], qR[4];
                for (int v = 0; v < 4; ++v) {
                    qL[v] = Q[idx(ex_L, ey, v, j, Np1 - 1, Nx, Np1)];
                    qR[v] = Q[idx(ex_R, ey, v, j, 0, Nx, Np1)];
                }

                // 1D Roe solve at this face node
                double nflux[4];
                roeFlux(qL, qR, 1.0, 0.0, nflux);

                // Left element, right boundary (i = Np1-1), outward normal (+1,0)
                double fx_int[4], fy_int[4];
                euler::flux(qL, fx_int, fy_int);
                double corr_R = 2.0 / (weights[Np1 - 1] * dx);
                for (int v = 0; v < 4; ++v)
                    RHS[idx(ex_L, ey, v, j, Np1 - 1, Nx, Np1)] -=
                        corr_R * (nflux[v] - fx_int[v]);

                // Right element, left boundary (i = 0), outward normal (-1,0)
                euler::flux(qR, fx_int, fy_int);
                double corr_L = 2.0 / (weights[0] * dx);
                for (int v = 0; v < 4; ++v)
                    RHS[idx(ex_R, ey, v, j, 0, Nx, Np1)] -=
                        corr_L * (-nflux[v] - (-fx_int[v]));
            }
        }
    }

    // --- Horizontal faces (normal in y-direction) ------------------------
    // Each face is a 1D line of Np1 nodes in the xi direction.
    for (int ex = 0; ex < Nx; ++ex) {
        for (int jface = 0; jface < Ny; ++jface) {
            int ey_B = (jface - 1 + Ny) % Ny; // periodic bottom neighbor
            int ey_T = jface;                  // top element

            // 1D loop over face nodes (xi direction)
            for (int i = 0; i < Np1; ++i) {
                // Extract bottom/top states at this 1D face node
                double qB[4], qT[4];
                for (int v = 0; v < 4; ++v) {
                    qB[v] = Q[idx(ex, ey_B, v, Np1 - 1, i, Nx, Np1)];
                    qT[v] = Q[idx(ex, ey_T, v, 0, i, Nx, Np1)];
                }

                // 1D Roe solve at this face node
                double nflux[4];
                roeFlux(qB, qT, 0.0, 1.0, nflux);

                // Bottom element, top boundary (j = Np1-1), outward normal (0,+1)
                double fx_int[4], fy_int[4];
                euler::flux(qB, fx_int, fy_int);
                double corr_T = 2.0 / (weights[Np1 - 1] * dy);
                for (int v = 0; v < 4; ++v)
                    RHS[idx(ex, ey_B, v, Np1 - 1, i, Nx, Np1)] -=
                        corr_T * (nflux[v] - fy_int[v]);

                // Top element, bottom boundary (j = 0), outward normal (0,-1)
                euler::flux(qT, fx_int, fy_int);
                double corr_B = 2.0 / (weights[0] * dy);
                for (int v = 0; v < 4; ++v)
                    RHS[idx(ex, ey_T, v, 0, i, Nx, Np1)] -=
                        corr_B * (-nflux[v] - (-fy_int[v]));
            }
        }
    }
}
