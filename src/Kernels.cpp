#include "Kernels.hpp"
#include "Euler.hpp"
#include <cmath>
#include <algorithm>
#include <vector>

// Index into solution array: Q[elem][var][k][j][i]
// elem = (ez*Ny + ey)*Nx + ex, var=0..NVAR-1, k,j,i=0..Np1-1
static inline int idx(int ex, int ey, int ez, int var,
                      int k, int j, int i, int Nx, int Ny, int Np1) {
    int elem = (ez * Ny + ey) * Nx + ex;
    int Np3 = Np1 * Np1 * Np1;
    return elem * euler::NVAR * Np3 + var * Np3 + k * Np1 * Np1 + j * Np1 + i;
}

void roeFlux(const double* qL, const double* qR,
             double nx, double ny, double nz, double* flux) {
    constexpr int NV = euler::NVAR;
    constexpr double gam = euler::gamma_;

    double rhoL = qL[0], uL = qL[1]/rhoL, vL = qL[2]/rhoL, wL = qL[3]/rhoL, EL = qL[4];
    double pL = (gam - 1.0) * (EL - 0.5 * rhoL * (uL*uL + vL*vL + wL*wL));
    double HL = (EL + pL) / rhoL;

    double rhoR = qR[0], uR = qR[1]/rhoR, vR = qR[2]/rhoR, wR = qR[3]/rhoR, ER = qR[4];
    double pR = (gam - 1.0) * (ER - 0.5 * rhoR * (uR*uR + vR*vR + wR*wR));
    double HR = (ER + pR) / rhoR;

    // Roe averages
    double sqrtRhoL = std::sqrt(rhoL);
    double sqrtRhoR = std::sqrt(rhoR);
    double denom = sqrtRhoL + sqrtRhoR;

    double u_hat = (sqrtRhoL * uL + sqrtRhoR * uR) / denom;
    double v_hat = (sqrtRhoL * vL + sqrtRhoR * vR) / denom;
    double w_hat = (sqrtRhoL * wL + sqrtRhoR * wR) / denom;
    double H_hat = (sqrtRhoL * HL + sqrtRhoR * HR) / denom;
    double q2 = u_hat*u_hat + v_hat*v_hat + w_hat*w_hat;
    double a_hat = std::sqrt((gam - 1.0) * (H_hat - 0.5 * q2));

    // Normal and tangential velocities
    double Vn_hat = u_hat*nx + v_hat*ny + w_hat*nz;
    double VnL = uL*nx + vL*ny + wL*nz;
    double VnR = uR*nx + vR*ny + wR*nz;

    // Tangent vectors for axis-aligned normals
    double t1x, t1y, t1z, t2x, t2y, t2z;
    if (std::abs(nx) > 0.5) {
        // n = (1,0,0)
        t1x = 0; t1y = 1; t1z = 0;
        t2x = 0; t2y = 0; t2z = 1;
    } else if (std::abs(ny) > 0.5) {
        // n = (0,1,0)
        t1x = 1; t1y = 0; t1z = 0;
        t2x = 0; t2y = 0; t2z = 1;
    } else {
        // n = (0,0,1)
        t1x = 1; t1y = 0; t1z = 0;
        t2x = 0; t2y = 1; t2z = 0;
    }

    double Vt1_hat = u_hat*t1x + v_hat*t1y + w_hat*t1z;
    double Vt2_hat = u_hat*t2x + v_hat*t2y + w_hat*t2z;

    // Eigenvalues: lam1=Vn-a, lam2=lam3=lam4=Vn, lam5=Vn+a
    double lam[5];
    lam[0] = Vn_hat - a_hat;
    lam[1] = Vn_hat;
    lam[2] = Vn_hat;
    lam[3] = Vn_hat;
    lam[4] = Vn_hat + a_hat;

    // Harten entropy fix
    double eps = 0.1 * a_hat;
    for (int i = 0; i < 5; ++i) {
        double a = std::abs(lam[i]);
        lam[i] = (a < eps) ? (a*a + eps*eps) / (2.0*eps) : a;
    }

    // Jumps
    double drho = rhoR - rhoL;
    double dp   = pR - pL;
    double dVn  = VnR - VnL;
    double du   = uR - uL;
    double dv   = vR - vL;
    double dw   = wR - wL;
    double dVt1 = du*t1x + dv*t1y + dw*t1z;
    double dVt2 = du*t2x + dv*t2y + dw*t2z;

    // Wave strengths
    double rho_hat = sqrtRhoL * sqrtRhoR;
    double alpha1 = (dp - rho_hat*a_hat*dVn) / (2.0*a_hat*a_hat);  // acoustic -
    double alpha5 = (dp + rho_hat*a_hat*dVn) / (2.0*a_hat*a_hat);  // acoustic +
    double alpha2 = drho - dp/(a_hat*a_hat);                        // entropy
    double alpha3 = rho_hat * dVt1;                                  // shear 1
    double alpha4 = rho_hat * dVt2;                                  // shear 2

    // Physical fluxes
    double fxL[NV], fyL[NV], fzL[NV], fxR[NV], fyR[NV], fzR[NV];
    euler::flux(qL, fxL, fyL, fzL);
    euler::flux(qR, fxR, fyR, fzR);

    double FL[NV], FR[NV];
    for (int i = 0; i < NV; ++i) {
        FL[i] = fxL[i]*nx + fyL[i]*ny + fzL[i]*nz;
        FR[i] = fxR[i]*nx + fyR[i]*ny + fzR[i]*nz;
    }

    // Right eigenvectors (5 waves x 5 components)
    // Wave 1: acoustic minus (Vn - a)
    double r1[NV] = {1.0,
                     u_hat - a_hat*nx,
                     v_hat - a_hat*ny,
                     w_hat - a_hat*nz,
                     H_hat - a_hat*Vn_hat};

    // Wave 2: entropy (Vn)
    double r2[NV] = {1.0,
                     u_hat,
                     v_hat,
                     w_hat,
                     0.5 * q2};

    // Wave 3: shear 1 (Vn)
    double r3[NV] = {0.0,
                     t1x,
                     t1y,
                     t1z,
                     Vt1_hat};

    // Wave 4: shear 2 (Vn)
    double r4[NV] = {0.0,
                     t2x,
                     t2y,
                     t2z,
                     Vt2_hat};

    // Wave 5: acoustic plus (Vn + a)
    double r5[NV] = {1.0,
                     u_hat + a_hat*nx,
                     v_hat + a_hat*ny,
                     w_hat + a_hat*nz,
                     H_hat + a_hat*Vn_hat};

    double alpha[5] = {alpha1, alpha2, alpha3, alpha4, alpha5};
    const double* R[5] = {r1, r2, r3, r4, r5};

    for (int i = 0; i < NV; ++i) {
        double dissipation = 0.0;
        for (int w = 0; w < 5; ++w)
            dissipation += lam[w] * alpha[w] * R[w][i];
        flux[i] = 0.5 * (FL[i] + FR[i] - dissipation);
    }
}

// ---------------------------------------------------------------------------
// Tensor-product volume integral (strong form) — 3D
//
// Three independent 1D contractions:
//   dF/dx at (k,j,i) = (2/dx) * sum_m D[i,m] * Fx[v,k,j,m]   [xi]
//   dG/dy at (k,j,i) = (2/dy) * sum_m D[j,m] * Gy[v,k,m,i]   [eta]
//   dH/dz at (k,j,i) = (2/dz) * sum_m D[k,m] * Hz[v,m,j,i]   [zeta]
// ---------------------------------------------------------------------------
void volumeIntegral(const double* Q, double* RHS,
                    int Np1, const double* D, const double* /*weights*/,
                    int Nx, int Ny, int Nz,
                    double dx, double dy, double dz) {
    constexpr int NV = euler::NVAR;
    int Np2 = Np1 * Np1;
    int Np3 = Np1 * Np1 * Np1;

    // Per-element flux buffers: [var][k][j][i]
    std::vector<double> Fx(NV * Np3), Gy(NV * Np3), Hz(NV * Np3);
    std::vector<double> dFdx(Np3), dGdy(Np3), dHdz(Np3);

    for (int ez = 0; ez < Nz; ++ez) {
        for (int ey = 0; ey < Ny; ++ey) {
            for (int ex = 0; ex < Nx; ++ex) {

                // Phase 0: evaluate physical fluxes at each node
                for (int k = 0; k < Np1; ++k) {
                    for (int j = 0; j < Np1; ++j) {
                        for (int i = 0; i < Np1; ++i) {
                            double q[NV];
                            for (int v = 0; v < NV; ++v)
                                q[v] = Q[idx(ex, ey, ez, v, k, j, i, Nx, Ny, Np1)];

                            double fx[NV], fy[NV], fz[NV];
                            euler::flux(q, fx, fy, fz);

                            int node = k * Np2 + j * Np1 + i;
                            for (int v = 0; v < NV; ++v) {
                                Fx[v * Np3 + node] = fx[v];
                                Gy[v * Np3 + node] = fy[v];
                                Hz[v * Np3 + node] = fz[v];
                            }
                        }
                    }
                }

                double sx = 2.0 / dx;
                double sy = 2.0 / dy;
                double sz = 2.0 / dz;

                for (int v = 0; v < NV; ++v) {
                    const double* Fv = &Fx[v * Np3];
                    const double* Gv = &Gy[v * Np3];
                    const double* Hv = &Hz[v * Np3];

                    // Pass 1: D along xi (x-derivative)
                    // dFdx[k,j,i] = sum_m D[i,m] * Fv[k,j,m]
                    for (int k = 0; k < Np1; ++k) {
                        for (int j = 0; j < Np1; ++j) {
                            const double* Frow = &Fv[k * Np2 + j * Np1];
                            for (int i = 0; i < Np1; ++i) {
                                double s = 0.0;
                                for (int m = 0; m < Np1; ++m)
                                    s += D[i * Np1 + m] * Frow[m];
                                dFdx[k * Np2 + j * Np1 + i] = s;
                            }
                        }
                    }

                    // Pass 2: D along eta (y-derivative)
                    // dGdy[k,j,i] = sum_m D[j,m] * Gv[k,m,i]
                    for (int k = 0; k < Np1; ++k) {
                        for (int i = 0; i < Np1; ++i) {
                            for (int j = 0; j < Np1; ++j) {
                                double s = 0.0;
                                for (int m = 0; m < Np1; ++m)
                                    s += D[j * Np1 + m] * Gv[k * Np2 + m * Np1 + i];
                                dGdy[k * Np2 + j * Np1 + i] = s;
                            }
                        }
                    }

                    // Pass 3: D along zeta (z-derivative)
                    // dHdz[k,j,i] = sum_m D[k,m] * Hv[m,j,i]
                    for (int j = 0; j < Np1; ++j) {
                        for (int i = 0; i < Np1; ++i) {
                            for (int k = 0; k < Np1; ++k) {
                                double s = 0.0;
                                for (int m = 0; m < Np1; ++m)
                                    s += D[k * Np1 + m] * Hv[m * Np2 + j * Np1 + i];
                                dHdz[k * Np2 + j * Np1 + i] = s;
                            }
                        }
                    }

                    // Accumulate into RHS
                    for (int n = 0; n < Np3; ++n) {
                        RHS[idx(ex, ey, ez, v, n / Np2, (n / Np1) % Np1, n % Np1, Nx, Ny, Np1)] -=
                            sx * dFdx[n] + sy * dGdy[n] + sz * dHdz[n];
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Tensor-product surface integral — 3D
//
// Each element has 6 faces. Each face is a 2D patch of (P+1)^2 nodes.
// X-normal faces: loop (k,j), extract at i=Np1-1 / i=0
// Y-normal faces: loop (k,i), extract at j=Np1-1 / j=0
// Z-normal faces: loop (j,i), extract at k=Np1-1 / k=0
// ---------------------------------------------------------------------------
void surfaceIntegral(const double* Q, double* RHS,
                     int Np1, const double* weights,
                     int Nx, int Ny, int Nz,
                     double dx, double dy, double dz) {
    constexpr int NV = euler::NVAR;

    // --- X-normal faces ---
    for (int ez = 0; ez < Nz; ++ez) {
        for (int ey = 0; ey < Ny; ++ey) {
            for (int iface = 0; iface < Nx; ++iface) {
                int ex_L = (iface - 1 + Nx) % Nx;
                int ex_R = iface;

                for (int k = 0; k < Np1; ++k) {
                    for (int j = 0; j < Np1; ++j) {
                        double qL[NV], qR[NV];
                        for (int v = 0; v < NV; ++v) {
                            qL[v] = Q[idx(ex_L, ey, ez, v, k, j, Np1-1, Nx, Ny, Np1)];
                            qR[v] = Q[idx(ex_R, ey, ez, v, k, j, 0, Nx, Ny, Np1)];
                        }

                        double nflux[NV];
                        roeFlux(qL, qR, 1.0, 0.0, 0.0, nflux);

                        // Left element, right boundary (i=Np1-1), outward normal (+1,0,0)
                        double fx_int[NV], fy_int[NV], fz_int[NV];
                        euler::flux(qL, fx_int, fy_int, fz_int);
                        double corr_R = 2.0 / (weights[Np1-1] * dx);
                        for (int v = 0; v < NV; ++v)
                            RHS[idx(ex_L, ey, ez, v, k, j, Np1-1, Nx, Ny, Np1)] -=
                                corr_R * (nflux[v] - fx_int[v]);

                        // Right element, left boundary (i=0), outward normal (-1,0,0)
                        euler::flux(qR, fx_int, fy_int, fz_int);
                        double corr_L = 2.0 / (weights[0] * dx);
                        for (int v = 0; v < NV; ++v)
                            RHS[idx(ex_R, ey, ez, v, k, j, 0, Nx, Ny, Np1)] -=
                                corr_L * (-nflux[v] - (-fx_int[v]));
                    }
                }
            }
        }
    }

    // --- Y-normal faces ---
    for (int ez = 0; ez < Nz; ++ez) {
        for (int ex = 0; ex < Nx; ++ex) {
            for (int jface = 0; jface < Ny; ++jface) {
                int ey_B = (jface - 1 + Ny) % Ny;
                int ey_T = jface;

                for (int k = 0; k < Np1; ++k) {
                    for (int i = 0; i < Np1; ++i) {
                        double qB[NV], qT[NV];
                        for (int v = 0; v < NV; ++v) {
                            qB[v] = Q[idx(ex, ey_B, ez, v, k, Np1-1, i, Nx, Ny, Np1)];
                            qT[v] = Q[idx(ex, ey_T, ez, v, k, 0, i, Nx, Ny, Np1)];
                        }

                        double nflux[NV];
                        roeFlux(qB, qT, 0.0, 1.0, 0.0, nflux);

                        // Bottom element, top boundary (j=Np1-1), outward normal (0,+1,0)
                        double fx_int[NV], fy_int[NV], fz_int[NV];
                        euler::flux(qB, fx_int, fy_int, fz_int);
                        double corr_T = 2.0 / (weights[Np1-1] * dy);
                        for (int v = 0; v < NV; ++v)
                            RHS[idx(ex, ey_B, ez, v, k, Np1-1, i, Nx, Ny, Np1)] -=
                                corr_T * (nflux[v] - fy_int[v]);

                        // Top element, bottom boundary (j=0), outward normal (0,-1,0)
                        euler::flux(qT, fx_int, fy_int, fz_int);
                        double corr_B = 2.0 / (weights[0] * dy);
                        for (int v = 0; v < NV; ++v)
                            RHS[idx(ex, ey_T, ez, v, k, 0, i, Nx, Ny, Np1)] -=
                                corr_B * (-nflux[v] - (-fy_int[v]));
                    }
                }
            }
        }
    }

    // --- Z-normal faces ---
    for (int ey = 0; ey < Ny; ++ey) {
        for (int ex = 0; ex < Nx; ++ex) {
            for (int kface = 0; kface < Nz; ++kface) {
                int ez_Bot = (kface - 1 + Nz) % Nz;
                int ez_Top = kface;

                for (int j = 0; j < Np1; ++j) {
                    for (int i = 0; i < Np1; ++i) {
                        double qBot[NV], qTop[NV];
                        for (int v = 0; v < NV; ++v) {
                            qBot[v] = Q[idx(ex, ey, ez_Bot, v, Np1-1, j, i, Nx, Ny, Np1)];
                            qTop[v] = Q[idx(ex, ey, ez_Top, v, 0, j, i, Nx, Ny, Np1)];
                        }

                        double nflux[NV];
                        roeFlux(qBot, qTop, 0.0, 0.0, 1.0, nflux);

                        // Bottom element, top boundary (k=Np1-1), outward normal (0,0,+1)
                        double fx_int[NV], fy_int[NV], fz_int[NV];
                        euler::flux(qBot, fx_int, fy_int, fz_int);
                        double corr_T = 2.0 / (weights[Np1-1] * dz);
                        for (int v = 0; v < NV; ++v)
                            RHS[idx(ex, ey, ez_Bot, v, Np1-1, j, i, Nx, Ny, Np1)] -=
                                corr_T * (nflux[v] - fz_int[v]);

                        // Top element, bottom boundary (k=0), outward normal (0,0,-1)
                        euler::flux(qTop, fx_int, fy_int, fz_int);
                        double corr_B = 2.0 / (weights[0] * dz);
                        for (int v = 0; v < NV; ++v)
                            RHS[idx(ex, ey, ez_Top, v, 0, j, i, Nx, Ny, Np1)] -=
                                corr_B * (-nflux[v] - (-fz_int[v]));
                    }
                }
            }
        }
    }
}
