#include "Kernels.hpp"
#include "Euler.hpp"
#include <cmath>
#include <algorithm>
#include <vector>

// Index into modal coefficient array: Q[elem][var][l][k]
// elem = ey*Nx + ex, var=0..3, l=0..Np1-1 (eta mode), k=0..Np1-1 (xi mode)
static inline int idx(int ex, int ey, int var, int l, int k, int Nx, int Np1) {
    int elem = ey * Nx + ex;
    return elem * 4 * Np1 * Np1 + var * Np1 * Np1 + l * Np1 + k;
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
    double rho_hat = sqrtRhoL * sqrtRhoR;
    double w1 = (dp - rho_hat * a_hat * dVn) / (2.0 * a_hat * a_hat);
    double w4 = (dp + rho_hat * a_hat * dVn) / (2.0 * a_hat * a_hat);
    double w2 = drho - dp / (a_hat * a_hat);
    double dVt = du * (-ny) + dv * nx;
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
// Modal weak-form volume integral
//
// For each element, computes:
//   RHS[k][l] += (2/dx) * sum_{p,q} w_p w_q dPhi[p][k] Phi[q][l] F(u(xi_p, eta_q))
//              + (2/dy) * sum_{p,q} w_p w_q Phi[p][k] dPhi[q][l] G(u(xi_p, eta_q))
//
// Steps:
//   1. Forward transform modal -> physical at Nq x Nq GL points
//   2. Evaluate Euler fluxes F, G at all GL points
//   3. Backward transform (project) F with xi-derivative for x-flux
//   4. Backward transform (project) G with eta-derivative for y-flux
// ---------------------------------------------------------------------------
void volumeIntegral(const double* Q, double* RHS,
                    int Np1, int Nq,
                    const double* Phi, const double* dPhi,
                    const double* wq,
                    int Nx, int Ny, double dx, double dy) {

    int Np2 = Np1 * Np1;
    double sx = 2.0 / dx;
    double sy = 2.0 / dy;

    std::vector<double> temp(Nq * Np1);
    std::vector<double> uph(4 * Nq * Nq);
    std::vector<double> Fx(4 * Nq * Nq);
    std::vector<double> Gy(4 * Nq * Nq);
    std::vector<double> A(Nq * Np1);

    for (int ey = 0; ey < Ny; ++ey) {
        for (int ex = 0; ex < Nx; ++ex) {
            int elem = ey * Nx + ex;
            const double* Qe = Q + elem * 4 * Np2;
            double* Re = RHS + elem * 4 * Np2;

            // --- Forward transform: modal -> physical at Nq x Nq ---
            for (int v = 0; v < 4; ++v) {
                // Step 1: contract eta modes
                // temp[q][k] = sum_l Phi[q][l] * Qe[v][l][k]
                for (int q = 0; q < Nq; ++q) {
                    for (int k = 0; k < Np1; ++k) {
                        double s = 0.0;
                        for (int l = 0; l < Np1; ++l)
                            s += Phi[q * Np1 + l] * Qe[v * Np2 + l * Np1 + k];
                        temp[q * Np1 + k] = s;
                    }
                }
                // Step 2: contract xi modes
                // uph[v][q][p] = sum_k Phi[p][k] * temp[q][k]
                for (int q = 0; q < Nq; ++q) {
                    for (int p = 0; p < Nq; ++p) {
                        double s = 0.0;
                        for (int k = 0; k < Np1; ++k)
                            s += Phi[p * Np1 + k] * temp[q * Np1 + k];
                        uph[v * Nq * Nq + q * Nq + p] = s;
                    }
                }
            }

            // --- Evaluate F and G at all Nq x Nq GL points ---
            for (int q = 0; q < Nq; ++q) {
                for (int p = 0; p < Nq; ++p) {
                    double qloc[4], fx[4], fy[4];
                    for (int v = 0; v < 4; ++v)
                        qloc[v] = uph[v * Nq * Nq + q * Nq + p];
                    euler::flux(qloc, fx, fy);
                    for (int v = 0; v < 4; ++v) {
                        Fx[v * Nq * Nq + q * Nq + p] = fx[v];
                        Gy[v * Nq * Nq + q * Nq + p] = fy[v];
                    }
                }
            }

            // --- Backward transform: x-flux with xi-derivative ---
            // RHS[v][l][k] += sx * sum_p w_p dPhi[p][k] * (sum_q w_q Phi[q][l] Fx[v][q][p])
            for (int v = 0; v < 4; ++v) {
                // Step A: project Fx in eta
                // A[p][l] = sum_q w_q * Phi[q][l] * Fx[v][q][p]
                for (int p = 0; p < Nq; ++p) {
                    for (int l = 0; l < Np1; ++l) {
                        double s = 0.0;
                        for (int q = 0; q < Nq; ++q)
                            s += wq[q] * Phi[q * Np1 + l] * Fx[v * Nq * Nq + q * Nq + p];
                        A[p * Np1 + l] = s;
                    }
                }
                // Step B: derivative-project in xi
                // RHS[v][l][k] += sx * sum_p w_p * dPhi[p][k] * A[p][l]
                for (int l = 0; l < Np1; ++l) {
                    for (int k = 0; k < Np1; ++k) {
                        double s = 0.0;
                        for (int p = 0; p < Nq; ++p)
                            s += wq[p] * dPhi[p * Np1 + k] * A[p * Np1 + l];
                        Re[v * Np2 + l * Np1 + k] += sx * s;
                    }
                }
            }

            // --- Backward transform: y-flux with eta-derivative ---
            // RHS[v][l][k] += sy * sum_q w_q dPhi[q][l] * (sum_p w_p Phi[p][k] Gy[v][q][p])
            for (int v = 0; v < 4; ++v) {
                // Step A: project Gy in xi
                // A[q][k] = sum_p w_p * Phi[p][k] * Gy[v][q][p]
                for (int q = 0; q < Nq; ++q) {
                    for (int k = 0; k < Np1; ++k) {
                        double s = 0.0;
                        for (int p = 0; p < Nq; ++p)
                            s += wq[p] * Phi[p * Np1 + k] * Gy[v * Nq * Nq + q * Nq + p];
                        A[q * Np1 + k] = s;
                    }
                }
                // Step B: derivative-project in eta
                // RHS[v][l][k] += sy * sum_q w_q * dPhi[q][l] * A[q][k]
                for (int k = 0; k < Np1; ++k) {
                    for (int l = 0; l < Np1; ++l) {
                        double s = 0.0;
                        for (int q = 0; q < Nq; ++q)
                            s += wq[q] * dPhi[q * Np1 + l] * A[q * Np1 + k];
                        Re[v * Np2 + l * Np1 + k] += sy * s;
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Modal weak-form surface integral
//
// For each face, computes the Roe numerical flux at GL quadrature points,
// projects onto the modal basis, and scatters to both adjacent elements.
//
// Vertical face (n = (1,0)):
//   Left elem (right face):  RHS[v][l][k] -= (2/dx) PhiR[k] * sum_q w_q Phi[q][l] F*(q)
//   Right elem (left face):  RHS[v][l][k] += (2/dx) PhiL[k] * sum_q w_q Phi[q][l] F*(q)
//
// Horizontal face (n = (0,1)):
//   Bottom elem (top face):  RHS[v][l][k] -= (2/dy) PhiR[l] * sum_p w_p Phi[p][k] G*(p)
//   Top elem (bottom face):  RHS[v][l][k] += (2/dy) PhiL[l] * sum_p w_p Phi[p][k] G*(p)
// ---------------------------------------------------------------------------
void surfaceIntegral(const double* Q, double* RHS,
                     int Np1, int Nq,
                     const double* Phi,
                     const double* PhiL, const double* PhiR,
                     const double* wq,
                     int Nx, int Ny, double dx, double dy) {

    int Np2 = Np1 * Np1;
    double sx = 2.0 / dx;
    double sy = 2.0 / dy;

    std::vector<double> uL_face(4 * Nq), uR_face(4 * Nq);
    std::vector<double> cL(Np1), cR(Np1);
    std::vector<double> nflux_face(4 * Nq);
    std::vector<double> f_proj(Np1);

    // --- Vertical faces (normal in x-direction) --------------------------
    for (int ey = 0; ey < Ny; ++ey) {
        for (int iface = 0; iface < Nx; ++iface) {
            int ex_L = (iface - 1 + Nx) % Nx;
            int ex_R = iface;
            int elem_L = ey * Nx + ex_L;
            int elem_R = ey * Nx + ex_R;

            // Compute face states at GL eta-points
            for (int v = 0; v < 4; ++v) {
                // Left element at xi=+1: c_l = sum_k PhiR[k] * Q[v][l][k]
                for (int l = 0; l < Np1; ++l) {
                    double s = 0.0;
                    for (int k = 0; k < Np1; ++k)
                        s += PhiR[k] * Q[elem_L * 4 * Np2 + v * Np2 + l * Np1 + k];
                    cL[l] = s;
                }
                // u_L(eta_q) = sum_l Phi[q][l] * c_l
                for (int q = 0; q < Nq; ++q) {
                    double s = 0.0;
                    for (int l = 0; l < Np1; ++l)
                        s += Phi[q * Np1 + l] * cL[l];
                    uL_face[v * Nq + q] = s;
                }

                // Right element at xi=-1: c_l = sum_k PhiL[k] * Q[v][l][k]
                for (int l = 0; l < Np1; ++l) {
                    double s = 0.0;
                    for (int k = 0; k < Np1; ++k)
                        s += PhiL[k] * Q[elem_R * 4 * Np2 + v * Np2 + l * Np1 + k];
                    cR[l] = s;
                }
                for (int q = 0; q < Nq; ++q) {
                    double s = 0.0;
                    for (int l = 0; l < Np1; ++l)
                        s += Phi[q * Np1 + l] * cR[l];
                    uR_face[v * Nq + q] = s;
                }
            }

            // Compute Roe flux at each GL face point
            for (int q = 0; q < Nq; ++q) {
                double qL[4], qR[4], nf[4];
                for (int v = 0; v < 4; ++v) {
                    qL[v] = uL_face[v * Nq + q];
                    qR[v] = uR_face[v * Nq + q];
                }
                roeFlux(qL, qR, 1.0, 0.0, nf);
                for (int v = 0; v < 4; ++v)
                    nflux_face[v * Nq + q] = nf[v];
            }

            // Project and scatter to both elements
            for (int v = 0; v < 4; ++v) {
                // f_l = sum_q w_q * Phi[q][l] * nflux[v][q]
                for (int l = 0; l < Np1; ++l) {
                    double s = 0.0;
                    for (int q = 0; q < Nq; ++q)
                        s += wq[q] * Phi[q * Np1 + l] * nflux_face[v * Nq + q];
                    f_proj[l] = s;
                }

                // Left element (right face): RHS -= sx * PhiR[k] * f_l
                for (int l = 0; l < Np1; ++l) {
                    for (int k = 0; k < Np1; ++k)
                        RHS[elem_L * 4 * Np2 + v * Np2 + l * Np1 + k] -=
                            sx * PhiR[k] * f_proj[l];
                }

                // Right element (left face): RHS += sx * PhiL[k] * f_l
                for (int l = 0; l < Np1; ++l) {
                    for (int k = 0; k < Np1; ++k)
                        RHS[elem_R * 4 * Np2 + v * Np2 + l * Np1 + k] +=
                            sx * PhiL[k] * f_proj[l];
                }
            }
        }
    }

    // --- Horizontal faces (normal in y-direction) ------------------------
    for (int ex = 0; ex < Nx; ++ex) {
        for (int jface = 0; jface < Ny; ++jface) {
            int ey_B = (jface - 1 + Ny) % Ny;
            int ey_T = jface;
            int elem_B = ey_B * Nx + ex;
            int elem_T = ey_T * Nx + ex;

            // Compute face states at GL xi-points
            for (int v = 0; v < 4; ++v) {
                // Bottom element at eta=+1: c_k = sum_l PhiR[l] * Q[v][l][k]
                for (int k = 0; k < Np1; ++k) {
                    double s = 0.0;
                    for (int l = 0; l < Np1; ++l)
                        s += PhiR[l] * Q[elem_B * 4 * Np2 + v * Np2 + l * Np1 + k];
                    cL[k] = s;
                }
                // u_B(xi_p) = sum_k Phi[p][k] * c_k
                for (int p = 0; p < Nq; ++p) {
                    double s = 0.0;
                    for (int k = 0; k < Np1; ++k)
                        s += Phi[p * Np1 + k] * cL[k];
                    uL_face[v * Nq + p] = s;
                }

                // Top element at eta=-1: c_k = sum_l PhiL[l] * Q[v][l][k]
                for (int k = 0; k < Np1; ++k) {
                    double s = 0.0;
                    for (int l = 0; l < Np1; ++l)
                        s += PhiL[l] * Q[elem_T * 4 * Np2 + v * Np2 + l * Np1 + k];
                    cR[k] = s;
                }
                for (int p = 0; p < Nq; ++p) {
                    double s = 0.0;
                    for (int k = 0; k < Np1; ++k)
                        s += Phi[p * Np1 + k] * cR[k];
                    uR_face[v * Nq + p] = s;
                }
            }

            // Compute Roe flux at each GL face point
            for (int p = 0; p < Nq; ++p) {
                double qB[4], qT[4], nf[4];
                for (int v = 0; v < 4; ++v) {
                    qB[v] = uL_face[v * Nq + p];
                    qT[v] = uR_face[v * Nq + p];
                }
                roeFlux(qB, qT, 0.0, 1.0, nf);
                for (int v = 0; v < 4; ++v)
                    nflux_face[v * Nq + p] = nf[v];
            }

            // Project and scatter to both elements
            for (int v = 0; v < 4; ++v) {
                // f_k = sum_p w_p * Phi[p][k] * nflux[v][p]
                for (int k = 0; k < Np1; ++k) {
                    double s = 0.0;
                    for (int p = 0; p < Nq; ++p)
                        s += wq[p] * Phi[p * Np1 + k] * nflux_face[v * Nq + p];
                    f_proj[k] = s;
                }

                // Bottom element (top face): RHS -= sy * PhiR[l] * f_k
                for (int l = 0; l < Np1; ++l) {
                    for (int k = 0; k < Np1; ++k)
                        RHS[elem_B * 4 * Np2 + v * Np2 + l * Np1 + k] -=
                            sy * PhiR[l] * f_proj[k];
                }

                // Top element (bottom face): RHS += sy * PhiL[l] * f_k
                for (int l = 0; l < Np1; ++l) {
                    for (int k = 0; k < Np1; ++k)
                        RHS[elem_T * 4 * Np2 + v * Np2 + l * Np1 + k] +=
                            sy * PhiL[l] * f_proj[k];
                }
            }
        }
    }
}
