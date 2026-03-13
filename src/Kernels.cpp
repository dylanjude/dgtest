#include "Kernels.hpp"
#include "Euler.hpp"
#include <cmath>
#include <algorithm>
#include <vector>

// Index into modal coefficient array: Q[elem][var][m][l][k]
// elem = ez*Nx*Ny + ey*Nx + ex, var=0..4, m,l,k=0..Np1-1
static inline int idx(int ex, int ey, int ez, int var, int m, int l, int k, int Nx, int Ny, int Np1) {
    int Np2 = Np1 * Np1;
    int Np = Np1 * Np2;
    int elem = ez * Nx * Ny + ey * Nx + ex;
    return elem * 5 * Np + var * Np + m * Np2 + l * Np1 + k;
}

void roeFlux(const double* qL, const double* qR, double nx, double ny, double nz, double* flux) {
    constexpr double gam = euler::gamma_;

    double rhoL = qL[0], uL = qL[1] / rhoL, vL = qL[2] / rhoL, wL = qL[3] / rhoL, EL = qL[4];
    double pL = (gam - 1.0) * (EL - 0.5 * rhoL * (uL * uL + vL * vL + wL * wL));
    double HL = (EL + pL) / rhoL;

    double rhoR = qR[0], uR = qR[1] / rhoR, vR = qR[2] / rhoR, wR = qR[3] / rhoR, ER = qR[4];
    double pR = (gam - 1.0) * (ER - 0.5 * rhoR * (uR * uR + vR * vR + wR * wR));
    double HR = (ER + pR) / rhoR;

    double sqrtRhoL = std::sqrt(rhoL);
    double sqrtRhoR = std::sqrt(rhoR);
    double denom = sqrtRhoL + sqrtRhoR;

    double u_hat = (sqrtRhoL * uL + sqrtRhoR * uR) / denom;
    double v_hat = (sqrtRhoL * vL + sqrtRhoR * vR) / denom;
    double w_hat = (sqrtRhoL * wL + sqrtRhoR * wR) / denom;
    double H_hat = (sqrtRhoL * HL + sqrtRhoR * HR) / denom;
    double q2 = u_hat * u_hat + v_hat * v_hat + w_hat * w_hat;
    double a_hat = std::sqrt((gam - 1.0) * (H_hat - 0.5 * q2));

    double Vn_hat = u_hat * nx + v_hat * ny + w_hat * nz;
    double VnL = uL * nx + vL * ny + wL * nz;
    double VnR = uR * nx + vR * ny + wR * nz;

    double lam1 = Vn_hat - a_hat;
    double lam2 = Vn_hat;
    double lam5 = Vn_hat + a_hat;

    double eps = 0.1 * a_hat;
    auto fix = [&](double lam) -> double {
        return (std::abs(lam) < eps) ? (lam * lam + eps * eps) / (2.0 * eps) : std::abs(lam);
    };
    lam1 = fix(lam1);
    lam2 = fix(lam2);
    lam5 = fix(lam5);

    double drho = rhoR - rhoL;
    double du   = uR - uL;
    double dv   = vR - vL;
    double dw   = wR - wL;
    double dp   = pR - pL;
    double dVn  = VnR - VnL;

    double rho_hat = sqrtRhoL * sqrtRhoR;
    double w1 = (dp - rho_hat * a_hat * dVn) / (2.0 * a_hat * a_hat);
    double w5 = (dp + rho_hat * a_hat * dVn) / (2.0 * a_hat * a_hat);
    double w2 = drho - dp / (a_hat * a_hat);

    // Tangential velocity jump
    double dut_x = du - dVn * nx;
    double dut_y = dv - dVn * ny;
    double dut_z = dw - dVn * nz;
    double udut = u_hat * dut_x + v_hat * dut_y + w_hat * dut_z;

    // Physical fluxes
    double fxL[5], fyL[5], fzL[5], fxR[5], fyR[5], fzR[5];
    euler::flux(qL, fxL, fyL, fzL);
    euler::flux(qR, fxR, fyR, fzR);

    double FL[5], FR[5];
    for (int k = 0; k < 5; ++k) {
        FL[k] = fxL[k] * nx + fyL[k] * ny + fzL[k] * nz;
        FR[k] = fxR[k] * nx + fyR[k] * ny + fzR[k] * nz;
    }

    // Dissipation
    double diss[5];
    diss[0] = lam1 * w1 + lam2 * w2 + lam5 * w5;
    diss[1] = lam1 * w1 * (u_hat - a_hat * nx) + lam2 * (w2 * u_hat + rho_hat * dut_x)
            + lam5 * w5 * (u_hat + a_hat * nx);
    diss[2] = lam1 * w1 * (v_hat - a_hat * ny) + lam2 * (w2 * v_hat + rho_hat * dut_y)
            + lam5 * w5 * (v_hat + a_hat * ny);
    diss[3] = lam1 * w1 * (w_hat - a_hat * nz) + lam2 * (w2 * w_hat + rho_hat * dut_z)
            + lam5 * w5 * (w_hat + a_hat * nz);
    diss[4] = lam1 * w1 * (H_hat - a_hat * Vn_hat) + lam2 * (w2 * 0.5 * q2 + rho_hat * udut)
            + lam5 * w5 * (H_hat + a_hat * Vn_hat);

    for (int k = 0; k < 5; ++k) {
        flux[k] = 0.5 * (FL[k] + FR[k] - diss[k]);
    }
}

void volumeIntegral(const double* Q, double* RHS,
                    int Np1, int Nq,
                    const double* Phi, const double* dPhi,
                    const double* wq,
                    int Nx, int Ny, int Nz,
                    double dx, double dy, double dz) {

    int Np2 = Np1 * Np1;
    int Np = Np1 * Np2;
    int Nq2 = Nq * Nq;
    int Nq3 = Nq * Nq2;
    double sx = 2.0 / dx;
    double sy = 2.0 / dy;
    double sz = 2.0 / dz;

    std::vector<double> uph(5 * Nq3);
    std::vector<double> Fx(5 * Nq3), Fy(5 * Nq3), Fz(5 * Nq3);

    for (int ez = 0; ez < Nz; ++ez) {
    for (int ey = 0; ey < Ny; ++ey) {
    for (int ex = 0; ex < Nx; ++ex) {
        int elem = ez * Nx * Ny + ey * Nx + ex;
        const double* Qe = Q + elem * 5 * Np;
        double* Re = RHS + elem * 5 * Np;

        // Forward transform: modal -> physical at Nq^3
        for (int v = 0; v < 5; ++v) {
            for (int r = 0; r < Nq; ++r) {
            for (int q = 0; q < Nq; ++q) {
            for (int p = 0; p < Nq; ++p) {
                double val = 0.0;
                for (int k = 0; k < Np1; ++k) {
                    double t2 = 0.0;
                    for (int l = 0; l < Np1; ++l) {
                        double t1 = 0.0;
                        for (int m = 0; m < Np1; ++m)
                            t1 += Phi[r * Np1 + m] * Qe[v * Np + m * Np2 + l * Np1 + k];
                        t2 += Phi[q * Np1 + l] * t1;
                    }
                    val += Phi[p * Np1 + k] * t2;
                }
                uph[v * Nq3 + r * Nq2 + q * Nq + p] = val;
            }}}
        }

        // Evaluate fluxes
        for (int n = 0; n < Nq3; ++n) {
            double qloc[5], fx[5], fy[5], fz[5];
            for (int v = 0; v < 5; ++v)
                qloc[v] = uph[v * Nq3 + n];
            euler::flux(qloc, fx, fy, fz);
            for (int v = 0; v < 5; ++v) {
                Fx[v * Nq3 + n] = fx[v];
                Fy[v * Nq3 + n] = fy[v];
                Fz[v * Nq3 + n] = fz[v];
            }
        }

        // Backward transform
        for (int v = 0; v < 5; ++v) {
            for (int m = 0; m < Np1; ++m) {
            for (int l = 0; l < Np1; ++l) {
            for (int k = 0; k < Np1; ++k) {
                double vol_x = 0.0, vol_y = 0.0, vol_z = 0.0;
                for (int rr = 0; rr < Nq; ++rr) {
                    double Bx = 0.0, By = 0.0, Bz = 0.0;
                    for (int qq = 0; qq < Nq; ++qq) {
                        double Ax = 0.0, Ay = 0.0, Az = 0.0;
                        for (int pp = 0; pp < Nq; ++pp) {
                            int ijk = rr * Nq2 + qq * Nq + pp;
                            Ax += wq[pp] * dPhi[pp * Np1 + k] * Fx[v * Nq3 + ijk];
                            Ay += wq[pp] *  Phi[pp * Np1 + k] * Fy[v * Nq3 + ijk];
                            Az += wq[pp] *  Phi[pp * Np1 + k] * Fz[v * Nq3 + ijk];
                        }
                        Bx += wq[qq] *  Phi[qq * Np1 + l] * Ax;
                        By += wq[qq] * dPhi[qq * Np1 + l] * Ay;
                        Bz += wq[qq] *  Phi[qq * Np1 + l] * Az;
                    }
                    vol_x += wq[rr] *  Phi[rr * Np1 + m] * Bx;
                    vol_y += wq[rr] *  Phi[rr * Np1 + m] * By;
                    vol_z += wq[rr] * dPhi[rr * Np1 + m] * Bz;
                }
                Re[v * Np + m * Np2 + l * Np1 + k] += sx * vol_x + sy * vol_y + sz * vol_z;
            }}}
        }
    }}}
}

void surfaceIntegral(const double* Q, double* RHS,
                     int Np1, int Nq,
                     const double* Phi,
                     const double* PhiL, const double* PhiR,
                     const double* wq,
                     int Nx, int Ny, int Nz,
                     double dx, double dy, double dz) {

    int Np2 = Np1 * Np1;
    int Np = Np1 * Np2;
    int Nq2 = Nq * Nq;
    double sx = 2.0 / dx;
    double sy = 2.0 / dy;
    double sz = 2.0 / dz;

    std::vector<double> uL_face(5 * Nq2), uR_face(5 * Nq2);
    std::vector<double> nflux_face(5 * Nq2);
    std::vector<double> f_proj(Np2);

    // Helper: reconstruct face state with boundary eval on one direction and Phi on two others
    // For x-faces: boundary on xi (k), tangent on (eta=l, zeta=m) -> face quad (fp, fq)
    auto reconstruct_x = [&](const double* Qe, const double* PhiBnd, double* uface) {
        for (int v = 0; v < 5; ++v) {
            for (int fq = 0; fq < Nq; ++fq) {     // zeta quad
                for (int fp = 0; fp < Nq; ++fp) {  // eta quad
                    double val = 0.0;
                    for (int m = 0; m < Np1; ++m) {
                        double tmp = 0.0;
                        for (int l = 0; l < Np1; ++l) {
                            double c = 0.0;
                            for (int k = 0; k < Np1; ++k)
                                c += PhiBnd[k] * Qe[v * Np + m * Np2 + l * Np1 + k];
                            tmp += Phi[fp * Np1 + l] * c;
                        }
                        val += Phi[fq * Np1 + m] * tmp;
                    }
                    uface[v * Nq2 + fq * Nq + fp] = val;
                }
            }
        }
    };

    auto reconstruct_y = [&](const double* Qe, const double* PhiBnd, double* uface) {
        for (int v = 0; v < 5; ++v) {
            for (int fq = 0; fq < Nq; ++fq) {     // zeta quad
                for (int fp = 0; fp < Nq; ++fp) {  // xi quad
                    double val = 0.0;
                    for (int m = 0; m < Np1; ++m) {
                        double tmp = 0.0;
                        for (int k = 0; k < Np1; ++k) {
                            double c = 0.0;
                            for (int l = 0; l < Np1; ++l)
                                c += PhiBnd[l] * Qe[v * Np + m * Np2 + l * Np1 + k];
                            tmp += Phi[fp * Np1 + k] * c;
                        }
                        val += Phi[fq * Np1 + m] * tmp;
                    }
                    uface[v * Nq2 + fq * Nq + fp] = val;
                }
            }
        }
    };

    auto reconstruct_z = [&](const double* Qe, const double* PhiBnd, double* uface) {
        for (int v = 0; v < 5; ++v) {
            for (int fq = 0; fq < Nq; ++fq) {     // eta quad
                for (int fp = 0; fp < Nq; ++fp) {  // xi quad
                    double val = 0.0;
                    for (int l = 0; l < Np1; ++l) {
                        double tmp = 0.0;
                        for (int k = 0; k < Np1; ++k) {
                            double c = 0.0;
                            for (int m = 0; m < Np1; ++m)
                                c += PhiBnd[m] * Qe[v * Np + m * Np2 + l * Np1 + k];
                            tmp += Phi[fp * Np1 + k] * c;
                        }
                        val += Phi[fq * Np1 + l] * tmp;
                    }
                    uface[v * Nq2 + fq * Nq + fp] = val;
                }
            }
        }
    };

    // Helper: scatter flux to RHS for x-face
    auto scatter_x = [&](double* Re, const double* PhiBnd, double sign) {
        for (int v = 0; v < 5; ++v) {
            for (int m = 0; m < Np1; ++m) {
            for (int l = 0; l < Np1; ++l) {
                double f1 = 0.0;
                for (int fq = 0; fq < Nq; ++fq) {
                    double f0 = 0.0;
                    for (int fp = 0; fp < Nq; ++fp)
                        f0 += wq[fp] * Phi[fp * Np1 + l] * nflux_face[v * Nq2 + fq * Nq + fp];
                    f1 += wq[fq] * Phi[fq * Np1 + m] * f0;
                }
                for (int k = 0; k < Np1; ++k)
                    Re[v * Np + m * Np2 + l * Np1 + k] += sign * sx * PhiBnd[k] * f1;
            }}
        }
    };

    auto scatter_y = [&](double* Re, const double* PhiBnd, double sign) {
        for (int v = 0; v < 5; ++v) {
            for (int m = 0; m < Np1; ++m) {
            for (int k = 0; k < Np1; ++k) {
                double f1 = 0.0;
                for (int fq = 0; fq < Nq; ++fq) {
                    double f0 = 0.0;
                    for (int fp = 0; fp < Nq; ++fp)
                        f0 += wq[fp] * Phi[fp * Np1 + k] * nflux_face[v * Nq2 + fq * Nq + fp];
                    f1 += wq[fq] * Phi[fq * Np1 + m] * f0;
                }
                for (int l = 0; l < Np1; ++l)
                    Re[v * Np + m * Np2 + l * Np1 + k] += sign * sy * PhiBnd[l] * f1;
            }}
        }
    };

    auto scatter_z = [&](double* Re, const double* PhiBnd, double sign) {
        for (int v = 0; v < 5; ++v) {
            for (int l = 0; l < Np1; ++l) {
            for (int k = 0; k < Np1; ++k) {
                double f1 = 0.0;
                for (int fq = 0; fq < Nq; ++fq) {
                    double f0 = 0.0;
                    for (int fp = 0; fp < Nq; ++fp)
                        f0 += wq[fp] * Phi[fp * Np1 + k] * nflux_face[v * Nq2 + fq * Nq + fp];
                    f1 += wq[fq] * Phi[fq * Np1 + l] * f0;
                }
                for (int m = 0; m < Np1; ++m)
                    Re[v * Np + m * Np2 + l * Np1 + k] += sign * sz * PhiBnd[m] * f1;
            }}
        }
    };

    // X-faces
    for (int ez = 0; ez < Nz; ++ez) {
    for (int ey = 0; ey < Ny; ++ey) {
    for (int iface = 0; iface < Nx; ++iface) {
        int ex_L = (iface - 1 + Nx) % Nx;
        int ex_R = iface;
        int elem_L = ez * Nx * Ny + ey * Nx + ex_L;
        int elem_R = ez * Nx * Ny + ey * Nx + ex_R;

        reconstruct_x(Q + elem_L * 5 * Np, PhiR, uL_face.data());
        reconstruct_x(Q + elem_R * 5 * Np, PhiL, uR_face.data());

        for (int n = 0; n < Nq2; ++n) {
            double qL[5], qR[5], nf[5];
            for (int v = 0; v < 5; ++v) {
                qL[v] = uL_face[v * Nq2 + n];
                qR[v] = uR_face[v * Nq2 + n];
            }
            roeFlux(qL, qR, 1.0, 0.0, 0.0, nf);
            for (int v = 0; v < 5; ++v)
                nflux_face[v * Nq2 + n] = nf[v];
        }

        scatter_x(RHS + elem_L * 5 * Np, PhiR, -1.0);
        scatter_x(RHS + elem_R * 5 * Np, PhiL,  1.0);
    }}}

    // Y-faces
    for (int ez = 0; ez < Nz; ++ez) {
    for (int ex = 0; ex < Nx; ++ex) {
    for (int jface = 0; jface < Ny; ++jface) {
        int ey_B = (jface - 1 + Ny) % Ny;
        int ey_T = jface;
        int elem_B = ez * Nx * Ny + ey_B * Nx + ex;
        int elem_T = ez * Nx * Ny + ey_T * Nx + ex;

        reconstruct_y(Q + elem_B * 5 * Np, PhiR, uL_face.data());
        reconstruct_y(Q + elem_T * 5 * Np, PhiL, uR_face.data());

        for (int n = 0; n < Nq2; ++n) {
            double qB[5], qT[5], nf[5];
            for (int v = 0; v < 5; ++v) {
                qB[v] = uL_face[v * Nq2 + n];
                qT[v] = uR_face[v * Nq2 + n];
            }
            roeFlux(qB, qT, 0.0, 1.0, 0.0, nf);
            for (int v = 0; v < 5; ++v)
                nflux_face[v * Nq2 + n] = nf[v];
        }

        scatter_y(RHS + elem_B * 5 * Np, PhiR, -1.0);
        scatter_y(RHS + elem_T * 5 * Np, PhiL,  1.0);
    }}}

    // Z-faces
    for (int ey = 0; ey < Ny; ++ey) {
    for (int ex = 0; ex < Nx; ++ex) {
    for (int kface = 0; kface < Nz; ++kface) {
        int ez_B = (kface - 1 + Nz) % Nz;
        int ez_T = kface;
        int elem_B = ez_B * Nx * Ny + ey * Nx + ex;
        int elem_T = ez_T * Nx * Ny + ey * Nx + ex;

        reconstruct_z(Q + elem_B * 5 * Np, PhiR, uL_face.data());
        reconstruct_z(Q + elem_T * 5 * Np, PhiL, uR_face.data());

        for (int n = 0; n < Nq2; ++n) {
            double qB[5], qT[5], nf[5];
            for (int v = 0; v < 5; ++v) {
                qB[v] = uL_face[v * Nq2 + n];
                qT[v] = uR_face[v * Nq2 + n];
            }
            roeFlux(qB, qT, 0.0, 0.0, 1.0, nf);
            for (int v = 0; v < 5; ++v)
                nflux_face[v * Nq2 + n] = nf[v];
        }

        scatter_z(RHS + elem_B * 5 * Np, PhiR, -1.0);
        scatter_z(RHS + elem_T * 5 * Np, PhiL,  1.0);
    }}}
}
