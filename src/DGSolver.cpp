#include "DGSolver.hpp"
#include "Basis.hpp"
#include "Euler.hpp"
#include "Kernels.hpp"
#include <cmath>
#include <algorithm>
#include <cstdio>

DGSolver::DGSolver(int Nx_, int Ny_, int P_,
                   double xmin_, double xmax_, double ymin_, double ymax_)
    : Nx(Nx_), Ny(Ny_), P(P_),
      xmin(xmin_), xmax(xmax_), ymin(ymin_), ymax(ymax_) {
    Np1 = P + 1;
    Np2 = Np1 * Np1;
    dx = (xmax - xmin) / Nx;
    dy = (ymax - ymin) / Ny;

    totalDOF = Nx * Ny * 4 * Np2;

    // GL quadrature nodes and weights (for over-integration)
    Nq = (int)std::ceil(3.0 * Np1 / 2.0);
    basis::glNodesWeights(Nq, nodes_q, weights_q);

    // Modal basis operators at GL quadrature points
    basis::modalBasisAndDerivMatrix(Np1, Nq, nodes_q.data(), Phi, dPhi);

    // Modal basis at element boundaries
    PhiL.resize(Np1);
    PhiR.resize(Np1);
    for (int k = 0; k < Np1; ++k) {
        double phi, dphi;
        basis::legendreNorm(k, -1.0, phi, dphi);
        PhiL[k] = phi;
        basis::legendreNorm(k, 1.0, phi, dphi);
        PhiR[k] = phi;
    }

    Q.resize(totalDOF, 0.0);
    RHS.resize(totalDOF, 0.0);
    Qtmp.resize(totalDOF, 0.0);
    k1.resize(totalDOF, 0.0);
    k2.resize(totalDOF, 0.0);
    k3.resize(totalDOF, 0.0);
    k4.resize(totalDOF, 0.0);
}

int DGSolver::idx(int ex, int ey, int var, int l, int k) const {
    int elem = ey * Nx + ex;
    return elem * 4 * Np2 + var * Np2 + l * Np1 + k;
}

void DGSolver::setInitialCondition(StateFunc func) {
    // L2-project initial condition onto modal basis using GL quadrature:
    // q_hat[l][k] = sum_p sum_q w_p * w_q * phi_k(xi_p) * phi_l(eta_q) * f(x(xi_p), y(eta_q))
    std::vector<double> fval(4 * Nq * Nq);
    std::vector<double> temp(Nq * Np1);

    for (int ey = 0; ey < Ny; ++ey) {
        for (int ex = 0; ex < Nx; ++ex) {
            // Evaluate initial condition at GL x GL points
            for (int q = 0; q < Nq; ++q) {
                for (int p = 0; p < Nq; ++p) {
                    double x = xmin + ex * dx + 0.5 * dx * (1.0 + nodes_q[p]);
                    double y = ymin + ey * dy + 0.5 * dy * (1.0 + nodes_q[q]);
                    double qval[4];
                    func(x, y, qval);
                    for (int v = 0; v < 4; ++v)
                        fval[v * Nq * Nq + q * Nq + p] = qval[v];
                }
            }

            // Two-step tensor-product projection
            for (int v = 0; v < 4; ++v) {
                // Step 1: project in xi
                // temp[q][k] = sum_p w_p * Phi[p][k] * fval[v][q][p]
                for (int q = 0; q < Nq; ++q) {
                    for (int k = 0; k < Np1; ++k) {
                        double s = 0.0;
                        for (int p = 0; p < Nq; ++p)
                            s += weights_q[p] * Phi[p * Np1 + k] * fval[v * Nq * Nq + q * Nq + p];
                        temp[q * Np1 + k] = s;
                    }
                }

                // Step 2: project in eta
                // Q[v][l][k] = sum_q w_q * Phi[q][l] * temp[q][k]
                for (int l = 0; l < Np1; ++l) {
                    for (int k = 0; k < Np1; ++k) {
                        double s = 0.0;
                        for (int q = 0; q < Nq; ++q)
                            s += weights_q[q] * Phi[q * Np1 + l] * temp[q * Np1 + k];
                        Q[idx(ex, ey, v, l, k)] = s;
                    }
                }
            }
        }
    }
}

void DGSolver::computeRHS() {
    std::fill(RHS.begin(), RHS.end(), 0.0);
    volumeIntegral(Q.data(), RHS.data(), Np1, Nq,
                   Phi.data(), dPhi.data(), weights_q.data(),
                   Nx, Ny, dx, dy);
    surfaceIntegral(Q.data(), RHS.data(), Np1, Nq,
                    Phi.data(), PhiL.data(), PhiR.data(), weights_q.data(),
                    Nx, Ny, dx, dy);
}

void DGSolver::timeStep(double dt) {
    // Classical RK4
    // k1
    computeRHS();
    for (int i = 0; i < totalDOF; ++i) {
        k1[i] = dt * RHS[i];
        Qtmp[i] = Q[i] + 0.5 * k1[i];
    }

    // k2
    std::swap(Q, Qtmp);
    computeRHS();
    std::swap(Q, Qtmp);
    for (int i = 0; i < totalDOF; ++i) {
        k2[i] = dt * RHS[i];
        Qtmp[i] = Q[i] + 0.5 * k2[i];
    }

    // k3
    std::swap(Q, Qtmp);
    computeRHS();
    std::swap(Q, Qtmp);
    for (int i = 0; i < totalDOF; ++i) {
        k3[i] = dt * RHS[i];
        Qtmp[i] = Q[i] + k3[i];
    }

    // k4
    std::swap(Q, Qtmp);
    computeRHS();
    std::swap(Q, Qtmp);
    for (int i = 0; i < totalDOF; ++i) {
        k4[i] = dt * RHS[i];
        Q[i] += (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]) / 6.0;
    }
}

double DGSolver::maxWavespeed() const {
    double maxS = 0.0;
    std::vector<double> temp(Nq * Np1);
    std::vector<double> uph(4 * Nq * Nq);

    for (int ey = 0; ey < Ny; ++ey) {
        for (int ex = 0; ex < Nx; ++ex) {
            // Forward transform: modal -> physical at Nq x Nq GL points
            for (int v = 0; v < 4; ++v) {
                // Step 1: contract eta modes
                for (int q = 0; q < Nq; ++q) {
                    for (int k = 0; k < Np1; ++k) {
                        double s = 0.0;
                        for (int l = 0; l < Np1; ++l)
                            s += Phi[q * Np1 + l] * Q[idx(ex, ey, v, l, k)];
                        temp[q * Np1 + k] = s;
                    }
                }
                // Step 2: contract xi modes
                for (int q = 0; q < Nq; ++q) {
                    for (int p = 0; p < Nq; ++p) {
                        double s = 0.0;
                        for (int k = 0; k < Np1; ++k)
                            s += Phi[p * Np1 + k] * temp[q * Np1 + k];
                        uph[v * Nq * Nq + q * Nq + p] = s;
                    }
                }
            }

            for (int q = 0; q < Nq; ++q) {
                for (int p = 0; p < Nq; ++p) {
                    double qloc[4];
                    for (int v = 0; v < 4; ++v)
                        qloc[v] = uph[v * Nq * Nq + q * Nq + p];
                    maxS = std::max(maxS, euler::maxWavespeed(qloc));
                }
            }
        }
    }
    return maxS;
}

void DGSolver::run(double T, double CFL) {
    double t = 0.0;
    int step = 0;
    double h = std::min(dx, dy);

    while (t < T - 1e-14) {
        double S = maxWavespeed();
        double dt = CFL * h / (S * (2.0 * P + 1.0));
        if (t + dt > T) dt = T - t;

        timeStep(dt);
        t += dt;
        step++;

        if (step % 100 == 0) {
            std::printf("  step %d, t = %.6e, dt = %.6e\n", step, t, dt);
        }
    }
    std::printf("  Finished: %d steps, t = %.10e\n", step, t);
}

double DGSolver::computeL2Error(StateFunc exact, int var) const {
    double err2 = 0.0;
    std::vector<double> temp(Nq * Np1);

    for (int ey = 0; ey < Ny; ++ey) {
        for (int ex = 0; ex < Nx; ++ex) {
            // Forward transform for variable 'var'
            // Step 1: contract eta modes
            for (int q = 0; q < Nq; ++q) {
                for (int k = 0; k < Np1; ++k) {
                    double s = 0.0;
                    for (int l = 0; l < Np1; ++l)
                        s += Phi[q * Np1 + l] * Q[idx(ex, ey, var, l, k)];
                    temp[q * Np1 + k] = s;
                }
            }

            // Step 2: contract xi modes + compute error
            for (int q = 0; q < Nq; ++q) {
                for (int p = 0; p < Nq; ++p) {
                    double u_gl = 0.0;
                    for (int k = 0; k < Np1; ++k)
                        u_gl += Phi[p * Np1 + k] * temp[q * Np1 + k];

                    double x = xmin + ex * dx + 0.5 * dx * (1.0 + nodes_q[p]);
                    double y = ymin + ey * dy + 0.5 * dy * (1.0 + nodes_q[q]);

                    double q_exact[4];
                    exact(x, y, q_exact);
                    double diff = u_gl - q_exact[var];

                    double w = weights_q[p] * weights_q[q] * (dx * dy / 4.0);
                    err2 += diff * diff * w;
                }
            }
        }
    }
    return std::sqrt(err2);
}
