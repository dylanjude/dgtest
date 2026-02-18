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

    basis::gllNodesWeights(Np1, nodes, weights);
    basis::lagrangeDiffMatrix(Np1, nodes.data(), D);

    Q.resize(totalDOF, 0.0);
    RHS.resize(totalDOF, 0.0);
    Qtmp.resize(totalDOF, 0.0);
    k1.resize(totalDOF, 0.0);
    k2.resize(totalDOF, 0.0);
    k3.resize(totalDOF, 0.0);
    k4.resize(totalDOF, 0.0);
}

double DGSolver::physX(int ex, int i) const {
    double x0 = xmin + ex * dx;
    return x0 + 0.5 * dx * (1.0 + nodes[i]);
}

double DGSolver::physY(int ey, int j) const {
    double y0 = ymin + ey * dy;
    return y0 + 0.5 * dy * (1.0 + nodes[j]);
}

int DGSolver::idx(int ex, int ey, int var, int j, int i) const {
    int elem = ey * Nx + ex;
    return elem * 4 * Np2 + var * Np2 + j * Np1 + i;
}

void DGSolver::setInitialCondition(StateFunc func) {
    for (int ey = 0; ey < Ny; ++ey) {
        for (int ex = 0; ex < Nx; ++ex) {
            for (int j = 0; j < Np1; ++j) {
                for (int i = 0; i < Np1; ++i) {
                    double x = physX(ex, i);
                    double y = physY(ey, j);
                    double q[4];
                    func(x, y, q);
                    for (int v = 0; v < 4; ++v)
                        Q[idx(ex, ey, v, j, i)] = q[v];
                }
            }
        }
    }
}

void DGSolver::computeRHS() {
    std::fill(RHS.begin(), RHS.end(), 0.0);
    volumeIntegral(Q.data(), RHS.data(), Np1, D.data(), weights.data(), Nx, Ny, dx, dy);
    surfaceIntegral(Q.data(), RHS.data(), Np1, weights.data(), Nx, Ny, dx, dy);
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
    for (int ey = 0; ey < Ny; ++ey) {
        for (int ex = 0; ex < Nx; ++ex) {
            for (int j = 0; j < Np1; ++j) {
                for (int i = 0; i < Np1; ++i) {
                    double q[4];
                    for (int v = 0; v < 4; ++v)
                        q[v] = Q[idx(ex, ey, v, j, i)];
                    maxS = std::max(maxS, euler::maxWavespeed(q));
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
    double vol = 0.0;

    for (int ey = 0; ey < Ny; ++ey) {
        for (int ex = 0; ex < Nx; ++ex) {
            for (int j = 0; j < Np1; ++j) {
                for (int i = 0; i < Np1; ++i) {
                    double x = physX(ex, i);
                    double y = physY(ey, j);
                    double q_exact[4];
                    exact(x, y, q_exact);

                    double q_num = Q[idx(ex, ey, var, j, i)];
                    double diff = q_num - q_exact[var];

                    double w = weights[i] * weights[j] * (dx * dy / 4.0);
                    err2 += diff * diff * w;
                    vol += w;
                }
            }
        }
    }
    return std::sqrt(err2);
}
