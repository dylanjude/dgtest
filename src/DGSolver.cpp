#include "DGSolver.hpp"
#include "Basis.hpp"
#include "Euler.hpp"
#include <cmath>
#include <algorithm>
#include <cstdio>

#ifndef DG2D_OKL_DIR
#define DG2D_OKL_DIR "."
#endif

DGSolver::DGSolver(int Nx_, int Ny_, int P_,
                   double xmin_, double xmax_, double ymin_, double ymax_,
                   const std::string& deviceMode)
    : Nx(Nx_), Ny(Ny_), P(P_),
      xmin(xmin_), xmax(xmax_), ymin(ymin_), ymax(ymax_) {
    Np1 = P + 1;
    Np2 = Np1 * Np1;
    dx = (xmax - xmin) / Nx;
    dy = (ymax - ymin) / Ny;
    Nelements = Nx * Ny;
    totalDOF = Nelements * 4 * Np2;

    // GL quadrature nodes and weights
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

    // Host arrays
    Q.resize(totalDOF, 0.0);
    RHS.resize(totalDOF, 0.0);

    // Setup OCCA device
    device.setup(deviceMode);
    std::printf("  OCCA device: %s\n", device.mode().c_str());

    // Allocate device memory
    o_Q    = device.malloc<double>(totalDOF);
    o_RHS  = device.malloc<double>(totalDOF);
    o_Qtmp = device.malloc<double>(totalDOF);
    o_k1   = device.malloc<double>(totalDOF);
    o_k2   = device.malloc<double>(totalDOF);
    o_k3   = device.malloc<double>(totalDOF);
    o_k4   = device.malloc<double>(totalDOF);

    o_Phi  = device.malloc<double>(Nq * Np1);
    o_dPhi = device.malloc<double>(Nq * Np1);
    o_PhiL = device.malloc<double>(Np1);
    o_PhiR = device.malloc<double>(Np1);
    o_wq   = device.malloc<double>(Nq);
    o_elemMaxS = device.malloc<double>(Nelements);

    // Copy constant data to device
    o_Phi.copyFrom(Phi.data());
    o_dPhi.copyFrom(dPhi.data());
    o_PhiL.copyFrom(PhiL.data());
    o_PhiR.copyFrom(PhiR.data());
    o_wq.copyFrom(weights_q.data());
    
    // Build OKL kernels with compile-time defines
    int Nq2 = Nq * Nq;
    occa::json props;
    props["defines/p_Np1"] = Np1;
    props["defines/p_Nq"]  = Nq;
    props["defines/p_Np2"] = Np2;
    props["defines/p_Nq2"] = Nq2;
    props["defines/p_Nfields"] = 4;
    props["defines/p_gamma"] = euler::gamma_;
    props["defines/p_surfBlock"] = std::max(Nq, Np2);
    occa::json includePaths;
    includePaths.asArray();
    includePaths += std::string(DG2D_OKL_DIR);
    props["okl/include_paths"] = includePaths;

    std::string oklDir = std::string(DG2D_OKL_DIR) + "/";
    std::printf("oklfiles read from: %s\n", oklDir.c_str());

    volumeK       = device.buildKernel(oklDir + "volumeKernel.okl", "volumeKernel", props);
    surfaceK      = device.buildKernel(oklDir + "surfaceKernel.okl", "surfaceKernel", props);
    maxWavespeedK = device.buildKernel(oklDir + "maxWavespeedKernel.okl", "maxWavespeedKernel", props);
    zeroK         = device.buildKernel(oklDir + "rkKernels.okl", "zeroKernel", props);
    rkStageK      = device.buildKernel(oklDir + "rkKernels.okl", "rkStageKernel", props);
    rkFinalK      = device.buildKernel(oklDir + "rkKernels.okl", "rkFinalKernel", props);

    // Initialize timers
    timers.setDevice(device);

    std::printf("\ndone construct!\n");

}

int DGSolver::idx(int ex, int ey, int var, int l, int k) const {
    int elem = ey * Nx + ex;
    return elem * 4 * Np2 + var * Np2 + l * Np1 + k;
}

void DGSolver::setInitialCondition(StateFunc func) {
    // L2-project initial condition onto modal basis using GL quadrature (host-side)
    std::vector<double> fval(4 * Nq * Nq);
    std::vector<double> temp(Nq * Np1);

    for (int ey = 0; ey < Ny; ++ey) {
        for (int ex = 0; ex < Nx; ++ex) {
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

            for (int v = 0; v < 4; ++v) {
                for (int q = 0; q < Nq; ++q) {
                    for (int k = 0; k < Np1; ++k) {
                        double s = 0.0;
                        for (int p = 0; p < Nq; ++p)
                            s += weights_q[p] * Phi[p * Np1 + k] * fval[v * Nq * Nq + q * Nq + p];
                        temp[q * Np1 + k] = s;
                    }
                }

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

    // Copy to device
    o_Q.copyFrom(Q.data());
}

void DGSolver::computeRHS() {
    double sx = 2.0 / dx;
    double sy = 2.0 / dy;

    zeroK(totalDOF, o_RHS);

    timers.tick("volume");
    volumeK(Nelements, sx, sy, o_Q, o_Phi, o_dPhi, o_wq, o_RHS);
    timers.tock("volume");

    timers.tick("surface");
    surfaceK(Nelements, Nx, Ny, sx, sy, o_Q, o_Phi, o_PhiL, o_PhiR, o_wq, o_RHS);
    timers.tock("surface");
}

void DGSolver::timeStep(double dt) {
    // RK4 stages on device
    // k1: RHS(Q), k1 = dt*RHS, Qtmp = Q + 0.5*k1
    computeRHS();
    timers.tick("rkUpdate");
    rkStageK(totalDOF, dt, 0.5, o_Q, o_RHS, o_Qtmp, o_k1);
    timers.tock("rkUpdate");

    // k2: RHS(Qtmp), k2 = dt*RHS, Qtmp = Q + 0.5*k2
    std::swap(o_Q, o_Qtmp);
    computeRHS();
    std::swap(o_Q, o_Qtmp);
    timers.tick("rkUpdate");
    rkStageK(totalDOF, dt, 0.5, o_Q, o_RHS, o_Qtmp, o_k2);
    timers.tock("rkUpdate");

    // k3: RHS(Qtmp), k3 = dt*RHS, Qtmp = Q + k3
    std::swap(o_Q, o_Qtmp);
    computeRHS();
    std::swap(o_Q, o_Qtmp);
    timers.tick("rkUpdate");
    rkStageK(totalDOF, dt, 1.0, o_Q, o_RHS, o_Qtmp, o_k3);
    timers.tock("rkUpdate");

    // k4: RHS(Qtmp), k4 = dt*RHS
    std::swap(o_Q, o_Qtmp);
    computeRHS();
    std::swap(o_Q, o_Qtmp);
    timers.tick("rkUpdate");
    rkStageK(totalDOF, dt, 0.0, o_Q, o_RHS, o_Qtmp, o_k4);
    timers.tock("rkUpdate");

    // Final update: Q += (k1 + 2*k2 + 2*k3 + k4) / 6
    timers.tick("rkUpdate");
    rkFinalK(totalDOF, o_Q, o_k1, o_k2, o_k3, o_k4);
    timers.tock("rkUpdate");
}

double DGSolver::maxWavespeed() {
    timers.tick("maxWavespeed");
    maxWavespeedK(Nelements, o_Q, o_Phi, o_elemMaxS);
    timers.tock("maxWavespeed");

    // Copy per-element max wavespeeds to host and reduce
    std::vector<double> elemMaxS(Nelements);
    o_elemMaxS.copyTo(elemMaxS.data());

    double maxS = 0.0;
    for (int e = 0; e < Nelements; ++e)
        maxS = std::max(maxS, elemMaxS[e]);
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

    timers.summary();
}

double DGSolver::computeL2Error(StateFunc exact, int var) {
    // Copy Q back to host
    o_Q.copyTo(Q.data());

    double err2 = 0.0;
    std::vector<double> temp(Nq * Np1);

    for (int ey = 0; ey < Ny; ++ey) {
        for (int ex = 0; ex < Nx; ++ex) {
            for (int q = 0; q < Nq; ++q) {
                for (int k = 0; k < Np1; ++k) {
                    double s = 0.0;
                    for (int l = 0; l < Np1; ++l)
                        s += Phi[q * Np1 + l] * Q[idx(ex, ey, var, l, k)];
                    temp[q * Np1 + k] = s;
                }
            }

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
