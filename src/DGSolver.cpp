#include "DGSolver.hpp"
#include "Basis.hpp"
#include "Euler.hpp"
#include <cmath>
#include <algorithm>
#include <cstdio>

#ifndef DG2D_OKL_DIR
#define DG2D_OKL_DIR "."
#endif

DGSolver::DGSolver(int Nx_, int Ny_, int Nz_, int N_,
                   double xmin_, double xmax_, double ymin_, double ymax_,
                   double zmin_, double zmax_,
                   const std::string& deviceMode,
                   double mu, double Pr, double sipC)
    : Nx(Nx_), Ny(Ny_), Nz(Nz_), N(N_),
      xmin(xmin_), xmax(xmax_), ymin(ymin_), ymax(ymax_),
      zmin(zmin_), zmax(zmax_),
      mu_(mu), Pr_(Pr), sipC_(sipC), viscous_(mu > 0.0) {
    Np1 = N + 1;
    Np2 = Np1 * Np1;
    Np = Np1 * Np1 * Np1;
    dx = (xmax - xmin) / Nx;
    dy = (ymax - ymin) / Ny;
    dz = (zmax - zmin) / Nz;
    Nelements = Nx * Ny * Nz;
    totalDOF = Nelements * 5 * Np;

    // GL quadrature nodes and weights
    Nq = (int)std::ceil(3.0 * Np1 / 2.0);
    Nq2 = Nq * Nq;
    Nq3 = Nq * Nq * Nq;
    basis::glNodesWeights(Nq, nodes_q, weights_q);

    // Modal basis operators at GL quadrature points
    basis::modalBasisAndDerivMatrix(Np1, Nq, nodes_q.data(), Phi, dPhi);

    // Modal basis at element boundaries
    PhiL.resize(Np1);
    PhiR.resize(Np1);
    dPhiL.resize(Np1);
    dPhiR.resize(Np1);
    for (int k = 0; k < Np1; ++k) {
        double phi, dphi;
        basis::legendreNorm(k, -1.0, phi, dphi);
        PhiL[k] = phi;
        dPhiL[k] = dphi;
        basis::legendreNorm(k, 1.0, phi, dphi);
        PhiR[k] = phi;
        dPhiR[k] = dphi;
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

    o_Phi   = device.malloc<double>(Nq * Np1);
    o_dPhi  = device.malloc<double>(Nq * Np1);
    o_PhiL  = device.malloc<double>(Np1);
    o_PhiR  = device.malloc<double>(Np1);
    o_dPhiL = device.malloc<double>(Np1);
    o_dPhiR = device.malloc<double>(Np1);
    o_wq    = device.malloc<double>(Nq);
    o_elemMaxS = device.malloc<double>(Nelements);

    // Copy constant data to device
    o_Phi.copyFrom(Phi.data());
    o_dPhi.copyFrom(dPhi.data());
    o_PhiL.copyFrom(PhiL.data());
    o_PhiR.copyFrom(PhiR.data());
    o_dPhiL.copyFrom(dPhiL.data());
    o_dPhiR.copyFrom(dPhiR.data());
    o_wq.copyFrom(weights_q.data());

    // Build OKL kernels with compile-time defines
    occa::json props;
    props["defines/p_Np1"] = Np1;
    props["defines/p_Np2"] = Np2;
    props["defines/p_Np"] = Np;
    props["defines/p_Nq"]  = Nq;
    props["defines/p_Nq2"] = Nq2;
    props["defines/p_Nq3"] = Nq3;
    props["defines/p_Nfields"] = 5;
    props["defines/p_gamma"] = euler::gamma_;
    props["defines/p_surfBlock"] = std::max(Nq2, Np);
    occa::json includePaths;
    includePaths.asArray();
    includePaths += std::string(DG2D_OKL_DIR);
    props["okl/include_paths"] = includePaths;

    std::string oklDir = std::string(DG2D_OKL_DIR) + "/";
    std::printf("oklfiles read from: %s\n", oklDir.c_str());

    volumeK       = device.buildKernel(oklDir + "volumeKernel.okl", "volumeKernel", props);
    surfaceK      = device.buildKernel(oklDir + "surfaceKernel.okl", "surfaceKernel", props);
    maxWavespeedK = device.buildKernel(oklDir + "maxWavespeedKernel.okl", "maxWavespeedKernel", props);
    if (viscous_) {
        viscousVolumeK  = device.buildKernel(oklDir + "viscousVolumeKernel.okl", "viscousVolumeKernel", props);
        viscousSurfaceK = device.buildKernel(oklDir + "viscousSurfaceKernel.okl", "viscousSurfaceKernel", props);
    }
    zeroK         = device.buildKernel(oklDir + "rkKernels.okl", "zeroKernel", props);
    rkStageK      = device.buildKernel(oklDir + "rkKernels.okl", "rkStageKernel", props);
    rkFinalK      = device.buildKernel(oklDir + "rkKernels.okl", "rkFinalKernel", props);

    // Initialize timers
    timers.setDevice(device);

    std::printf("\ndone construct!\n");

}

int DGSolver::idx(int ex, int ey, int ez, int var, int m, int l, int k) const {
    int elem = ez * Nx * Ny + ey * Nx + ex;
    return elem * 5 * Np + var * Np + m * Np2 + l * Np1 + k;
}

void DGSolver::setInitialCondition(StateFunc func) {
    // L2-project initial condition onto 3D modal basis using GL quadrature (host-side)
    std::vector<double> fval(5 * Nq3);
    std::vector<double> temp1(Nq2 * Np1);   // after xi contraction
    std::vector<double> temp2(Nq * Np2);     // after eta contraction

    for (int ez = 0; ez < Nz; ++ez) {
        for (int ey = 0; ey < Ny; ++ey) {
            for (int ex = 0; ex < Nx; ++ex) {
                // Evaluate function at all Nq^3 quadrature points
                for (int r = 0; r < Nq; ++r) {
                    for (int q = 0; q < Nq; ++q) {
                        for (int p = 0; p < Nq; ++p) {
                            double x = xmin + ex * dx + 0.5 * dx * (1.0 + nodes_q[p]);
                            double y = ymin + ey * dy + 0.5 * dy * (1.0 + nodes_q[q]);
                            double z = zmin + ez * dz + 0.5 * dz * (1.0 + nodes_q[r]);
                            double qval[5];
                            func(x, y, z, qval);
                            for (int v = 0; v < 5; ++v)
                                fval[v * Nq3 + r * Nq2 + q * Nq + p] = qval[v];
                        }
                    }
                }

                for (int v = 0; v < 5; ++v) {
                    // Step 1: contract xi (p -> k)
                    // temp1[r*Nq + q][k] = sum_p wq[p] * Phi[p*Np1+k] * fval[v][r][q][p]
                    for (int rq = 0; rq < Nq2; ++rq) {
                        for (int k = 0; k < Np1; ++k) {
                            double s = 0.0;
                            for (int p = 0; p < Nq; ++p)
                                s += weights_q[p] * Phi[p * Np1 + k] * fval[v * Nq3 + rq * Nq + p];
                            temp1[rq * Np1 + k] = s;
                        }
                    }

                    // Step 2: contract eta (q -> l)
                    // temp2[r][l*Np1+k] = sum_q wq[q] * Phi[q*Np1+l] * temp1[r*Nq+q][k]
                    for (int r = 0; r < Nq; ++r) {
                        for (int l = 0; l < Np1; ++l) {
                            for (int k = 0; k < Np1; ++k) {
                                double s = 0.0;
                                for (int q = 0; q < Nq; ++q)
                                    s += weights_q[q] * Phi[q * Np1 + l] * temp1[(r * Nq + q) * Np1 + k];
                                temp2[r * Np2 + l * Np1 + k] = s;
                            }
                        }
                    }

                    // Step 3: contract zeta (r -> m)
                    // Q[v][m][l][k] = sum_r wq[r] * Phi[r*Np1+m] * temp2[r][l*Np1+k]
                    for (int m = 0; m < Np1; ++m) {
                        for (int l = 0; l < Np1; ++l) {
                            for (int k = 0; k < Np1; ++k) {
                                double s = 0.0;
                                for (int r = 0; r < Nq; ++r)
                                    s += weights_q[r] * Phi[r * Np1 + m] * temp2[r * Np2 + l * Np1 + k];
                                Q[idx(ex, ey, ez, v, m, l, k)] = s;
                            }
                        }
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
    double sz = 2.0 / dz;

    zeroK(totalDOF, o_RHS);

    timers.tick("volume");
    volumeK(Nelements, sx, sy, sz, o_Q, o_Phi, o_dPhi, o_wq, o_RHS);
    timers.tock("volume");

    timers.tick("surface");
    surfaceK(Nelements, Nx, Ny, Nz, sx, sy, sz, o_Q, o_Phi, o_PhiL, o_PhiR, o_wq, o_RHS);
    timers.tock("surface");

    if (viscous_) {
        timers.tick("viscousVolume");
        viscousVolumeK(Nelements, sx, sy, sz, mu_, Pr_,
                       o_Q, o_Phi, o_dPhi, o_wq, o_RHS);
        timers.tock("viscousVolume");

        timers.tick("viscousSurface");
        viscousSurfaceK(Nelements, Nx, Ny, Nz, sx, sy, sz, mu_, Pr_, sipC_,
                        o_Q, o_Phi, o_dPhi, o_PhiL, o_PhiR, o_dPhiL, o_dPhiR, o_wq, o_RHS);
        timers.tock("viscousSurface");
    }
}

void DGSolver::timeStep(double dt) {
    // RK4 stages on device
    computeRHS();
    timers.tick("rkUpdate");
    rkStageK(totalDOF, dt, 0.5, o_Q, o_RHS, o_Qtmp, o_k1);
    timers.tock("rkUpdate");

    std::swap(o_Q, o_Qtmp);
    computeRHS();
    std::swap(o_Q, o_Qtmp);
    timers.tick("rkUpdate");
    rkStageK(totalDOF, dt, 0.5, o_Q, o_RHS, o_Qtmp, o_k2);
    timers.tock("rkUpdate");

    std::swap(o_Q, o_Qtmp);
    computeRHS();
    std::swap(o_Q, o_Qtmp);
    timers.tick("rkUpdate");
    rkStageK(totalDOF, dt, 1.0, o_Q, o_RHS, o_Qtmp, o_k3);
    timers.tock("rkUpdate");

    std::swap(o_Q, o_Qtmp);
    computeRHS();
    std::swap(o_Q, o_Qtmp);
    timers.tick("rkUpdate");
    rkStageK(totalDOF, dt, 0.0, o_Q, o_RHS, o_Qtmp, o_k4);
    timers.tock("rkUpdate");

    timers.tick("rkUpdate");
    rkFinalK(totalDOF, o_Q, o_k1, o_k2, o_k3, o_k4);
    timers.tock("rkUpdate");
}

double DGSolver::maxWavespeed() {
    timers.tick("maxWavespeed");
    maxWavespeedK(Nelements, o_Q, o_Phi, o_elemMaxS);
    timers.tock("maxWavespeed");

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
    double h = std::min({dx, dy, dz});

    while (t < T - 1e-14) {
        double S = maxWavespeed();
        double dt = CFL * h / (S * (2.0 * N + 1.0));
        if (viscous_) {
            double nu = mu_;  // kinematic viscosity (rho_ref ~ 1)
            double dt_visc = CFL * h * h / (nu * (2.0 * N + 1.0) * (2.0 * N + 1.0));
            // SIP penalty CFL constraint: penalty eigenvalue ~ sipC * (N+1)^4 / h^2
            double Np1d = (double)Np1;
            double dt_sip = CFL * h * h / (sipC_ * Np1d * Np1d * Np1d * Np1d);
            dt = std::min(dt, std::min(dt_visc, dt_sip));
        }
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
    std::vector<double> temp1(Nq * Np2);    // after zeta forward
    std::vector<double> temp2(Nq2 * Np1);   // after eta forward

    for (int ez = 0; ez < Nz; ++ez) {
        for (int ey = 0; ey < Ny; ++ey) {
            for (int ex = 0; ex < Nx; ++ex) {
                // 3D forward transform for this variable: modal -> physical at Nq^3 points
                // Step 1: contract zeta modes (m -> r)
                // temp1[r][l*Np1+k] = sum_m Phi[r*Np1+m] * Q[var][m][l][k]
                for (int r = 0; r < Nq; ++r) {
                    for (int lk = 0; lk < Np2; ++lk) {
                        int l = lk / Np1;
                        int k = lk % Np1;
                        double s = 0.0;
                        for (int m = 0; m < Np1; ++m)
                            s += Phi[r * Np1 + m] * Q[idx(ex, ey, ez, var, m, l, k)];
                        temp1[r * Np2 + lk] = s;
                    }
                }

                // Step 2: contract eta modes (l -> q)
                // temp2[r*Nq+q][k] = sum_l Phi[q*Np1+l] * temp1[r][l*Np1+k]
                for (int r = 0; r < Nq; ++r) {
                    for (int q = 0; q < Nq; ++q) {
                        for (int k = 0; k < Np1; ++k) {
                            double s = 0.0;
                            for (int l = 0; l < Np1; ++l)
                                s += Phi[q * Np1 + l] * temp1[r * Np2 + l * Np1 + k];
                            temp2[(r * Nq + q) * Np1 + k] = s;
                        }
                    }
                }

                // Step 3: contract xi modes (k -> p) and accumulate error
                for (int r = 0; r < Nq; ++r) {
                    for (int q = 0; q < Nq; ++q) {
                        for (int p = 0; p < Nq; ++p) {
                            double u_gl = 0.0;
                            for (int k = 0; k < Np1; ++k)
                                u_gl += Phi[p * Np1 + k] * temp2[(r * Nq + q) * Np1 + k];

                            double x = xmin + ex * dx + 0.5 * dx * (1.0 + nodes_q[p]);
                            double y = ymin + ey * dy + 0.5 * dy * (1.0 + nodes_q[q]);
                            double z = zmin + ez * dz + 0.5 * dz * (1.0 + nodes_q[r]);

                            double q_exact[5];
                            exact(x, y, z, q_exact);
                            double diff = u_gl - q_exact[var];

                            double w = weights_q[p] * weights_q[q] * weights_q[r] * (dx * dy * dz / 8.0);
                            err2 += diff * diff * w;
                        }
                    }
                }
            }
        }
    }
    return std::sqrt(err2);
}

double DGSolver::computeKineticEnergy() {
    o_Q.copyTo(Q.data());

    double Ek = 0.0;
    std::vector<double> temp1(Nq * Np2);
    std::vector<double> temp2(Nq2 * Np1);

    for (int ez = 0; ez < Nz; ++ez) {
      for (int ey = 0; ey < Ny; ++ey) {
        for (int ex = 0; ex < Nx; ++ex) {

          // Forward transform all 4 needed variables (rho, ru, rv, rw)
          double vals[4][Nq * Nq * Nq]; // max Nq3 values per var
          for (int v = 0; v < 4; ++v) {
            for (int r = 0; r < Nq; ++r)
              for (int lk = 0; lk < Np2; ++lk) {
                double s = 0.0;
                for (int m = 0; m < Np1; ++m)
                  s += Phi[r * Np1 + m] * Q[idx(ex, ey, ez, v, m, lk / Np1, lk % Np1)];
                temp1[r * Np2 + lk] = s;
              }
            for (int r = 0; r < Nq; ++r)
              for (int q = 0; q < Nq; ++q)
                for (int k = 0; k < Np1; ++k) {
                  double s = 0.0;
                  for (int l = 0; l < Np1; ++l)
                    s += Phi[q * Np1 + l] * temp1[r * Np2 + l * Np1 + k];
                  temp2[(r * Nq + q) * Np1 + k] = s;
                }
            for (int r = 0; r < Nq; ++r)
              for (int q = 0; q < Nq; ++q)
                for (int p = 0; p < Nq; ++p) {
                  double s = 0.0;
                  for (int k = 0; k < Np1; ++k)
                    s += Phi[p * Np1 + k] * temp2[(r * Nq + q) * Np1 + k];
                  vals[v][r * Nq2 + q * Nq + p] = s;
                }
          }

          // Integrate 0.5 * rho * (u^2 + v^2 + w^2)
          for (int r = 0; r < Nq; ++r)
            for (int q = 0; q < Nq; ++q)
              for (int p = 0; p < Nq; ++p) {
                int n = r * Nq2 + q * Nq + p;
                double rho = vals[0][n];
                double ru = vals[1][n], rv = vals[2][n], rw = vals[3][n];
                double w = weights_q[p] * weights_q[q] * weights_q[r] * (dx * dy * dz / 8.0);
                Ek += 0.5 * (ru * ru + rv * rv + rw * rw) / rho * w;
              }
        }
      }
    }

    double Omega = (xmax - xmin) * (ymax - ymin) * (zmax - zmin);
    return Ek / Omega;
}

double DGSolver::computeEnstrophy() {
    o_Q.copyTo(Q.data());

    double enstrophy = 0.0;
    std::vector<double> temp1(Nq * Np2);
    std::vector<double> temp2(Nq2 * Np1);

    double sx = 2.0 / dx, sy = 2.0 / dy, sz = 2.0 / dz;

    for (int ez = 0; ez < Nz; ++ez) {
      for (int ey = 0; ey < Ny; ++ey) {
        for (int ex = 0; ex < Nx; ++ex) {

          // Forward transform vars 0-3 to get values at quad points
          // Also store intermediate arrays for gradient computation
          // temp1_store[v][r*Np2+lk] = zeta contraction with Phi
          // temp2_store[v][(r*Nq+q)*Np1+k] = eta contraction with Phi
          double val_store[4][Nq * Nq * Nq];
          double t1_store[4][Nq * Np1 * Np1];  // Nq*Np2
          double t2_store[4][Nq * Nq * Np1];   // Nq2*Np1

          for (int v = 0; v < 4; ++v) {
            // Step 1: zeta contraction
            for (int r = 0; r < Nq; ++r)
              for (int lk = 0; lk < Np2; ++lk) {
                double s = 0.0;
                for (int m = 0; m < Np1; ++m)
                  s += Phi[r * Np1 + m] * Q[idx(ex, ey, ez, v, m, lk / Np1, lk % Np1)];
                temp1[r * Np2 + lk] = s;
                t1_store[v][r * Np2 + lk] = s;
              }

            // Step 2: eta contraction
            for (int r = 0; r < Nq; ++r)
              for (int q = 0; q < Nq; ++q)
                for (int k = 0; k < Np1; ++k) {
                  double s = 0.0;
                  for (int l = 0; l < Np1; ++l)
                    s += Phi[q * Np1 + l] * temp1[r * Np2 + l * Np1 + k];
                  temp2[(r * Nq + q) * Np1 + k] = s;
                  t2_store[v][(r * Nq + q) * Np1 + k] = s;
                }

            // Step 3: xi contraction -> values
            for (int r = 0; r < Nq; ++r)
              for (int q = 0; q < Nq; ++q)
                for (int p = 0; p < Nq; ++p) {
                  double s = 0.0;
                  for (int k = 0; k < Np1; ++k)
                    s += Phi[p * Np1 + k] * temp2[(r * Nq + q) * Np1 + k];
                  val_store[v][r * Nq2 + q * Nq + p] = s;
                }
          }

          // At each quad point, compute gradients and vorticity
          for (int r = 0; r < Nq; ++r)
            for (int q = 0; q < Nq; ++q)
              for (int p = 0; p < Nq; ++p) {
                int n = r * Nq2 + q * Nq + p;

                // Compute reference-space gradients of conserved vars 0-3
                double dxi[4], deta[4], dzeta[4];
                for (int v = 0; v < 4; ++v) {
                  // dxi: dPhi in xi on t2_store
                  double s = 0.0;
                  for (int k = 0; k < Np1; ++k)
                    s += dPhi[p * Np1 + k] * t2_store[v][(r * Nq + q) * Np1 + k];
                  dxi[v] = s;

                  // deta: dPhi in eta on t1_store, then Phi in xi
                  double t2eta;
                  {
                    double tmp[Np1];
                    for (int k = 0; k < Np1; ++k) {
                      double ss = 0.0;
                      for (int l = 0; l < Np1; ++l)
                        ss += dPhi[q * Np1 + l] * t1_store[v][r * Np2 + l * Np1 + k];
                      tmp[k] = ss;
                    }
                    double ss = 0.0;
                    for (int k = 0; k < Np1; ++k)
                      ss += Phi[p * Np1 + k] * tmp[k];
                    t2eta = ss;
                  }
                  deta[v] = t2eta;

                  // dzeta: dPhi in zeta on Q, then Phi in eta, then Phi in xi
                  {
                    double tmp[Np1];
                    for (int k = 0; k < Np1; ++k) {
                      double ss = 0.0;
                      for (int l = 0; l < Np1; ++l) {
                        double t1z = 0.0;
                        for (int m = 0; m < Np1; ++m)
                          t1z += dPhi[r * Np1 + m] * Q[idx(ex, ey, ez, v, m, l, k)];
                        ss += Phi[q * Np1 + l] * t1z;
                      }
                      tmp[k] = ss;
                    }
                    double ss = 0.0;
                    for (int k = 0; k < Np1; ++k)
                      ss += Phi[p * Np1 + k] * tmp[k];
                    dzeta[v] = ss;
                  }
                }

                // Physical-space gradients
                double drho_dx = sx * dxi[0], drho_dy = sy * deta[0], drho_dz = sz * dzeta[0];
                double dru_dx  = sx * dxi[1], dru_dy  = sy * deta[1], dru_dz  = sz * dzeta[1];
                double drv_dx  = sx * dxi[2], drv_dy  = sy * deta[2], drv_dz  = sz * dzeta[2];
                double drw_dx  = sx * dxi[3], drw_dy  = sy * deta[3];

                // Primitive variables
                double rho = val_store[0][n];
                double inv_rho = 1.0 / rho;
                double u = val_store[1][n] * inv_rho;
                double v = val_store[2][n] * inv_rho;
                double w = val_store[3][n] * inv_rho;

                // Velocity gradients: du/dx = (d(ru)/dx - u*drho/dx) / rho
                double du_dx = (dru_dx - u * drho_dx) * inv_rho;
                double du_dy = (dru_dy - u * drho_dy) * inv_rho;
                double du_dz = (dru_dz - u * drho_dz) * inv_rho;
                double dv_dx = (drv_dx - v * drho_dx) * inv_rho;
                double dv_dy = (drv_dy - v * drho_dy) * inv_rho;
                double dv_dz = (drv_dz - v * drho_dz) * inv_rho;
                double dw_dx = (drw_dx - w * drho_dx) * inv_rho;
                double dw_dy = (drw_dy - w * drho_dy) * inv_rho;

                // Vorticity: omega = curl(u)
                double ox = dw_dy - dv_dz;
                double oy = du_dz - dw_dx;
                double oz = dv_dx - du_dy;

                double wt = weights_q[p] * weights_q[q] * weights_q[r] * (dx * dy * dz / 8.0);
                enstrophy += (ox * ox + oy * oy + oz * oz) * wt;
              }
        }
      }
    }

    double Omega = (xmax - xmin) * (ymax - ymin) * (zmax - zmin);
    return enstrophy / Omega;
}
