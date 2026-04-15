#pragma once
#include <vector>
#include <functional>
#include <string>
#include <occa.hpp>
#include "occa_timer.h"

class DGSolver {
public:
    int Nx, Ny, Nz, N;
    double xmin, xmax, ymin, ymax, zmin, zmax;
    double dx, dy, dz;

    int Np1;      // P + 1 (number of modes per direction)
    int Np2;      // (P+1)^2
    int Np;      // (P+1)^3
    int Nq;       // number of GL quadrature points per direction
    int Nq2;      // Nq^2
    int Nq3;      // Nq^3
    int totalDOF; // Nelements * 5 * Np
    int Nelements; // Nx * Ny * Nz

    std::vector<double> nodes_q, weights_q; // 1D GL quadrature nodes/weights
    std::vector<double> Phi;   // modal basis at GL points (Nq x Np1)
    std::vector<double> dPhi;  // modal basis derivative at GL points (Nq x Np1)
    std::vector<double> PhiL;  // modal basis at xi=-1 (Np1)
    std::vector<double> PhiR;  // modal basis at xi=+1 (Np1)
    std::vector<double> dPhiL; // modal basis derivative at xi=-1 (Np1)
    std::vector<double> dPhiR; // modal basis derivative at xi=+1 (Np1)

    // Host arrays
    std::vector<double> Q, RHS;

    // OCCA device and memory
    occa::device device;
    occa::memory o_Q, o_RHS;
    occa::memory o_RKtmp;     // low-storage RK scratch (dQ for 2N, Qtmp for 2R)
    occa::memory o_Phi, o_dPhi, o_PhiL, o_PhiR, o_dPhiL, o_dPhiR, o_wq;
    occa::memory o_elemMaxS;

    // OCCA kernels
    occa::kernel volumeK, surfaceK, maxWavespeedK;
    occa::kernel viscousVolumeK, viscousSurfaceK;
    occa::kernel zeroK, copyK, rkLS2NK, rkLS2RK;

    // Viscous parameters
    double mu_, Pr_, sipC_;
    bool viscous_;

    // Time integrator: "forward_euler", "rk33" (2N), or "rk43" (2R)
    std::string rkScheme_;
    std::string rkStorage_;  // "2N" or "2R"
    int rkNumStages_;
    std::vector<double> rkAlpha_, rkBeta_;

    // Timers
    TimerSet timers;

    DGSolver(int Nx, int Ny, int Nz, int N,
             double xmin, double xmax, double ymin, double ymax,
             double zmin, double zmax,
             const std::string& deviceMode = "mode: 'Serial'",
             double mu = 0.0, double Pr = 0.72, double sipC = 500.0,
             const std::string& rkScheme = "rk33");

    // Index into Q/RHS arrays: (ex, ey, ez, var, m, l, k)
    int idx(int ex, int ey, int ez, int var, int m, int l, int k) const;

    // Set initial condition by L2-projecting func onto modal basis
    using StateFunc = std::function<void(double x, double y, double z, double* q)>;
    void setInitialCondition(StateFunc func);

    // Compute right-hand side (launches GPU kernels)
    void computeRHS();

    // Single low-storage RK time step (scheme selected at construction)
    void timeStep(double dt);

    // Compute maximum wavespeed across all elements (GPU + host reduce)
    double maxWavespeed();

    // Run simulation to final time T with given CFL number
    void run(double T, double CFL);

    // Compute L2 error against exact solution (host-side)
    double computeL2Error(StateFunc exact, int var = 0);

    // Compute volume-averaged kinetic energy: (1/Omega) * integral 0.5*rho*(u^2+v^2+w^2) dV
    double computeKineticEnergy();

    // Compute volume-averaged enstrophy: (1/Omega) * integral |omega|^2 dV
    double computeEnstrophy();
};
