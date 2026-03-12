#pragma once
#include <vector>
#include <functional>
#include <string>
#include <occa.hpp>
#include "occa_timer.h"

class DGSolver {
public:
    int Nx, Ny, P;
    double xmin, xmax, ymin, ymax;
    double dx, dy;

    int Np1;      // P + 1 (number of modes per direction)
    int Np2;      // (P+1)^2
    int Nq;       // number of GL quadrature points per direction
    int totalDOF; // Nx * Ny * 4 * Np2
    int Nelements; // Nx * Ny

    std::vector<double> nodes_q, weights_q; // 1D GL quadrature nodes/weights
    std::vector<double> Phi;   // modal basis at GL points (Nq x Np1)
    std::vector<double> dPhi;  // modal basis derivative at GL points (Nq x Np1)
    std::vector<double> PhiL;  // modal basis at xi=-1 (Np1)
    std::vector<double> PhiR;  // modal basis at xi=+1 (Np1)

    // Host arrays
    std::vector<double> Q, RHS;

    // OCCA device and memory
    occa::device device;
    occa::memory o_Q, o_RHS, o_Qtmp, o_k1, o_k2, o_k3, o_k4;
    occa::memory o_Phi, o_dPhi, o_PhiL, o_PhiR, o_wq;
    occa::memory o_elemMaxS;

    // OCCA kernels
    occa::kernel volumeK, surfaceK, maxWavespeedK;
    occa::kernel zeroK, rkStageK, rkFinalK;

    // Timers
    TimerSet timers;

    DGSolver(int Nx, int Ny, int P,
             double xmin, double xmax, double ymin, double ymax,
             const std::string& deviceMode = "mode: 'Serial'");

    // Index into Q/RHS arrays: (ex, ey, var, l, k)
    int idx(int ex, int ey, int var, int l, int k) const;

    // Set initial condition by L2-projecting func onto modal basis
    using StateFunc = std::function<void(double x, double y, double* q)>;
    void setInitialCondition(StateFunc func);

    // Compute right-hand side (launches GPU kernels)
    void computeRHS();

    // Single RK4 time step (GPU)
    void timeStep(double dt);

    // Compute maximum wavespeed across all elements (GPU + host reduce)
    double maxWavespeed();

    // Run simulation to final time T with given CFL number
    void run(double T, double CFL);

    // Compute L2 error against exact solution (host-side)
    double computeL2Error(StateFunc exact, int var = 0);
};
