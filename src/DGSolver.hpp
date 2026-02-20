#pragma once
#include <vector>
#include <functional>
#include "Euler.hpp"

class DGSolver {
public:
    int Nx, Ny, Nz, P;
    double xmin, xmax, ymin, ymax, zmin, zmax;
    double dx, dy, dz;

    int Np1;      // P + 1
    int Np3;      // (P+1)^3
    int totalDOF; // Nx * Ny * Nz * NVAR * Np3

    std::vector<double> nodes, weights, D; // 1D basis data
    std::vector<double> Q, RHS;
    std::vector<double> Qtmp, k1, k2, k3, k4; // RK4 storage

    DGSolver(int Nx, int Ny, int Nz, int P,
             double xmin, double xmax,
             double ymin, double ymax,
             double zmin, double zmax);

    // Physical coordinates of DOF
    double physX(int ex, int i) const;
    double physY(int ey, int j) const;
    double physZ(int ez, int k) const;

    // Index into Q/RHS arrays
    int idx(int ex, int ey, int ez, int var, int k, int j, int i) const;

    // Set initial condition from a function q0(x, y, z, q[NVAR])
    using StateFunc = std::function<void(double x, double y, double z, double* q)>;
    void setInitialCondition(StateFunc func);

    // Compute right-hand side
    void computeRHS();

    // Single RK4 time step
    void timeStep(double dt);

    // Compute maximum wavespeed across all DOFs (for CFL)
    double maxWavespeed() const;

    // Run simulation to final time T with given CFL number
    void run(double T, double CFL);

    // Compute L2 error against exact solution
    double computeL2Error(StateFunc exact, int var = 0) const;
};
