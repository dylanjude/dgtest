#pragma once
#include <vector>
#include <functional>

class DGSolver {
public:
    int Nx, Ny, P;
    double xmin, xmax, ymin, ymax;
    double dx, dy;

    int Np1;      // P + 1
    int Np2;      // (P+1)^2
    int totalDOF; // Nx * Ny * 4 * Np2

    std::vector<double> nodes, weights, D; // 1D basis data
    std::vector<double> Q, RHS;
    std::vector<double> Qtmp, k1, k2, k3, k4; // RK4 storage

    DGSolver(int Nx, int Ny, int P,
             double xmin, double xmax, double ymin, double ymax);

    // Physical coordinates of DOF (ex, ey, j, i)
    double physX(int ex, int i) const;
    double physY(int ey, int j) const;

    // Index into Q/RHS arrays
    int idx(int ex, int ey, int var, int j, int i) const;

    // Set initial condition from a function q0(x, y, q[4])
    using StateFunc = std::function<void(double x, double y, double* q)>;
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
