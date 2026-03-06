#pragma once
#include <vector>
#include <functional>

class DGSolver {
public:
    int Nx, Ny, P;
    double xmin, xmax, ymin, ymax;
    double dx, dy;

    int Np1;      // P + 1 (number of modes per direction)
    int Np2;      // (P+1)^2
    int Nq;       // number of GL quadrature points per direction
    int totalDOF; // Nx * Ny * 4 * Np2

    std::vector<double> nodes_q, weights_q; // 1D GL quadrature nodes/weights
    std::vector<double> Phi;   // modal basis at GL points (Nq x Np1)
    std::vector<double> dPhi;  // modal basis derivative at GL points (Nq x Np1)
    std::vector<double> PhiL;  // modal basis at xi=-1 (Np1)
    std::vector<double> PhiR;  // modal basis at xi=+1 (Np1)

    // Q stores modal coefficients: Q[elem][var][l][k] = coeff of phi_k(xi)*phi_l(eta)
    std::vector<double> Q, RHS;
    std::vector<double> Qtmp, k1, k2, k3, k4; // RK4 storage

    DGSolver(int Nx, int Ny, int P,
             double xmin, double xmax, double ymin, double ymax);

    // Index into Q/RHS arrays: (ex, ey, var, l, k)
    // l = eta mode index, k = xi mode index
    int idx(int ex, int ey, int var, int l, int k) const;

    // Set initial condition by L2-projecting func onto modal basis
    using StateFunc = std::function<void(double x, double y, double* q)>;
    void setInitialCondition(StateFunc func);

    // Compute right-hand side
    void computeRHS();

    // Single RK4 time step
    void timeStep(double dt);

    // Compute maximum wavespeed across all elements (for CFL)
    double maxWavespeed() const;

    // Run simulation to final time T with given CFL number
    void run(double T, double CFL);

    // Compute L2 error against exact solution
    double computeL2Error(StateFunc exact, int var = 0) const;
};
