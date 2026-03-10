#include "DGSolver.hpp"
#include "Euler.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

// Isentropic vortex parameters
static constexpr double gamma_ = 1.4;
static constexpr double vortex_beta = 5.0;   // vortex strength
static constexpr double Minf = 0.0;          // freestream Mach (u_inf, v_inf)
static constexpr double u_inf = 1.0;
static constexpr double v_inf = 1.0;
static constexpr double T_inf = 1.0;         // freestream temperature (p/(rho*R))
static constexpr double rho_inf = 1.0;

// Isentropic vortex exact solution at time t
static void vortexExact(double x, double y, double t, double* q) {
    // Vortex centered at (x0 + u_inf*t, y0 + v_inf*t)
    double x0 = 5.0 + u_inf * t;
    double y0 = 5.0 + v_inf * t;

    // Periodic domain [0, 10] x [0, 10] — wrap
    double dx = x - x0;
    double dy = y - y0;
    // Wrap to [-5, 5]
    dx = dx - 10.0 * std::round(dx / 10.0);
    dy = dy - 10.0 * std::round(dy / 10.0);

    double r2 = dx * dx + dy * dy;
    double f = vortex_beta / (2.0 * M_PI) * std::exp(0.5 * (1.0 - r2));

    double du = -dy * f;
    double dv =  dx * f;

    double dT = -(gamma_ - 1.0) / (2.0 * gamma_) * (f * f);

    double T = T_inf + dT;
    double rho = rho_inf * std::pow(T / T_inf, 1.0 / (gamma_ - 1.0));
    double p = rho * T; // p = rho * R * T, with R=1 in non-dim

    double u = u_inf + du;
    double v = v_inf + dv;
    double E = p / (gamma_ - 1.0) + 0.5 * rho * (u * u + v * v);

    q[0] = rho;
    q[1] = rho * u;
    q[2] = rho * v;
    q[3] = E;
}

int main(int argc, char* argv[]) {
    int Nx = 8, Ny = 8;
    std::string deviceMode = "{mode: 'Serial'}";
    if (argc > 1) Nx = std::atoi(argv[1]);
    if (argc > 2) Ny = std::atoi(argv[2]);
    if (argc > 3){
      if(std::string(argv[3])=="CUDA")
	deviceMode = "{mode: 'CUDA', device_id: 0}";
      else
	deviceMode = "{mode: '" + std::string(argv[3]) + "'}";	
    }

    std::printf("%s\n", deviceMode.c_str());

    int P = 3;
    double xmin = 0.0, xmax = 10.0;
    double ymin = 0.0, ymax = 10.0;
    double T_final = 2.0;
    double CFL = 0.1;

    std::printf("2D DG Euler Solver — Isentropic Vortex (OCCA)\n");
    std::printf("  Nx=%d, Ny=%d, P=%d\n", Nx, Ny, P);
    std::printf("  Domain: [%.1f, %.1f] x [%.1f, %.1f]\n", xmin, xmax, ymin, ymax);
    std::printf("  T_final = %.2f, CFL = %.3f\n", T_final, CFL);

    DGSolver solver(Nx, Ny, P, xmin, xmax, ymin, ymax, deviceMode);

    // Set initial condition
    solver.setInitialCondition([](double x, double y, double* q) {
        vortexExact(x, y, 0.0, q);
    });

    // Run
    solver.run(T_final, CFL);

    // Compute L2 error against exact solution at T_final
    auto exact_at_T = [&](double x, double y, double* q) {
        vortexExact(x, y, T_final, q);
    };

    double err_rho = solver.computeL2Error(exact_at_T, 0);
    double err_rhou = solver.computeL2Error(exact_at_T, 1);
    double err_rhov = solver.computeL2Error(exact_at_T, 2);
    double err_E = solver.computeL2Error(exact_at_T, 3);

    std::printf("\nL2 Errors at T = %.2f:\n", T_final);
    std::printf("  rho:   %.6e\n", err_rho);
    std::printf("  rho*u: %.6e\n", err_rhou);
    std::printf("  rho*v: %.6e\n", err_rhov);
    std::printf("  E:     %.6e\n", err_E);

    // Convergence info
    double h = (xmax - xmin) / Nx;
    std::printf("\n  h = %.4f, expected O(h^%d) = O(%.2e)\n", h, P + 1, std::pow(h, P + 1));

    return 0;
}
