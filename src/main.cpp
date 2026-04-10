#include "DGSolver.hpp"
#include "Euler.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

// Isentropic vortex parameters
static constexpr double gamma_ = 1.4;
static constexpr double vortex_beta = 5.0;   // vortex strength
static constexpr double u_inf = 1.0;
static constexpr double v_inf = 1.0;
static constexpr double T_inf = 1.0;         // freestream temperature
static constexpr double rho_inf = 1.0;

// Isentropic vortex exact solution at time t (uniform in z, w=0)
static void vortexExact(double x, double y, double t, double* q) {
    double x0 = 5.0 + u_inf * t;
    double y0 = 5.0 + v_inf * t;

    double ddx = x - x0;
    double ddy = y - y0;
    ddx = ddx - 10.0 * std::round(ddx / 10.0);
    ddy = ddy - 10.0 * std::round(ddy / 10.0);

    double r2 = ddx * ddx + ddy * ddy;
    double f = vortex_beta / (2.0 * M_PI) * std::exp(0.5 * (1.0 - r2));

    double du = -ddy * f;
    double dv =  ddx * f;

    double dT = -(gamma_ - 1.0) / (2.0 * gamma_) * (f * f);

    double T = T_inf + dT;
    double rho = rho_inf * std::pow(T / T_inf, 1.0 / (gamma_ - 1.0));
    double p = rho * T;

    double u = u_inf + du;
    double v = v_inf + dv;
    double E = p / (gamma_ - 1.0) + 0.5 * rho * (u * u + v * v);

    q[0] = rho;
    q[1] = rho * u;
    q[2] = rho * v;
    q[3] = 0.0;       // rho * w = 0
    q[4] = E;
}

// Taylor-Green vortex parameters (low-Mach, viscous)
static constexpr double tgv_U0 = 0.01;      // velocity amplitude (very low Mach)
static constexpr double tgv_rho0 = 1.0;
static constexpr double tgv_p0 = 1.0 / gamma_;  // p0 = rho0 * T0, T0 = 1/gamma for convenient units

// Taylor-Green vortex exact solution (incompressible limit, valid at low Mach)
// Domain: [0, 2*pi]^3 with periodic BCs
static void tgvExact(double x, double y, double z, double t, double nu, double* q) {
    double decay = std::exp(-3.0 * nu * t);
    double decay2 = decay * decay;

    double u = tgv_U0 * std::sin(x) * std::cos(y) * std::cos(z) * decay;
    double v = -tgv_U0 * std::cos(x) * std::sin(y) * std::cos(z) * decay;
    double w = 0.0;

    double p = tgv_p0 + tgv_rho0 * tgv_U0 * tgv_U0 / 16.0
               * (std::cos(2.0 * x) + std::cos(2.0 * y))
               * (std::cos(2.0 * z) + 2.0) * decay2;

    double rho = tgv_rho0;  // constant density at low Mach
    double E = p / (gamma_ - 1.0) + 0.5 * rho * (u * u + v * v + w * w);

    q[0] = rho;
    q[1] = rho * u;
    q[2] = rho * v;
    q[3] = rho * w;
    q[4] = E;
}

int main(int argc, char* argv[]) {
    int Nx = 8, Ny = 8, Nz = 1;
    std::string deviceMode = "{mode: 'Serial'}";
    double mu = 0.0;
    double Pr = 0.72;

    if (argc > 1) Nx = std::atoi(argv[1]);
    if (argc > 2) Ny = std::atoi(argv[2]);
    if (argc > 3) Nz = std::atoi(argv[3]);
    if (argc > 4){
      if(std::string(argv[4])=="CUDA")
	deviceMode = "{mode: 'CUDA', device_id: 0}";
      else if(std::string(argv[4])=="viscous")
	mu = -1.0;  // sentinel: set below based on Re
      else
	deviceMode = "{mode: '" + std::string(argv[4]) + "'}";
    }
    if (argc > 5) {
      if(std::string(argv[5])=="viscous")
	mu = -1.0;
      else if(std::string(argv[5])=="CUDA")
	deviceMode = "{mode: 'CUDA', device_id: 0}";
      else
	deviceMode = "{mode: '" + std::string(argv[5]) + "'}";
    }

    bool viscous = (mu < 0.0);

    std::printf("%s\n", deviceMode.c_str());

    int N = 3;
    double CFL = 0.1;

    if (!viscous) {
        // ============================================================
        // Inviscid: Isentropic vortex on [0,10]^3
        // ============================================================
        double xmin = 0.0, xmax = 10.0;
        double ymin = 0.0, ymax = 10.0;
        double zmin = 0.0, zmax = 10.0;
        double T_final = 2.0;

        std::printf("3D DG Euler Solver — Isentropic Vortex (OCCA)\n");
        std::printf("  Nx=%d, Ny=%d, Nz=%d, N=%d\n", Nx, Ny, Nz, N);
        std::printf("  Domain: [%.1f, %.1f] x [%.1f, %.1f] x [%.1f, %.1f]\n",
                    xmin, xmax, ymin, ymax, zmin, zmax);
        std::printf("  T_final = %.2f, CFL = %.3f\n", T_final, CFL);

        DGSolver solver(Nx, Ny, Nz, N, xmin, xmax, ymin, ymax, zmin, zmax, deviceMode);

        solver.setInitialCondition([](double x, double y, double /*z*/, double* q) {
            vortexExact(x, y, 0.0, q);
        });

        solver.run(T_final, CFL);

        auto exact_at_T = [&](double x, double y, double /*z*/, double* q) {
            vortexExact(x, y, T_final, q);
        };

        double err_rho  = solver.computeL2Error(exact_at_T, 0);
        double err_rhou = solver.computeL2Error(exact_at_T, 1);
        double err_rhov = solver.computeL2Error(exact_at_T, 2);
        double err_rhow = solver.computeL2Error(exact_at_T, 3);
        double err_E    = solver.computeL2Error(exact_at_T, 4);

        std::printf("\nL2 Errors at T = %.2f:\n", T_final);
        std::printf("  rho:   %.6e\n", err_rho);
        std::printf("  rho*u: %.6e\n", err_rhou);
        std::printf("  rho*v: %.6e\n", err_rhov);
        std::printf("  rho*w: %.6e\n", err_rhow);
        std::printf("  E:     %.6e\n", err_E);

        double h = (xmax - xmin) / Nx;
        std::printf("\n  h = %.4f, expected O(h^%d) = O(%.2e)\n", h, N + 1, std::pow(h, N + 1));
    } else {
        // ============================================================
        // Viscous: Taylor-Green vortex on [0, 2*pi]^3
        // ============================================================
        double Re = 100.0;
        double L_ref = 1.0;  // reference length = 1/(2*pi) * domain size
        double nu = tgv_U0 * L_ref / Re;
        mu = tgv_rho0 * nu;
        double sipC = 10.0;

        double xmin = 0.0, xmax = 2.0 * M_PI;
        double ymin = 0.0, ymax = 2.0 * M_PI;
        double zmin = 0.0, zmax = 2.0 * M_PI;
        double T_final = 0.1;

        std::printf("3D DG Navier-Stokes Solver — Taylor-Green Vortex (SIP, OCCA)\n");
        std::printf("  Nx=%d, Ny=%d, Nz=%d, N=%d\n", Nx, Ny, Nz, N);
        std::printf("  Domain: [0, 2pi]^3\n");
        std::printf("  Re = %.1f, mu = %.6e, Pr = %.2f, sipC = %.1f\n", Re, mu, Pr, sipC);
        std::printf("  T_final = %.2f, CFL = %.3f\n", T_final, CFL);

        DGSolver solver(Nx, Ny, Nz, N, xmin, xmax, ymin, ymax, zmin, zmax,
                        deviceMode, mu, Pr, sipC);

        solver.setInitialCondition([&](double x, double y, double z, double* q) {
            tgvExact(x, y, z, 0.0, nu, q);
        });

        solver.run(T_final, CFL);

        auto exact_at_T = [&](double x, double y, double z, double* q) {
            tgvExact(x, y, z, T_final, nu, q);
        };

        double err_rho  = solver.computeL2Error(exact_at_T, 0);
        double err_rhou = solver.computeL2Error(exact_at_T, 1);
        double err_rhov = solver.computeL2Error(exact_at_T, 2);
        double err_rhow = solver.computeL2Error(exact_at_T, 3);
        double err_E    = solver.computeL2Error(exact_at_T, 4);

        std::printf("\nL2 Errors at T = %.2f:\n", T_final);
        std::printf("  rho:   %.6e\n", err_rho);
        std::printf("  rho*u: %.6e\n", err_rhou);
        std::printf("  rho*v: %.6e\n", err_rhov);
        std::printf("  rho*w: %.6e\n", err_rhow);
        std::printf("  E:     %.6e\n", err_E);

        double h = (xmax - xmin) / Nx;
        std::printf("\n  h = %.4f, expected O(h^%d) = O(%.2e)\n", h, N + 1, std::pow(h, N + 1));
    }

    return 0;
}
