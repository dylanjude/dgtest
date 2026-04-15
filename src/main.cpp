#include "DGSolver.hpp"
#include "Euler.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <fstream>
#include <sstream>
#include <unordered_map>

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

// Standard Taylor-Green vortex initial condition (compressible)
// Domain: [0, 2*pi]^3, periodic BCs
static void tgvInit(double x, double y, double z, double V0, double rho0,
                    double p0, double* q) {
    double u =  V0 * std::sin(x) * std::cos(y) * std::cos(z);
    double v = -V0 * std::cos(x) * std::sin(y) * std::cos(z);
    double w =  0.0;

    double p = p0 + rho0 * V0 * V0 / 16.0
               * (std::cos(2.0 * x) + std::cos(2.0 * y))
               * (std::cos(2.0 * z) + 2.0);

    double E = p / (gamma_ - 1.0) + 0.5 * rho0 * (u * u + v * v + w * w);

    q[0] = rho0;
    q[1] = rho0 * u;
    q[2] = rho0 * v;
    q[3] = rho0 * w;
    q[4] = E;
}

// Parse a two-column input file into a key-value map.
// Lines starting with '#' or empty lines are skipped.
static std::unordered_map<std::string,std::string> readInputFile(const std::string& filename) {
    std::unordered_map<std::string,std::string> params;
    std::ifstream fin(filename);
    if (!fin.is_open()) {
        std::fprintf(stderr, "Warning: could not open '%s', using defaults\n", filename.c_str());
        return params;
    }
    std::string line;
    while (std::getline(fin, line)) {
        // strip leading whitespace
        auto pos = line.find_first_not_of(" \t");
        if (pos == std::string::npos) continue;
        line = line.substr(pos);
        if (line[0] == '#') continue;

        std::istringstream iss(line);
        std::string key, value;
        if (iss >> key >> value)
            params[key] = value;
    }
    return params;
}

static int getInt(const std::unordered_map<std::string,std::string>& p,
                  const std::string& key, int def) {
    auto it = p.find(key);
    return (it != p.end()) ? std::atoi(it->second.c_str()) : def;
}

static double getDouble(const std::unordered_map<std::string,std::string>& p,
                        const std::string& key, double def) {
    auto it = p.find(key);
    return (it != p.end()) ? std::atof(it->second.c_str()) : def;
}

static std::string getString(const std::unordered_map<std::string,std::string>& p,
                             const std::string& key, const std::string& def) {
    auto it = p.find(key);
    return (it != p.end()) ? it->second : def;
}

int main(int argc, char* argv[]) {
    std::string inputFile = "dg.input";
    if (argc > 1) inputFile = argv[1];

    auto params = readInputFile(inputFile);

    std::string testCase   = getString(params, "case", "vortex");
    std::string deviceName = getString(params, "device", "Serial");
    int Nx  = getInt(params, "Nx", 8);
    int Ny  = getInt(params, "Ny", 8);
    int Nz  = getInt(params, "Nz", 1);
    int N   = getInt(params, "N", 3);
    double CFL = getDouble(params, "CFL", 0.1);
    double Pr  = getDouble(params, "Pr", 0.72);
    std::string rkScheme = getString(params, "rk_scheme", "rk33");

    std::string deviceMode;
    if (deviceName == "CUDA")
        deviceMode = "{mode: 'CUDA', device_id: 0}";
    else
        deviceMode = "{mode: '" + deviceName + "'}";

    std::printf("Input: %s\n", inputFile.c_str());
    std::printf("Device: %s\n", deviceMode.c_str());

    if (testCase == "vortex") {
        // ============================================================
        // Inviscid: Isentropic vortex on [0,10]^3
        // ============================================================
        double xmin = 0.0, xmax = 10.0;
        double ymin = 0.0, ymax = 10.0;
        double zmin = 0.0, zmax = 10.0;
        double T_final = getDouble(params, "T_final", 2.0);

        std::printf("3D DG Euler Solver — Isentropic Vortex (OCCA)\n");
        std::printf("  Nx=%d, Ny=%d, Nz=%d, N=%d\n", Nx, Ny, Nz, N);
        std::printf("  Domain: [%.1f, %.1f] x [%.1f, %.1f] x [%.1f, %.1f]\n",
                    xmin, xmax, ymin, ymax, zmin, zmax);
        std::printf("  T_final = %.2f, CFL = %.3f\n", T_final, CFL);

        DGSolver solver(Nx, Ny, Nz, N, xmin, xmax, ymin, ymax, zmin, zmax,
                        deviceMode, 0.0, 0.72, 500.0, rkScheme);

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

    } else if (testCase == "tgv") {
        // ============================================================
        // Standard Taylor-Green Vortex: Re=1600, M=0.08
        // ============================================================
        double Re  = getDouble(params, "Re", 1600.0);
        double M   = getDouble(params, "M", 0.08);
        double V0  = getDouble(params, "V0", 1.0);
        double rho0 = getDouble(params, "rho0", 1.0);
        double p0  = rho0 * V0 * V0 / (gamma_ * M * M);
        double mu  = rho0 * V0 / Re;
        double sipC = getDouble(params, "sipC", 500.0);

        double xmin = 0.0, xmax = 2.0 * M_PI;
        double ymin = 0.0, ymax = 2.0 * M_PI;
        double zmin = 0.0, zmax = 2.0 * M_PI;
        double T_final = getDouble(params, "T_final", 20.0);
        double t_dump  = getDouble(params, "t_dump", 0.1);

        std::printf("3D DG Navier-Stokes — Taylor-Green Vortex (OCCA)\n");
        std::printf("  Nx=%d, Ny=%d, Nz=%d, N=%d\n", Nx, Ny, Nz, N);
        std::printf("  Domain: [0, 2pi]^3\n");
        std::printf("  Re = %.1f, M = %.4f, V0 = %.1f\n", Re, M, V0);
        std::printf("  rho0 = %.1f, p0 = %.4f, mu = %.6e\n", rho0, p0, mu);
        std::printf("  Pr = %.2f, sipC = %.1f\n", Pr, sipC);
        std::printf("  T_final = %.2f, CFL = %.3f\n", T_final, CFL);

        DGSolver solver(Nx, Ny, Nz, N, xmin, xmax, ymin, ymax, zmin, zmax,
                        deviceMode, mu, Pr, sipC, rkScheme);

        solver.setInitialCondition([&](double x, double y, double z, double* q) {
            tgvInit(x, y, z, V0, rho0, p0, q);
        });

        // Open diagnostics file
        std::ofstream fout("tgv_diagnostics.dat");
        fout << "# Taylor-Green Vortex: Re=" << Re << " M=" << M
             << " Nx=" << Nx << " Ny=" << Ny << " Nz=" << Nz << " N=" << N << "\n";
        fout << "# time  -dEk/dt  enstrophy_dissipation\n";
        fout.precision(12);
        fout << std::scientific;

        // Custom time loop with periodic diagnostics
        double t = 0.0;
        int step = 0;
        double h = std::min({solver.dx, solver.dy, solver.dz});
        double t_next_dump = 0.0;
        double Ek_prev = solver.computeKineticEnergy();
        double t_prev = 0.0;

        // Write initial diagnostics
        double enst0 = solver.computeEnstrophy();
        double eps_enst0 = mu / rho0 * enst0;
        fout << t << "  " << 0.0 << "  " << eps_enst0 << "\n";
        fout.flush();
        std::printf("  t = %8.4f  -dEk/dt = %12.6e  enst_diss = %12.6e\n", t, 0.0, eps_enst0);

        t_next_dump += t_dump;

        while (t < T_final - 1e-14) {
            double S = solver.maxWavespeed();
            double dt = CFL * h / (S * (2.0 * N + 1.0));
            double nu = mu / rho0;
            double Np1d = (double)(N + 1);
            double lambda_visc = (2.0 * N + 1.0) * (2.0 * N + 1.0)
                               + sipC * Np1d * Np1d;
            double dt_visc = CFL * h * h / (nu * lambda_visc);
            dt = std::min(dt, dt_visc);
            if (t + dt > T_final) dt = T_final - t;

            solver.timeStep(dt);
            t += dt;
            step++;

            if (step % 100 == 0)
                std::printf("  step %d, t = %.6e, dt = %.6e\n", step, t, dt);

            if (t >= t_next_dump - 1e-14 || t >= T_final - 1e-14) {
                double Ek = solver.computeKineticEnergy();
                double eps_Ek = -(Ek - Ek_prev) / (t - t_prev);
                double enst = solver.computeEnstrophy();
                double eps_enst = mu / rho0 * enst;

                fout << t << "  " << eps_Ek << "  " << eps_enst << "\n";
                fout.flush();
                std::printf("  t = %8.4f  -dEk/dt = %12.6e  enst_diss = %12.6e\n",
                            t, eps_Ek, eps_enst);

                Ek_prev = Ek;
                t_prev = t;
                t_next_dump += t_dump;
            }
        }

        std::printf("  Finished: %d steps, t = %.10e\n", step, t);
        std::printf("  Diagnostics written to tgv_diagnostics.dat\n");
        solver.timers.summary();

    } else if (testCase == "viscous") {
        // ============================================================
        // Viscous convergence test: low-Mach TGV on [0, 2*pi]^3
        // ============================================================
        double Re   = getDouble(params, "Re", 100.0);
        double L_ref = 1.0;
        double nu   = tgv_U0 * L_ref / Re;
        double mu   = tgv_rho0 * nu;
        double sipC = getDouble(params, "sipC", 500.0);

        double xmin = 0.0, xmax = 2.0 * M_PI;
        double ymin = 0.0, ymax = 2.0 * M_PI;
        double zmin = 0.0, zmax = 2.0 * M_PI;
        double T_final = getDouble(params, "T_final", 0.1);

        std::printf("3D DG Navier-Stokes — Viscous Convergence Test (SIP, OCCA)\n");
        std::printf("  Nx=%d, Ny=%d, Nz=%d, N=%d\n", Nx, Ny, Nz, N);
        std::printf("  Domain: [0, 2pi]^3\n");
        std::printf("  Re = %.1f, mu = %.6e, Pr = %.2f, sipC = %.1f\n", Re, mu, Pr, sipC);
        std::printf("  T_final = %.2f, CFL = %.3f\n", T_final, CFL);

        DGSolver solver(Nx, Ny, Nz, N, xmin, xmax, ymin, ymax, zmin, zmax,
                        deviceMode, mu, Pr, sipC, rkScheme);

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
