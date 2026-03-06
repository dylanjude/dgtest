#pragma once
#include <vector>
#include <cmath>
#include <algorithm>

namespace basis {

// Compute Gauss-Legendre nodes and weights on [-1,1]
// N = number of quadrature points
inline void glNodesWeights(int N, std::vector<double>& x, std::vector<double>& w) {
    x.resize(N);
    w.resize(N);

    if (N == 1) {
        x[0] = 0.0;
        w[0] = 2.0;
        return;
    }

    // Evaluate Legendre polynomial and derivative using recurrence
    auto legendreP = [](int n, double xi, double& Pn, double& Pn_deriv) {
        double P0 = 1.0, P1 = xi;
        if (n == 0) { Pn = P0; Pn_deriv = 0.0; return; }
        if (n == 1) { Pn = P1; Pn_deriv = 1.0; return; }
        double Pk_1 = P0, Pk = P1;
        for (int k = 2; k <= n; ++k) {
            double Pk1 = ((2 * k - 1) * xi * Pk - (k - 1) * Pk_1) / k;
            Pk_1 = Pk;
            Pk = Pk1;
        }
        Pn = Pk;
        Pn_deriv = n * (Pk_1 - xi * Pk) / (1.0 - xi * xi);
    };

    // Initial guesses from Chebyshev nodes, then Newton iteration on P_N
    for (int i = 0; i < N; ++i) {
        double xi = -std::cos(M_PI * (2.0 * i + 1.0) / (2.0 * N));

        for (int iter = 0; iter < 100; ++iter) {
            double Pn, Pn_d;
            legendreP(N, xi, Pn, Pn_d);
            double delta = -Pn / Pn_d;
            xi += delta;
            if (std::abs(delta) < 1e-15) break;
        }
        x[i] = xi;
    }

    std::sort(x.begin(), x.end());

    // Weights: w_i = 2 / ((1 - x_i^2) * [P'_N(x_i)]^2)
    for (int i = 0; i < N; ++i) {
        double Pn, Pn_d;
        legendreP(N, x[i], Pn, Pn_d);
        w[i] = 2.0 / ((1.0 - x[i] * x[i]) * Pn_d * Pn_d);
    }
}

// Evaluate L2-orthonormal Legendre polynomial and its derivative at point x.
// phi_n(x) = sqrt((2n+1)/2) * P_n(x), so that integral_{-1}^{1} phi_i phi_j dx = delta_{ij}.
inline void legendreNorm(int n, double x, double& phi, double& dphi) {
    double P0 = 1.0, P1 = x;
    double dP0 = 0.0, dP1 = 1.0;

    if (n == 0) {
        double c = std::sqrt(0.5);
        phi = c * P0;
        dphi = c * dP0;
        return;
    }
    if (n == 1) {
        double c = std::sqrt(1.5);
        phi = c * P1;
        dphi = c * dP1;
        return;
    }

    for (int k = 1; k < n; ++k) {
        double P2 = ((2 * k + 1) * x * P1 - k * P0) / (k + 1);
        double dP2 = ((2 * k + 1) * (P1 + x * dP1) - k * dP0) / (k + 1);
        P0 = P1; P1 = P2;
        dP0 = dP1; dP1 = dP2;
    }

    double c = std::sqrt((2 * n + 1) / 2.0);
    phi = c * P1;
    dphi = c * dP1;
}

// Build modal basis and derivative matrices at quadrature points.
// Phi[q*Nmodes + k] = phi_k(xq[q])      (Nq x Nmodes, row-major)
// dPhi[q*Nmodes + k] = phi_k'(xq[q])    (Nq x Nmodes, row-major)
inline void modalBasisAndDerivMatrix(int Nmodes, int Nq, const double* xq,
                                     std::vector<double>& Phi,
                                     std::vector<double>& dPhi) {
    Phi.resize(Nq * Nmodes);
    dPhi.resize(Nq * Nmodes);
    for (int q = 0; q < Nq; ++q) {
        for (int k = 0; k < Nmodes; ++k) {
            double p, dp;
            legendreNorm(k, xq[q], p, dp);
            Phi[q * Nmodes + k] = p;
            dPhi[q * Nmodes + k] = dp;
        }
    }
}

// Evaluate all Nmodes orthonormal Legendre basis functions at a single point.
inline void modalBasisAt(int Nmodes, double x, double* phi) {
    for (int k = 0; k < Nmodes; ++k) {
        double dp;
        legendreNorm(k, x, phi[k], dp);
    }
}

} // namespace basis
