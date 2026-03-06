#pragma once
#include <vector>
#include <cmath>
#include <algorithm>

namespace basis {

// Compute Gauss-Legendre-Lobatto nodes and weights on [-1,1]
// N = number of points (polynomial order + 1)
inline void gllNodesWeights(int N, std::vector<double>& x, std::vector<double>& w) {
    x.resize(N);
    w.resize(N);

    if (N == 1) {
        x[0] = 0.0;
        w[0] = 2.0;
        return;
    }

    if (N == 2) {
        x[0] = -1.0; x[1] = 1.0;
        w[0] = 1.0;  w[1] = 1.0;
        return;
    }

    // Endpoints are fixed
    x[0] = -1.0;
    x[N - 1] = 1.0;

    // Interior points are roots of P'_{N-1}(x)
    // Use Chebyshev nodes as initial guess, then Newton iterate
    int M = N - 2; // number of interior points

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

    // GLL interior points are roots of P'_{N-1}(x),
    // which are the same as roots of (1-x^2)*P'_{N-1}(x)
    // Newton iteration on P'_{N-1}
    for (int i = 0; i < M; ++i) {
        // Initial guess: Chebyshev-type
        double xi = -std::cos(M_PI * (i + 1.0) / (N - 1.0));

        for (int iter = 0; iter < 100; ++iter) {
            double Pn, Pn_d;
            legendreP(N - 1, xi, Pn, Pn_d);
            // We want roots of P'_{N-1}. Use:
            // P'_n(x) = n*(P_{n-1}(x) - x*P_n(x)) / (1-x^2)
            // But more stable: use second derivative for Newton on P'_{N-1}
            // P''_n(x) = (2x P'_n - n(n+1)P_n) / (1-x^2)
            double dPn = Pn_d; // This is P'_{N-1}
            int n = N - 1;
            double d2Pn = (2.0 * xi * dPn - n * (n + 1.0) * Pn) / (1.0 - xi * xi);

            double delta = -dPn / d2Pn;
            xi += delta;
            if (std::abs(delta) < 1e-15) break;
        }
        x[i + 1] = xi;
    }

    // Sort nodes
    std::sort(x.begin(), x.end());

    // Weights: w_i = 2 / (N*(N-1)*[P_{N-1}(x_i)]^2)
    for (int i = 0; i < N; ++i) {
        double Pn, Pn_d;
        legendreP(N - 1, x[i], Pn, Pn_d);
        w[i] = 2.0 / (N * (N - 1.0) * Pn * Pn);
    }
}

// Evaluate j-th Lagrange basis polynomial at point xi
// given N nodes in x[]
inline double lagrangeBasis(int j, double xi, int N, const double* x) {
    double val = 1.0;
    for (int m = 0; m < N; ++m) {
        if (m != j) {
            val *= (xi - x[m]) / (x[j] - x[m]);
        }
    }
    return val;
}

// Compute differentiation matrix D[i][j] = l'_j(x_i)
// stored row-major: D[i*N + j]
inline void lagrangeDiffMatrix(int N, const double* x, std::vector<double>& D) {
    D.resize(N * N, 0.0);

    // Barycentric weights
    std::vector<double> bw(N, 1.0);
    for (int j = 0; j < N; ++j) {
        for (int m = 0; m < N; ++m) {
            if (m != j) bw[j] *= (x[j] - x[m]);
        }
        bw[j] = 1.0 / bw[j];
    }

    for (int i = 0; i < N; ++i) {
        double diag_sum = 0.0;
        for (int j = 0; j < N; ++j) {
            if (i != j) {
                D[i * N + j] = (bw[j] / bw[i]) / (x[i] - x[j]);
                diag_sum += D[i * N + j];
            }
        }
        D[i * N + i] = -diag_sum; // ensures partition of unity derivative
    }
}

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

// Derivative of j-th Lagrange basis polynomial at point xi
// given N nodes in x[]
inline double lagrangeBasisDeriv(int j, double xi, int N, const double* x) {
    double result = 0.0;
    for (int m = 0; m < N; ++m) {
        if (m == j) continue;
        double term = 1.0 / (x[j] - x[m]);
        for (int k = 0; k < N; ++k) {
            if (k != j && k != m) {
                term *= (xi - x[k]) / (x[j] - x[k]);
            }
        }
        result += term;
    }
    return result;
}

// Build interpolation matrix V[q*N_from + i] = l_i^{from}(x_to[q])
// V is (N_to x N_from), row-major
inline void interpMatrix(int N_from, const double* x_from,
                         int N_to, const double* x_to,
                         std::vector<double>& V) {
    V.resize(N_to * N_from);
    for (int q = 0; q < N_to; ++q) {
        for (int i = 0; i < N_from; ++i) {
            V[q * N_from + i] = lagrangeBasis(i, x_to[q], N_from, x_from);
        }
    }
}

// Build differentiation-interpolation matrix D[q*N_from + i] = l'_i^{from}(x_to[q])
// D is (N_to x N_from), row-major
inline void diffInterpMatrix(int N_from, const double* x_from,
                             int N_to, const double* x_to,
                             std::vector<double>& D) {
    D.resize(N_to * N_from);
    for (int q = 0; q < N_to; ++q) {
        for (int i = 0; i < N_from; ++i) {
            D[q * N_from + i] = lagrangeBasisDeriv(i, x_to[q], N_from, x_from);
        }
    }
}

} // namespace basis
