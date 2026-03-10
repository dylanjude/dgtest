#ifndef EULER_HELPERS_H
#define EULER_HELPERS_H

#include <cmath>

// Helper: Euler pressure
static double eulerPressure(const double rho, const double ru,
                            const double rv, const double E) {
  return (p_gamma - 1.0) * (E - 0.5 * (ru * ru + rv * rv) / rho);
}

// Helper: Euler flux
static void eulerFlux(const double *q, double *fx, double *fy) {
  const double rho = q[0];
  const double u   = q[1] / rho;
  const double v   = q[2] / rho;
  const double p   = eulerPressure(rho, q[1], q[2], q[3]);
  const double E   = q[3];

  fx[0] = q[1];
  fx[1] = q[1] * u + p;
  fx[2] = q[1] * v;
  fx[3] = (E + p) * u;

  fy[0] = q[2];
  fy[1] = q[2] * u;
  fy[2] = q[2] * v + p;
  fy[3] = (E + p) * v;
}

// Helper: Roe flux (normal = (nx, ny))
static void roeFluxDevice(const double *qL, const double *qR,
                          const double nx, const double ny,
                          double *flux) {
  const double rhoL = qL[0], uL = qL[1] / rhoL, vL = qL[2] / rhoL, EL = qL[3];
  const double pL = (p_gamma - 1.0) * (EL - 0.5 * rhoL * (uL * uL + vL * vL));
  const double HL = (EL + pL) / rhoL;

  const double rhoR = qR[0], uR = qR[1] / rhoR, vR = qR[2] / rhoR, ER = qR[3];
  const double pR = (p_gamma - 1.0) * (ER - 0.5 * rhoR * (uR * uR + vR * vR));
  const double HR = (ER + pR) / rhoR;

  const double sqrtRhoL = sqrt(rhoL);
  const double sqrtRhoR = sqrt(rhoR);
  const double denom = sqrtRhoL + sqrtRhoR;

  const double u_hat = (sqrtRhoL * uL + sqrtRhoR * uR) / denom;
  const double v_hat = (sqrtRhoL * vL + sqrtRhoR * vR) / denom;
  const double H_hat = (sqrtRhoL * HL + sqrtRhoR * HR) / denom;
  const double q2 = u_hat * u_hat + v_hat * v_hat;
  const double a_hat = sqrt((p_gamma - 1.0) * (H_hat - 0.5 * q2));

  const double Vn_hat = u_hat * nx + v_hat * ny;
  const double VnL = uL * nx + vL * ny;
  const double VnR = uR * nx + vR * ny;

  double lam1 = Vn_hat - a_hat;
  double lam2 = Vn_hat;
  double lam3 = Vn_hat;
  double lam4 = Vn_hat + a_hat;

  const double eps = 0.1 * a_hat;
  lam1 = (fabs(lam1) < eps) ? (lam1 * lam1 + eps * eps) / (2.0 * eps) : fabs(lam1);
  lam2 = (fabs(lam2) < eps) ? (lam2 * lam2 + eps * eps) / (2.0 * eps) : fabs(lam2);
  lam3 = (fabs(lam3) < eps) ? (lam3 * lam3 + eps * eps) / (2.0 * eps) : fabs(lam3);
  lam4 = (fabs(lam4) < eps) ? (lam4 * lam4 + eps * eps) / (2.0 * eps) : fabs(lam4);

  const double drho = rhoR - rhoL;
  const double du   = uR - uL;
  const double dv   = vR - vL;
  const double dp   = pR - pL;
  const double dVn  = VnR - VnL;

  const double rho_hat = sqrtRhoL * sqrtRhoR;
  const double w1 = (dp - rho_hat * a_hat * dVn) / (2.0 * a_hat * a_hat);
  const double w4 = (dp + rho_hat * a_hat * dVn) / (2.0 * a_hat * a_hat);
  const double w2 = drho - dp / (a_hat * a_hat);
  const double dVt = du * (-ny) + dv * nx;
  const double w3 = rho_hat * dVt;

  // Physical fluxes
  double fxL[p_Nfields], fyL[p_Nfields], fxR[p_Nfields], fyR[p_Nfields];
  eulerFlux(qL, fxL, fyL);
  eulerFlux(qR, fxR, fyR);

  double FL[p_Nfields], FR[p_Nfields];
  for (int k = 0; k < p_Nfields; ++k) {
    FL[k] = fxL[k] * nx + fyL[k] * ny;
    FR[k] = fxR[k] * nx + fyR[k] * ny;
  }

  // Right eigenvectors
  double r1[4],r2[4],r3[4],r4[4];

  r1[0] = 1.0;
  r1[1] = u_hat - a_hat * nx;
  r1[2] = v_hat - a_hat * ny;
  r1[3] = H_hat - a_hat * Vn_hat;

  r2[0] = 1.0;
  r2[1] = u_hat - a_hat * nx;
  r2[2] = v_hat - a_hat;
  r2[3] = 0.5 * q2;

  r3[0] = 0.0;
  r3[1] = -ny;
  r3[2] = nx;
  r3[3] = u_hat * (-ny) + v_hat * nx;

  r4[0] = 1.0;
  r4[1] = u_hat + a_hat * nx;
  r4[2] = v_hat + a_hat * ny;
  r4[3] = H_hat + a_hat * Vn_hat;

  for (int k = 0; k < p_Nfields; ++k) {
    const double dissipation = lam1 * w1 * r1[k] + lam2 * w2 * r2[k]
                             + lam3 * w3 * r3[k] + lam4 * w4 * r4[k];
    flux[k] = 0.5 * (FL[k] + FR[k] - dissipation);
  }
}

#endif
