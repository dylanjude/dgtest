// ============================================================================
// eulerHelpers.h — Device-side helpers for the 3D compressible Euler equations
//
// The 3D Euler equations in conservative form:
//
//   dU/dt + dF/dx + dG/dy + dH/dz = 0
//
// where the conserved variable vector is:
//
//   U = [rho, rho*u, rho*v, rho*w, E]     (5 components)
//
// rho = density, (u,v,w) = velocity, E = total energy per unit volume.
// Pressure is recovered from the equation of state (ideal gas):
//
//   p = (gamma - 1) * (E - 0.5 * rho * (u^2 + v^2 + w^2))
//
// The three flux vectors are:
//
//   F (x-flux)           G (y-flux)           H (z-flux)
//   --------             --------             --------
//   rho*u                rho*v                rho*w
//   rho*u^2 + p          rho*u*v              rho*u*w
//   rho*u*v              rho*v^2 + p          rho*v*w
//   rho*u*w              rho*v*w              rho*w^2 + p
//   (E + p)*u            (E + p)*v            (E + p)*w
//
// ============================================================================
#ifndef EULER_HELPERS_H
#define EULER_HELPERS_H

#include <cmath>

// Compute pressure from conserved variables via the ideal gas equation of state.
//   p = (gamma - 1) * (E - kinetic_energy)
// where kinetic_energy = 0.5 * (ru^2 + rv^2 + rw^2) / rho.
static double eulerPressure(const double rho, const double ru,
                            const double rv, const double rw,
                            const double E) {
  return (p_gamma - 1.0) * (E - 0.5 * (ru * ru + rv * rv + rw * rw) / rho);
}

// Compute the three Euler flux vectors F, G, H from the conserved state q.
// Each flux is a 5-component vector written to fx (x-flux), fy (y-flux), fz (z-flux).
static void eulerFlux(const double *q, double *fx, double *fy, double *fz) {
  const double rho = q[0];
  const double u   = q[1] / rho;  // x-velocity
  const double v   = q[2] / rho;  // y-velocity
  const double w   = q[3] / rho;  // z-velocity
  const double p   = eulerPressure(rho, q[1], q[2], q[3], q[4]);
  const double E   = q[4];

  // F (x-direction flux)
  fx[0] = q[1];           // rho*u
  fx[1] = q[1] * u + p;   // rho*u^2 + p
  fx[2] = q[1] * v;       // rho*u*v
  fx[3] = q[1] * w;       // rho*u*w
  fx[4] = (E + p) * u;    // (E+p)*u

  // G (y-direction flux)
  fy[0] = q[2];           // rho*v
  fy[1] = q[2] * u;       // rho*v*u
  fy[2] = q[2] * v + p;   // rho*v^2 + p
  fy[3] = q[2] * w;       // rho*v*w
  fy[4] = (E + p) * v;    // (E+p)*v

  // H (z-direction flux)
  fz[0] = q[3];           // rho*w
  fz[1] = q[3] * u;       // rho*w*u
  fz[2] = q[3] * v;       // rho*w*v
  fz[3] = q[3] * w + p;   // rho*w^2 + p
  fz[4] = (E + p) * w;    // (E+p)*w
}

// ============================================================================
// 3D Roe approximate Riemann solver
//
// Computes the numerical flux F*(qL, qR, n) across a face with outward normal
// n = (nx, ny, nz).  In DG, we need a numerical flux at element interfaces
// because the solution is discontinuous there — the Riemann solver provides
// a unique flux that couples neighboring elements.
//
// The Roe flux is:
//   F* = 0.5 * (F_n(qL) + F_n(qR) - |A_hat| * (qR - qL))
//
// where F_n = F*nx + G*ny + H*nz is the normal flux and |A_hat| is the
// Roe-averaged flux Jacobian evaluated with |eigenvalues|.  The dissipation
// term |A_hat|*(qR-qL) is expanded using the eigendecomposition:
//
//   |A_hat|*dq = sum_i |lambda_i| * w_i * r_i
//
// For the 3D Euler equations there are 5 eigenvalues of the normal flux
// Jacobian:
//   lambda_1 = Vn - a    (left-running acoustic wave)
//   lambda_2 = Vn        (entropy wave, multiplicity 3 in 3D)
//   lambda_3 = Vn        (tangential shear, first direction)
//   lambda_4 = Vn        (tangential shear, second direction)
//   lambda_5 = Vn + a    (right-running acoustic wave)
//
// where Vn = u*nx + v*ny + w*nz is the normal velocity and a is sound speed.
//
// Instead of constructing explicit tangent vectors for the shear waves
// (which requires special-casing for different normal directions), we use
// the tangential velocity jump approach:
//   dut = dvel - dVn * n   (tangential component of velocity jump)
//   tangential dissipation = rho_hat * |lambda_2| * [0, dut, u_hat . dut]
//
// This gives the same result as the explicit eigenvector approach but is
// cleaner in 3D because it avoids arbitrary tangent vector construction.
//
// The Harten entropy fix smooths eigenvalues near zero to prevent expansion
// shocks (non-physical entropy-violating solutions).
// ============================================================================
static void roeFluxDevice(const double *qL, const double *qR,
                          const double nx, const double ny, const double nz,
                          double *flux) {
  // ---- Extract primitive variables from left and right states ----
  const double rhoL = qL[0], uL = qL[1] / rhoL, vL = qL[2] / rhoL, wL = qL[3] / rhoL, EL = qL[4];
  const double pL = (p_gamma - 1.0) * (EL - 0.5 * rhoL * (uL * uL + vL * vL + wL * wL));
  const double HL = (EL + pL) / rhoL;  // total enthalpy (H = (E+p)/rho)

  const double rhoR = qR[0], uR = qR[1] / rhoR, vR = qR[2] / rhoR, wR = qR[3] / rhoR, ER = qR[4];
  const double pR = (p_gamma - 1.0) * (ER - 0.5 * rhoR * (uR * uR + vR * vR + wR * wR));
  const double HR = (ER + pR) / rhoR;

  // ---- Roe averages ----
  // The Roe average state uses density-weighted averaging:
  //   u_hat = (sqrt(rhoL)*uL + sqrt(rhoR)*uR) / (sqrt(rhoL) + sqrt(rhoR))
  // This ensures that the linearized Riemann problem is consistent with the
  // Rankine-Hugoniot jump conditions.
  const double sqrtRhoL = sqrt(rhoL);
  const double sqrtRhoR = sqrt(rhoR);
  const double denom = sqrtRhoL + sqrtRhoR;

  const double u_hat = (sqrtRhoL * uL + sqrtRhoR * uR) / denom;
  const double v_hat = (sqrtRhoL * vL + sqrtRhoR * vR) / denom;
  const double w_hat = (sqrtRhoL * wL + sqrtRhoR * wR) / denom;
  const double H_hat = (sqrtRhoL * HL + sqrtRhoR * HR) / denom;
  const double q2 = u_hat * u_hat + v_hat * v_hat + w_hat * w_hat;
  const double a_hat = sqrt((p_gamma - 1.0) * (H_hat - 0.5 * q2)); // Roe sound speed

  // Normal velocity at the Roe state and left/right states
  const double Vn_hat = u_hat * nx + v_hat * ny + w_hat * nz;
  const double VnL = uL * nx + vL * ny + wL * nz;
  const double VnR = uR * nx + vR * ny + wR * nz;

  // ---- Eigenvalues of the normal flux Jacobian ----
  double lam1 = Vn_hat - a_hat;  // left acoustic
  double lam2 = Vn_hat;          // entropy + shear (multiplicity 3)
  double lam5 = Vn_hat + a_hat;  // right acoustic

  // Harten entropy fix: replace |lam| with a smooth function near zero.
  // Without this, the solver can admit non-physical expansion shocks at
  // sonic points (where an eigenvalue crosses zero).
  const double eps = 0.1 * a_hat;
  lam1 = (fabs(lam1) < eps) ? (lam1 * lam1 + eps * eps) / (2.0 * eps) : fabs(lam1);
  lam2 = (fabs(lam2) < eps) ? (lam2 * lam2 + eps * eps) / (2.0 * eps) : fabs(lam2);
  lam5 = (fabs(lam5) < eps) ? (lam5 * lam5 + eps * eps) / (2.0 * eps) : fabs(lam5);

  // ---- Jumps across the interface ----
  const double drho = rhoR - rhoL;
  const double du   = uR - uL;
  const double dv   = vR - vL;
  const double dw   = wR - wL;
  const double dp   = pR - pL;
  const double dVn  = VnR - VnL;  // normal velocity jump

  const double rho_hat = sqrtRhoL * sqrtRhoR;  // Roe-averaged density

  // ---- Wave strengths ----
  // These coefficients tell us "how much" of each wave is present in the jump.
  // Derived by projecting the jump dq onto the right eigenvectors.
  const double w1 = (dp - rho_hat * a_hat * dVn) / (2.0 * a_hat * a_hat);  // left acoustic
  const double w5 = (dp + rho_hat * a_hat * dVn) / (2.0 * a_hat * a_hat);  // right acoustic
  const double w2 = drho - dp / (a_hat * a_hat);                            // entropy

  // ---- Tangential velocity jump ----
  // In 3D, the shear waves carry tangential velocity jumps. Rather than
  // constructing two tangent vectors t1, t2 (which requires special-casing),
  // we compute dut = du - dVn*n directly. This vector lies in the face plane.
  const double dut_x = du - dVn * nx;
  const double dut_y = dv - dVn * ny;
  const double dut_z = dw - dVn * nz;

  // ---- Physical normal fluxes from left and right states ----
  double fxL[p_Nfields], fyL[p_Nfields], fzL[p_Nfields];
  double fxR[p_Nfields], fyR[p_Nfields], fzR[p_Nfields];
  eulerFlux(qL, fxL, fyL, fzL);
  eulerFlux(qR, fxR, fyR, fzR);

  // F_n = F*nx + G*ny + H*nz  (normal component of the flux)
  double FL[p_Nfields], FR[p_Nfields];
  for (int k = 0; k < p_Nfields; ++k) {
    FL[k] = fxL[k] * nx + fyL[k] * ny + fzL[k] * nz;
    FR[k] = fxR[k] * nx + fyR[k] * ny + fzR[k] * nz;
  }

  // ---- Dissipation = sum |lam_i| * w_i * r_i ----
  // The right eigenvectors for the 3D Euler system are:
  //   r1 (left acoustic):  [1, u-a*nx, v-a*ny, w-a*nz, H-a*Vn]
  //   r2 (entropy):        [1, u,      v,      w,      q^2/2  ]
  //   r3,r4 (shear):       [0, t_x,    t_y,    t_z,    u.t    ]  (two tangent dirs)
  //   r5 (right acoustic): [1, u+a*nx, v+a*ny, w+a*nz, H+a*Vn]
  //
  // The shear contribution collapses to: rho_hat * |lam2| * [0, dut, u.dut]
  const double udut = u_hat * dut_x + v_hat * dut_y + w_hat * dut_z;

  double diss[p_Nfields];
  diss[0] = lam1 * w1 + lam2 * w2 + lam5 * w5;
  diss[1] = lam1 * w1 * (u_hat - a_hat * nx) + lam2 * (w2 * u_hat + rho_hat * dut_x)
          + lam5 * w5 * (u_hat + a_hat * nx);
  diss[2] = lam1 * w1 * (v_hat - a_hat * ny) + lam2 * (w2 * v_hat + rho_hat * dut_y)
          + lam5 * w5 * (v_hat + a_hat * ny);
  diss[3] = lam1 * w1 * (w_hat - a_hat * nz) + lam2 * (w2 * w_hat + rho_hat * dut_z)
          + lam5 * w5 * (w_hat + a_hat * nz);
  diss[4] = lam1 * w1 * (H_hat - a_hat * Vn_hat) + lam2 * (w2 * 0.5 * q2 + rho_hat * udut)
          + lam5 * w5 * (H_hat + a_hat * Vn_hat);

  // ---- Final Roe flux: average of physical fluxes minus dissipation ----
  for (int k = 0; k < p_Nfields; ++k) {
    flux[k] = 0.5 * (FL[k] + FR[k] - diss[k]);
  }
}

#endif
