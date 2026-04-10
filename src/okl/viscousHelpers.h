// ============================================================================
// viscousHelpers.h — Device-side helpers for compressible Navier-Stokes
// viscous fluxes and SIP (Symmetric Interior Penalty) method.
//
// The viscous stress tensor for a Newtonian fluid with constant dynamic
// viscosity mu:
//
//   tau_ij = mu * (du_i/dx_j + du_j/dx_i) - (2/3) * mu * div(u) * delta_ij
//
// The heat flux (Fourier's law):
//
//   q_j = -kappa * dT/dx_j
//
// where kappa = mu * gamma / ((gamma-1) * Pr) for an ideal gas.
//
// The viscous flux vectors Fv, Gv, Hv contribute to the momentum and
// energy equations (continuity has no viscous term):
//
//   Fv = [0, tau_xx, tau_xy, tau_xz, u*tau_xx + v*tau_xy + w*tau_xz + kappa*dT/dx]
//   Gv = [0, tau_xy, tau_yy, tau_yz, u*tau_xy + v*tau_yy + w*tau_yz + kappa*dT/dy]
//   Hv = [0, tau_xz, tau_yz, tau_zz, u*tau_xz + v*tau_yz + w*tau_zz + kappa*dT/dz]
// ============================================================================
#ifndef VISCOUS_HELPERS_H
#define VISCOUS_HELPERS_H

// Compute the three viscous flux vectors from primitive variables and their
// gradients.  dudx[3] = {du/dx, du/dy, du/dz}, etc.
static void viscousFlux(const double rho, const double u, const double v,
                        const double w,
                        const double dudx[3], const double dvdx[3],
                        const double dwdx[3], const double dTdx[3],
                        const double mu, const double kappa,
                        double *fvx, double *fvy, double *fvz) {
  const double divU = dudx[0] + dvdx[1] + dwdx[2];
  const double lambda = -2.0 / 3.0 * mu;  // bulk viscosity (Stokes hypothesis)

  // Stress tensor components
  const double tau_xx = 2.0 * mu * dudx[0] + lambda * divU;
  const double tau_yy = 2.0 * mu * dvdx[1] + lambda * divU;
  const double tau_zz = 2.0 * mu * dwdx[2] + lambda * divU;
  const double tau_xy = mu * (dudx[1] + dvdx[0]);
  const double tau_xz = mu * (dudx[2] + dwdx[0]);
  const double tau_yz = mu * (dvdx[2] + dwdx[1]);

  // x-direction viscous flux
  fvx[0] = 0.0;
  fvx[1] = tau_xx;
  fvx[2] = tau_xy;
  fvx[3] = tau_xz;
  fvx[4] = u * tau_xx + v * tau_xy + w * tau_xz + kappa * dTdx[0];

  // y-direction viscous flux
  fvy[0] = 0.0;
  fvy[1] = tau_xy;
  fvy[2] = tau_yy;
  fvy[3] = tau_yz;
  fvy[4] = u * tau_xy + v * tau_yy + w * tau_yz + kappa * dTdx[1];

  // z-direction viscous flux
  fvz[0] = 0.0;
  fvz[1] = tau_xz;
  fvz[2] = tau_yz;
  fvz[3] = tau_zz;
  fvz[4] = u * tau_xz + v * tau_yz + w * tau_zz + kappa * dTdx[2];
}

// Convert gradients of conserved variables to gradients of primitive variables
// at a single point.  dcons[5] is the gradient of [rho, ru, rv, rw, E] in one
// spatial direction.  dprim[4] receives [du, dv, dw, dT] in that direction.
static void conservedToPrimitiveGrad(const double rho, const double u,
                                     const double v, const double w,
                                     const double T, const double *dcons,
                                     double *dprim) {
  const double inv_rho = 1.0 / rho;
  // du/dx_j = (d(rho*u)/dx_j - u * drho/dx_j) / rho
  dprim[0] = (dcons[1] - u * dcons[0]) * inv_rho;  // du
  dprim[1] = (dcons[2] - v * dcons[0]) * inv_rho;  // dv
  dprim[2] = (dcons[3] - w * dcons[0]) * inv_rho;  // dw

  // dp/dx_j = (gamma-1)*(dE - 0.5*(u^2+v^2+w^2)*drho - rho*(u*du+v*dv+w*dw))
  const double q2 = u * u + v * v + w * w;
  const double dp = (p_gamma - 1.0) * (dcons[4] - 0.5 * q2 * dcons[0]
                     - rho * (u * dprim[0] + v * dprim[1] + w * dprim[2]));
  // dT/dx_j = (dp - T*drho) / rho
  dprim[3] = (dp - T * dcons[0]) * inv_rho;  // dT
}

// Compute the SIP symmetry flux: A_nn * [[U]].
//
// For a face with outward normal n, this computes the viscous flux in the
// normal direction using the solution jump [[U]] as the "gradient" in the
// normal direction.  This is the diffusion operator contracted with the jump:
//
//   sigma = Fv_n(avg_state, grad = [[U]] * sn * n)
//
// where sn = 2/h_n is the Jacobian scaling in the normal direction.
//
// avg_q[5]: average conserved state at the face
// jump[5]:  jump in conserved variables (qL - qR)
// nx,ny,nz: outward unit normal (+1 or -1 on Cartesian faces)
// sn:       Jacobian scaling in normal direction (sx, sy, or sz)
// mu, Pr:   viscosity and Prandtl number
// sigma[5]: output symmetry flux
static void sipSymmetryFlux(const double *avg_q, const double *jump,
                            const double nx, const double ny, const double nz,
                            const double sn,
                            const double mu, const double Pr,
                            double *sigma) {
  const double rho = avg_q[0];
  const double inv_rho = 1.0 / rho;
  const double u = avg_q[1] * inv_rho;
  const double v = avg_q[2] * inv_rho;
  const double w = avg_q[3] * inv_rho;
  const double q2 = u * u + v * v + w * w;
  const double p = (p_gamma - 1.0) * (avg_q[4] - 0.5 * rho * q2);
  const double T = p * inv_rho;

  // Convert jump in conserved variables to jump in primitive variables
  // using the average state
  double dprim[4];
  conservedToPrimitiveGrad(rho, u, v, w, T, jump, dprim);

  // Scale by sn to get "gradient" = sn * jump in normal direction
  const double du_jump = sn * dprim[0];
  const double dv_jump = sn * dprim[1];
  const double dw_jump = sn * dprim[2];
  const double dT_jump = sn * dprim[3];

  // Build velocity gradients assuming gradient only in normal direction:
  //   du_i/dx_j = du_i_jump * n_j
  const double dudx[3] = {du_jump * nx, du_jump * ny, du_jump * nz};
  const double dvdx[3] = {dv_jump * nx, dv_jump * ny, dv_jump * nz};
  const double dwdx[3] = {dw_jump * nx, dw_jump * ny, dw_jump * nz};
  const double dTdx[3] = {dT_jump * nx, dT_jump * ny, dT_jump * nz};

  const double kappa = mu * p_gamma / ((p_gamma - 1.0) * Pr);

  double fvx[5], fvy[5], fvz[5];
  viscousFlux(rho, u, v, w, dudx, dvdx, dwdx, dTdx, mu, kappa, fvx, fvy, fvz);

  // sigma = Fv . n  (normal component of the viscous flux)
  for (int i = 0; i < 5; ++i)
    sigma[i] = fvx[i] * nx + fvy[i] * ny + fvz[i] * nz;
}

#endif
