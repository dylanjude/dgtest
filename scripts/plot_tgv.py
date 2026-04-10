#!/usr/bin/env python3
"""Compare TGV diagnostics against reference DNS data.

Usage:
    python scripts/plot_tgv.py [tgv_diagnostics.dat ...]

If no files are given, defaults to tgv_diagnostics.dat in the current directory.
"""
import sys
import numpy as np
import matplotlib.pyplot as plt

# -- Load reference DNS data (Incompact3d 512^3, Dairay et al. JCP 2017) --
ref = np.loadtxt("reference/TGV_Re1600.dat")
t_ref = ref[:, 0]
eps_ref = ref[:, 2]       # -dEk/dt
enst_ref = ref[:, 4]      # <|omega|^2>/2
nu_ref = 1.0 / 1600.0
eps_enst_ref = 2.0 * nu_ref * enst_ref  # = nu * <|omega|^2>

# -- Load simulation data --
files = sys.argv[1:] if len(sys.argv) > 1 else ["tgv_diagnostics.dat"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Plot reference
ax1.plot(t_ref, eps_ref, "k-", lw=1.5, label="DNS 512³ (Dairay et al.)")
ax2.plot(t_ref, eps_enst_ref, "k-", lw=1.5, label="DNS 512³ (Dairay et al.)")

# Plot simulation results
colors = plt.cm.tab10.colors
for i, f in enumerate(files):
    data = np.loadtxt(f)
    t = data[:, 0]
    eps_Ek = data[:, 1]
    eps_enst = data[:, 2]

    # Extract label from header
    with open(f) as fh:
        header = fh.readline()
    label = header.strip("# \n") if header.startswith("#") else f

    c = colors[i % len(colors)]
    ax1.plot(t, eps_Ek, "o-", color=c, ms=3, lw=1, label=label)
    ax2.plot(t, eps_enst, "o-", color=c, ms=3, lw=1, label=label)

ax1.set_xlabel("t")
ax1.set_ylabel(r"$\varepsilon = -dE_k/dt$")
ax1.set_title("Energy dissipation rate")
ax1.legend(fontsize=8)
ax1.set_xlim(0, 20)
ax1.set_ylim(bottom=0)

ax2.set_xlabel("t")
ax2.set_ylabel(r"$\nu \langle|\omega|^2\rangle$")
ax2.set_title("Enstrophy-based dissipation rate")
ax2.legend(fontsize=8)
ax2.set_xlim(0, 20)
ax2.set_ylim(bottom=0)

fig.tight_layout()
plt.savefig("tgv_comparison.png", dpi=150)
print("Saved tgv_comparison.png")
plt.show()
