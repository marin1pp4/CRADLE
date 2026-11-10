import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ============================================================
# Numerical convergence study: 11C beta+ decay
# ============================================================

# Adaptive convergence settings
tolerance = 1e-4
consecutive_passes = 2

# Grid resolutions
N_E = np.array([11, 21, 41, 81, 161, 161])
N_uv = np.array([21, 41, 81, 161, 321, 641])

# Minimum angular distribution obtained from CRADLE++
W_min = np.array([
    0.0596237355,
    0.0589932759,
    0.0584830428,
    0.0584732819,
    0.0584272756,
    0.0584272756
])

# Previous high-resolution fixed-grid reference
W_ref = 0.0584282470

# Output directory
output_dir = Path("./figures")
output_dir.mkdir(parents=True, exist_ok=True)

# ============================================================
# Convergence plot
# ============================================================

fig, ax = plt.subplots(figsize=(8, 5))

ax.plot(
    N_uv,
    W_min,
    marker="o",
    linewidth=1.8,
    markersize=6,
    label="Grid refinement results"
)

ax.axhline(
    W_ref,
    linestyle="--",
    linewidth=1.5,
    label="Fixed-grid reference"
)

ax.set_xlabel(r"Angular grid resolution $N_u=N_v$")
ax.set_ylabel(r"Minimum angular distribution $W_{\min}$")

ax.set_title(
    r"Grid scan convergence for $^{11}$C"
    "\n"
    rf"$\varepsilon = {tolerance:.0e}$, "
    rf"consecutive passes = {consecutive_passes}"
)

# Convergence was achieved at Nu = Nv = 321
ax.scatter(
    321,
    0.0584272756,
    marker="*",
    s=180,
    zorder=5,
    label=r"Adaptive convergence ($\varepsilon=10^{-4}$)"
)

ax.grid(True, alpha=0.3)
ax.legend()

fig.tight_layout()

fig.savefig(
    output_dir / "gridscan_11C_convergence.pdf",
    bbox_inches="tight"
)

fig.savefig(
    output_dir / "gridscan_11C_convergence.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# ============================================================
# Adaptive convergence criterion
# ============================================================

# Data from the adaptive run with initial grid (11, 41, 41)
iterations = np.array([2, 3, 4])

delta = np.array([
    5.1023309212e-4,
    9.7608978728e-6,
    4.6006275682e-5
])

fig, ax = plt.subplots(figsize=(8, 5))

ax.plot(
    iterations,
    delta,
    marker="o",
    linewidth=1.8,
    label=r"$\Delta_k = |W_{\min}^{(k)}-W_{\min}^{(k-1)}|$"
)

ax.axhline(
    tolerance,
    linestyle="--",
    linewidth=1.5,
    label=rf"Tolerance $\varepsilon={tolerance:.0e}$"
)

ax.axvline(
    4,
    linestyle=":",
    alpha=0.7,
    label="Convergence achieved"
)

ax.set_yscale("log")

ax.set_xlabel("Iteration")
ax.set_ylabel(r"Absolute minimum difference $\Delta_k$")

ax.set_title(r"Adaptive convergence criterion for $^{11}$C")

ax.set_xticks(iterations)
ax.grid(True, alpha=0.3)
ax.legend()

fig.tight_layout()

fig.savefig(
    output_dir / "gridscan_11C_convergence_criterion.pdf",
    bbox_inches="tight"
)

fig.savefig(
    output_dir / "gridscan_11C_convergence_criterion.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
