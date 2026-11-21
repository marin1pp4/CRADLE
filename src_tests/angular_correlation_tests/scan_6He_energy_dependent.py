#!/usr/bin/env python3
"""
Energy-dependent beta-neutrino angular correlation for 6He.
Sequential diagnostic based on Behrens-Buehring form factors.

Nuclear inputs:
    - KSHELL OBTDs
    - Victor's FF.py, ME.py, NWF.py, IF.py, Utilities.py
    - Constants.py

IMPORTANT:
    This is a diagnostic calculation, NOT the complete
    Behrens-Buehring prediction.

    Coulomb functions are approximated as:
        Lambda_1 = 1
        eta_12 / Lambda_1 = 1
        mu_1 * gamma_1 = 1

Outputs:
    - CSV table
    - Three PNG figures
    - README file
"""

# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================
from pathlib import Path
from functools import lru_cache
import sys
import types
import warnings
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# 2. IMPORT VICTOR'S MODULES
# ============================================================
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

# AO is not required for this particular nuclear calculation.
# Provide a fallback if the module is unavailable.

try:
    import AO
except ImportError:
    sys.modules["AO"] = types.ModuleType("AO")

import Constants
import Utilities
import FF

# Use analytical angular coefficients instead of external tables.
Utilities.GKLs2 = lru_cache(maxsize=None)(Utilities.GKLs)

# Clear cached nuclear form factors before the calculation.
FF._FN_cache.clear()

# ============================================================
# 3. NUCLEAR TRANSITION PARAMETERS
# ============================================================

# Corrected KSHELL OBTDs:
# 6He(0+) -> 6Li(1+)

obtd_file = ROOT / "OBTD_R1_6He.txt"

if not obtd_file.exists(): raise FileNotFoundError(f"OBTD file not found: {obtd_file}")

(beta_type, mass_number, charge, Ji, parity, nucleus) = Utilities.find_nucleus(str(obtd_file))

# Validate nuclear transition.
if (mass_number, charge, Ji, beta_type) != (6, 2, 0.0, "beta-"):
    raise ValueError("Expected 6He(0+) beta-minus transition.")

# Weak coupling constants.
gv = 1.0
ga = 1.27

# Electron mass [keV].
me_keV = Constants.me

# Approximate beta-decay Q value [keV].
# Replace with a verified endpoint for precision calculations.
Q_keV = 3507.8

# Endpoint total electron energy in electron-mass units.
W0 = 1.0 + Q_keV / me_keV

# Nuclear radius in electron Compton wavelength units.
R = (Constants.r0 * mass_number**(1.0 / 3.0) / Constants.ERCWL)

print("\n========================================")
print("6He beta-neutrino angular correlation")
print("========================================")

print(f"Nucleus        : {nucleus}")
print(f"Mass number    : {mass_number}")
print(f"Initial spin   : {Ji}")
print(f"Beta type      : {beta_type}")

print(f"me             : {me_keV:.10f}")
print(f"r0             : {Constants.r0:.10f}")
print(f"rC             : {Constants.ERCWL:.10f}")
print(f"R              : {R:.10f}")
print(f"W0             : {W0:.10f}")
print(f"W0*R           : {W0*R:.10f}")


# ============================================================
# 4. CALCULATE NUCLEAR FORM FACTORS
# ============================================================

# Arguments required by FF.FNKLs().
ff_args = (gv, ga, W0, R, False, beta_type, str(obtd_file), None, "theo")

def form_factor(*indices):
    """
    Calculate a nuclear form factor using Victor's FF.py.
    """
    return FF.FNKLs(*indices, *ff_args)


with warnings.catch_warnings():
    warnings.simplefilter("ignore")

    # Fermi contribution.
    A0 = form_factor(0, 0, 0, 0, 1, 0, 0, 0)

    # Leading Gamow-Teller contribution.
    C0 = -form_factor(0, 1, 0, 1, 1, 0, 0, 0)

    # Additional form factors.
    F110 = form_factor(0, 1, 1, 0, 1, 0, 0, 0)
    F111 = form_factor(0, 1, 1, 1, 1, 0, 0, 0)


# Verify the pure Gamow-Teller limit.
if abs(A0) > 1e-12:
    raise AssertionError("Unexpected nonzero Fermi amplitude.")

if abs(C0) < 1e-12:
    raise AssertionError("Gamow-Teller amplitude is zero.")

# ============================================================
# 5. CONSTRUCT BEHRENS-BUEHRING COEFFICIENTS
# ============================================================

# E0_BB is a nuclear coefficient.
# It must not be confused with endpoint energy W0.
E0_BB = (np.sqrt(2.0 / 3.0) * F110 + F111 / np.sqrt(3.0))
F0_BB = (np.sqrt(2.0 / 3.0) * F110 - F111 / np.sqrt(3.0))
D0_BB = -(F110 / np.sqrt(3.0) + np.sqrt(2.0 / 3.0) * F111) / 3.0

# First correction to C0.
delta_C0 = (W0 * R / 3.0 * (-F110 / np.sqrt(3.0) + np.sqrt(2.0 / 3.0) * F111))
C0_corrected = C0 + delta_C0

# ============================================================
# 6. ANGULAR CORRELATION COEFFICIENTS
# ============================================================

# Leading-order correlation coefficient.
a_LO_value = -1.0 / 3.0

# Explicit E0_BB contribution to D1^0.
k = 4.0 * np.sqrt(2.0) / 9.0
D1_E0 = (a_LO_value - k * W0 * R * E0_BB / C0)

# Additional cross-term diagnostic.
D1_E0_cross = (a_LO_value - k * W0 * R * E0_BB / C0_corrected)

# ============================================================
# 7. ENERGY-DEPENDENT CONTRIBUTIONS
# ============================================================

# For 6He:
#
# alpha_beta_nu(W) =
#
# -(4 sqrt(2)/3) R/C0 *
# [E0_BB - (eta12/Lambda1)*F0_BB]
#
# Here we approximate eta12/Lambda1 = 1.

alpha_E = (-4.0 * np.sqrt(2.0) / 3.0 * R * E0_BB / C0)
alpha_F = (+4.0 * np.sqrt(2.0) / 3.0 * R * F0_BB / C0)

# Nuclear spectral coefficient b_BB.
# NOT the exotic Fierz interference coefficient.
b_BB = -2.0 * R * D0_BB / C0

print("\n========================================")
print("Nuclear coefficients")
print("========================================")

coefficients = {
    "A0": A0,
    "C0 leading": C0,
    "F110": F110,
    "F111": F111,
    "delta C0": delta_C0,
    "C0 corrected": C0_corrected,
    "E0_BB": E0_BB,
    "F0_BB": F0_BB,
    "D0_BB": D0_BB,
    "D1_E0": D1_E0,
    "D1_E0_cross": D1_E0_cross,
    "alpha_E": alpha_E,
    "alpha_F": alpha_F,
    "b_BB": b_BB
}

for name, value in coefficients.items():
    print(f"{name:20s}: {value:+.12f}")

# ============================================================
# 8. ELECTRON ENERGY GRID
# ============================================================

# Electron kinetic energy [keV].
# Exclude the exact endpoints.

T_e = np.linspace(50.0, Q_keV - 50.0, 350)

# Total electron energy in electron mass units.
W_e = 1.0 + T_e / me_keV

# Electron velocity divided by the speed of light.
beta_e = np.sqrt(1.0 - 1.0 / W_e**2)

# ============================================================
# 9. SEQUENTIAL CORRECTIONS
# ============================================================

# Case 0: Leading order.
a_LO = np.full_like(W_e, a_LO_value)

# Case 1: E0_BB contribution to D1^0.
a_D1 = np.full_like(W_e, D1_E0)

# Case 2: Add E0_BB contribution to alpha_beta_nu.
a_E = D1_E0 * (1.0 + alpha_E * W_e)

# Case 3: Add F0_BB contribution.
a_EF = D1_E0 * (1.0 + (alpha_E + alpha_F) * W_e)

# Case 4: Add nuclear b_BB contribution.
a_final = D1_E0 * (1.0 + (alpha_E + alpha_F) * W_e - b_BB / W_e)

# ============================================================
# 10. INDIVIDUAL CONTRIBUTIONS
# ============================================================
delta_D1 = a_D1 - a_LO
delta_alpha_E = a_E - a_D1
delta_alpha_F = a_EF - a_E
delta_b = a_final - a_EF

# Total deviation from leading order.
delta_a_total = a_final - a_LO

# Angular distribution slope coefficient.
beta_a = beta_e * a_final

# ============================================================
# 11. OUTPUT DIRECTORY
# ============================================================
output_dir = ROOT / "results_6He_energy_scan"
output_dir.mkdir(parents=True, exist_ok=True)

# ============================================================
# 12. EXPORT RESULTS TO CSV
# ============================================================
data = np.column_stack([
    T_e,
    W_e,
    beta_e,
    a_LO,
    a_D1,
    a_E,
    a_EF,
    a_final,
    delta_D1,
    delta_alpha_E,
    delta_alpha_F,
    delta_b,
    delta_a_total,
    beta_a
])


columns = [
    "T_e_keV",
    "W_e",
    "beta_e",
    "a_LO",
    "a_D1_E0",
    "a_plus_alpha_E0",
    "a_plus_alpha_F0",
    "a_plus_b_BB",
    "delta_D1",
    "delta_alpha_E0",
    "delta_alpha_F0",
    "delta_b_BB",
    "delta_a_total",
    "beta_a"
]

csv_path = output_dir / "6He_a_energy_diagnostic.csv"

np.savetxt(csv_path, data, delimiter=",", header=",".join(columns), comments="", fmt="%.12e")

print(f"\nCSV saved: {csv_path}")

# ============================================================
# 13. FIGURE 1: ENERGY-DEPENDENT COEFFICIENT
# ============================================================
plt.figure(figsize=(9, 6))
plt.plot(T_e, a_LO, label="Leading order", linestyle="--")
plt.plot(T_e, a_D1, label="D1: E0 contribution")
plt.plot(T_e, a_E, label="+ alpha(E0)")
plt.plot(T_e, a_EF, label="+ alpha(F0)")
plt.plot(T_e, a_final, label="+ nuclear b")
plt.xlabel("Electron kinetic energy [keV]")
plt.ylabel(r"$a_{\beta\nu}(T_e)$")
plt.title(r"$^6$He: energy-dependent angular correlation")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(output_dir / "6He_a_vs_energy.png", dpi=200)
plt.close()

# ============================================================
# 14. FIGURE 2: INDIVIDUAL CONTRIBUTIONS
# ============================================================
plt.figure(figsize=(9, 6))
plt.plot(T_e,delta_D1,label="D1 correction")
plt.plot(T_e,delta_alpha_E,label="alpha(E0)")
plt.plot(T_e, delta_alpha_F, label="alpha(F0)")
plt.plot(T_e, delta_b, label="nuclear b")
plt.plot(T_e, delta_a_total, label="Total selected corrections",linewidth=2)
plt.axhline(0.0, color="black", linewidth=0.8)
plt.xlabel("Electron kinetic energy [keV]")
plt.ylabel(r"$\delta a_{\beta\nu}$")
plt.title(r"$^6$He: individual correction contributions")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(output_dir / "6He_delta_a_contributions.png", dpi=200)
plt.close()

# ============================================================
# 15. FIGURE 3: ANGULAR DISTRIBUTIONS
# ============================================================
cos_theta = np.linspace(-1.0, 1.0, 401)

def a_energy(T):
    """
    Evaluate the diagnostic angular coefficient
    at electron kinetic energy T [keV].
    """
    W = 1.0 + T / me_keV

    return D1_E0 * (1.0 + (alpha_E + alpha_F) * W - b_BB / W)

def angular_pdf(T, cos_theta):
    """
    Conditional beta-neutrino angular distribution.

    P(cos(theta)|T) =
        1/2 * [1 + beta(T)*a(T)*cos(theta)]
    """

    W = 1.0 + T / me_keV
    beta = np.sqrt(1.0 - 1.0 / W**2)
    a = a_energy(T)

    return 0.5 * (1.0 + beta * a * cos_theta)


plt.figure(figsize=(9, 6))

selected_energies = [500.0, 2000.0, 3400.0]

for energy in selected_energies:
    pdf = angular_pdf(energy, cos_theta)
    plt.plot(cos_theta, pdf, label=f"T = {energy:.0f} keV")

# Reference distribution at beta -> 1.
plt.plot(
    cos_theta,
    0.5 * (1.0 + a_LO_value * cos_theta),
    linestyle="--",
    label="LO reference, beta = 1"
)

plt.xlabel(r"$\cos\theta_{e\nu}$")
plt.ylabel(r"$P(\cos\theta_{e\nu}|T_e)$")
plt.title(r"$^6$He: electron-antineutrino angular distributions")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(output_dir / "6He_angular_distributions.png", dpi=200)
plt.close()

# ============================================================
# 16. SAVE CALCULATION INFORMATION
# ============================================================
readme_path = output_dir / "readme.txt"

with open(readme_path, "w") as file:

    file.write(
        "6He beta-neutrino angular correlation\n"
    )

    file.write(
        "Sequential diagnostic calculation.\n\n"
    )

    file.write(
        "Coulomb functions approximated as unity.\n"
    )

    file.write(
        "Higher-order form factors are omitted.\n"
    )

    file.write(
        f"Q value used: {Q_keV} keV\n"
    )

    file.write(
        "W = 1 + T_e / m_e\n"
    )

    file.write(
        "Angular PDF = 1/2 [1 + beta*a*cos(theta)]\n"
    )

    file.write(
        "Not validated as complete CRADLE++ coefficient.\n"
    )


# ============================================================
# 17. PRINT SUMMARY
# ============================================================
print("\n========================================")
print("ENERGY-DEPENDENT RESULTS")
print("========================================")

for energy in selected_energies:

    a = a_energy(energy)

    print(
        f"T = {energy:7.1f} keV | "
        f"a = {a:+.9f} | "
        f"delta a = {a - a_LO_value:+.9f}"
    )


print("\n========================================")
print("OUTPUT FILES GENERATED")
print("========================================")

for file in sorted(output_dir.iterdir()):
    print(file.name)

print("\nCalculation completed.")
