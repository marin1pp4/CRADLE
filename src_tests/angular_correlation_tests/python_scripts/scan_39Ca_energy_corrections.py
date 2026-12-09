#!/usr/bin/env python3
"""
39Ca -> 39K (beta+) : a_beta_nu(W), A_beta(W), B_nu(W)
=====================================================

PURPOSE
-------
Compute simple, energy-dependent beta-decay correlation coefficients for
39Ca(3/2+) -> 39K(3/2+) + e+ + nu_e. Compare leading order (LO) with selected
nuclear / recoil corrections. Save numerical results and figures.

HOW TO RUN
----------
From the folder containing this script:

  # Easy option: reuse already-computed nuclear form factors.
  python scan_39Ca_energy_corrections.py --ff-json form_factors_39Ca_ga1_CVC_true.json

  # Compute form factors from a converted KSHELL OBTD file:
  python scan_39Ca_energy_corrections.py --obtd OBTD_R0123_39Ca_USDB_for_BFF.txt

  # Choose the output directory and energy scan resolution:
  python scan_39Ca_energy_corrections.py --ff-json form_factors_39Ca_ga1_CVC_true.json \
      --out results_39Ca_new --points 500

INPUTS
------
Choose exactly ONE of:
  --ff-json FILE : JSON with F0000, F0101, F0110, F0111, F1000, F0211. Only numpy and
                   matplotlib are needed to calculate the energy scan.
  --obtd FILE    : converted KSHELL OBTDs, containing K=0, K=1 and K=2.
                   Also needs Victor's FF.py and its nuclear dependencies.

Optional arguments: --include-h0, --endpoint (keV), --gv, --ga, --points, --out.
The endpoint is the MAXIMUM POSITRON KINETIC ENERGY, not W0 itself.

OUTPUTS
-------
Inside the --out folder:
  39Ca_minimal_scan.csv       : all scan curves (including beta*a and beta*A)
  39Ca_a_vs_energy.png       : positron-neutrino correlation
  39Ca_A_vs_energy.png       : beta asymmetry
  39Ca_B_vs_energy.png       : neutrino asymmetry
  39Ca_delta_B_vs_energy.png : recoil contributions to B
  39Ca_delta_vs_energy.png   : all three changes relative to LO
  readme.txt                : numerical constants, nuclear inputs, assumptions

PHYSICAL SCOPE AND CONVENTIONS
------------------------------
- beta+ decay, Ji=Jf=3/2, both states have positive parity. W = E_pos_total / m_e; p = sqrt(W^2-1);
  beta_e = p/W; T_e = (W-1)*m_e.
- Electron and nuclear masses are specified in keV/c^2; nuclear radius in
  units of the electron reduced Compton wavelength (dimensionless).
- 'A0' and 'C0' denote Behrens-Buehring (BB) nuclear amplitudes, NOT the
  physical beta-asymmetry A_beta. Holstein c1 = - C0 (sign convention).
- a_beta_nu and A_beta: selected BB diagnostic corrections; omitted higher
  orders, alpha*Z terms and complete electron Coulomb functions.
- B_nu: Holstein (1974) Eq. (51) and Appendix B, selected first-order recoil
  terms with Fermi (a1), Gamow-Teller (c1), weak magnetism (b).
  d, c2, and other induced form factors are set to zero. The ratio is
  expanded to first order in 1/M. Beta+ (lower) signs are used.
- a/A and B use DIFFERENT truncations. Do not interpret them as one
  uniformly ordered calculation. The values are diagnostic, not precision
  predictions. The angular conventions must match the event generator.

HOW TO ADD A CORRECTION
-----------------------
1. If it needs a new form factor, add its name in read_form_factors() and
   its FF.FNKLs(...) call in calculate_form_factors_from_obtd().
2. Add its formula in nuclear_corrections() (for BB) or
   calculate_B_correlation() (for Holstein).
3. Add a new intermediate curve in the corresponding calculate_* function.
4. Add that curve to the CSV results and (if useful) to make_plots().
5. Record the source equation, size of the term, and approximations here.
"""

# ============================================================================
# 1. IMPORTS: common Python tools; NO BB.py or HolsteinP.py imports
# ============================================================================
import argparse
import json
import math
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


# ============================================================================
# 2. PHYSICAL CONSTANTS AND TRANSITION SETTINGS
#    Modify this section when changing the physical case.
# ============================================================================
M_E_KEV = 510.9989461        # Electron/positron rest energy: m_e*c^2 [keV]
M_N_KEV = (938272.046 + 939565.4133) / 2.0  # Average nucleon m_N*c^2 [keV]
R0_FM = 1.2                # Nuclear radius parameter [fm]
ELECTRON_COMPTON_FM = 386.15926744  # Reduced electron Compton wavelength [fm]
MASS_NUMBER = 39           # Parent mass number A (39Ca)
PARENT_Z = 20              # Proton number of 39Ca
INITIAL_SPIN = 1.5         # Ji = 3/2
FINAL_SPIN = 1.5           # Jf = 3/2
BETA_TYPE = 'beta+'        # Positron emission; sign convention is essential

DEFAULT_ENDPOINT_KEV = 5502.5021  # Approximate positron kinetic endpoint [keV]
DEFAULT_GV = 1.0
DEFAULT_GA = 1.0  # Effective g_A chosen for this study; not an automatic quenching calculation
DEFAULT_POINTS = 350
USE_CVC = True              # As in the manually validated BFF calculation


# ============================================================================
# 3. INPUT SETTINGS AND KINEMATIC QUANTITIES
# ============================================================================
def read_command_line():
    """Read optional settings using a conventional command-line interface."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument('--ff-json', type=Path, help='JSON with six precomputed form factors')
    input_group.add_argument('--obtd', type=Path, help='KSHELL OBTD with K=0, K=1 and K=2')
    parser.add_argument('--include-h0', action='store_true',
                        help='Include the H0 correction to A_beta (requires K=2 OBTD or F0211 in JSON)')
    parser.add_argument('--endpoint', type=float, default=DEFAULT_ENDPOINT_KEV,
                        help='Maximum positron kinetic energy [keV]')
    parser.add_argument('--gv', type=float, default=DEFAULT_GV, help='Vector coupling (OBTD mode)')
    parser.add_argument('--ga', type=float, default=DEFAULT_GA, help='Axial coupling (OBTD mode)')
    parser.add_argument('--points', type=int, default=DEFAULT_POINTS, help='Energy-grid points')
    parser.add_argument('--out', type=Path, default=Path('results_39Ca_minimal'),
                        help='Directory for CSV, figures and readme')
    args = parser.parse_args()
    if args.endpoint <= 10:
        parser.error('--endpoint must be larger than 10 keV')
    if args.points < 10:
        parser.error('--points must be at least 10')
    return args


def nuclear_radius():
    """Nuclear radius in units of the reduced electron Compton wavelength."""
    return R0_FM * MASS_NUMBER**(1.0/3.0) / ELECTRON_COMPTON_FM


def make_energy_grid(endpoint_kev, points):
    """Create positron kinetic energy T, total energy W and speed beta."""
    T = np.linspace(5.0, endpoint_kev - 5.0, points)  # Avoid exact endpoints
    W = 1.0 + T / M_E_KEV
    beta = np.sqrt(1.0 - 1.0 / W**2)
    W0 = 1.0 + endpoint_kev / M_E_KEV
    return T, W, beta, W0


# ============================================================================
# 4. NUCLEAR FORM FACTORS (ONE CLEAR PLACE TO ADD NEW FORM FACTORS)
# ============================================================================
def read_form_factors(args):
    """Read precomputed form factors or calculate them using Victor's FF.py."""
    if args.ff_json is not None:
        with open(args.ff_json, 'r') as file:
            values = json.load(file)
        names = ['F0000', 'F0101', 'F0110', 'F0111', 'F1000', 'F0211']
        for name in names:
            if name not in values:
                raise ValueError('The JSON file is missing: ' + name)
        ff = {name: float(values[name]) for name in names}
        return ff

    return calculate_form_factors_from_obtd(args)


def calculate_form_factors_from_obtd(args):
    """Call the nuclear form-factor routine only when starting from OBTDs.

    The actual physics is calculated by FF.FNKLs. Its dependencies on
    ME/NWF/IF/Utilities/Constants remain necessary in this input mode.
    """
    if not args.obtd.is_file():
        raise FileNotFoundError('OBTD file does not exist: ' + str(args.obtd))

    # Compatibility with the original FF.py setup (not needed in JSON mode).
    import sys
    import types
    from functools import lru_cache
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        import AO  # Optional import in one branch of Victor's modules
    except ImportError:
        sys.modules['AO'] = types.ModuleType('AO')
    import Utilities
    import FF

    Utilities.GKLs2 = lru_cache(maxsize=None)(Utilities.GKLs)
    if hasattr(FF, '_FN_cache'):
        FF._FN_cache.clear()  # Cached values must not leak between nuclei

    decay_type, mass, charge, spin, delta_spin, _ = Utilities.find_nucleus(str(args.obtd))
    if (decay_type != BETA_TYPE or mass != MASS_NUMBER or charge != PARENT_Z
            or not np.isclose(spin, INITIAL_SPIN) or not np.isclose(float(delta_spin), 0.0)):
        raise ValueError('Expected OBTD header: # beta+ 39 20 1.5 0.0 Ca #')
    if not Utilities.read_obtd_lines(str(args.obtd), 0):
        raise ValueError('Missing K=0 (Fermi) densities')
    if not Utilities.read_obtd_lines(str(args.obtd), 1):
        raise ValueError('Missing K=1 (Gamow-Teller) densities')
    if not Utilities.read_obtd_lines(str(args.obtd), 2):
        raise ValueError('Missing K=2 densities required for F0211')

    W0 = 1.0 + args.endpoint / M_E_KEV
    R = nuclear_radius()
    common = (args.gv, args.ga, W0, R, USE_CVC, BETA_TYPE,
              str(args.obtd), None, 'theo') # CVC choice is defined above

    def form_factor(indices):
        result = FF.FNKLs(*indices, *common)
        if abs(np.imag(result)) > 1e-10:
            raise ValueError('Complex form factor; check FF.py: ' + str(result))
        return float(np.real(result))

    # Every item below is ONE form-factor calculation. Add new ones here.
    F0000 = form_factor((0, 0, 0, 0, 1, 0, 0, 0))
    F0101 = form_factor((0, 1, 0, 1, 1, 0, 0, 0))  # BB sign convention
    F0110 = form_factor((0, 1, 1, 0, 1, 0, 0, 0))
    F0111 = form_factor((0, 1, 1, 1, 1, 0, 0, 0))
    F1000 = form_factor((1, 0, 0, 0, 1, 0, 0, 0))
    F0211 = form_factor((0, 2, 1, 1, 1, 0, 0, 0))

    return {'F0000': F0000, 'F0101': F0101, 'F0110': F0110,
            'F0111': F0111, 'F1000': F1000, 'F0211': F0211}


# ============================================================================
# 5. SELECTED NUCLEAR CORRECTIONS (BB FORMALISM)
# ============================================================================
def nuclear_corrections(ff, W0, R):
    """Compute the small selection of BB nuclear terms used in the original script.

    Ignored here: correction to A0, higher H0 terms, R^2 and alpha*Z contributions,
    full Coulomb radial factors; NOT a complete first-order BB expansion.
    """
    U = ff['F0110']
    V = ff['F0111']
    F1000 = ff['F1000']
    F0211 = ff['F0211']

    delta_A0 = 0.0  # Intentional simplification, not a selection rule
    delta_C0 = W0 * R / 3.0 * (-U/math.sqrt(3.0) + math.sqrt(2.0/3.0)*V)
    A1 = 2.0 * W0 * R / 9.0 * F1000
    C1 = -(2.0/3.0)**1.5 * V
    E0 = math.sqrt(2.0/3.0)*U + V/math.sqrt(3.0)
    F0 = math.sqrt(2.0/3.0)*U - V/math.sqrt(3.0)
    H0 = -F0211  # BB (14.449), leading term only

    return {'delta_A0': delta_A0, 'delta_C0': delta_C0,
            'A1': A1, 'C1': C1, 'E0': E0, 'F0': F0, 'H0': H0}


# ============================================================================
# 6. ELECTRON--NEUTRINO CORRELATION a_beta_nu(W) [BB]
# ============================================================================
def calculate_a_correlation(W, beta, ff, corrections, W0, R):
    """Add one selected term at a time, matching the earlier diagnostic script."""
    A0, C0 = ff['F0000'], -ff['F0101']
    A = A0 + corrections['delta_A0']
    C = C0 + corrections['delta_C0']
    A1, C1 = corrections['A1'], corrections['C1']
    E0, F0 = corrections['E0'], corrections['F0']

    norm_LO = A0**2 + C0**2
    norm = A**2 + C**2
    a_LO_number = (A0**2 - C0**2/3.0) / norm_LO
    a_amplitudes_number = (A**2 - C**2/3.0) / norm

    # BB (14.198-14.200): selected E0 piece of D1^0.
    D1 = a_amplitudes_number - (4.0*math.sqrt(2.0)/9.0)*W0*R*C*E0/norm

    # Selected recoil and E0/F0 contributions; Coulomb factors = 1.
    recoil = W * (8.0/3.0)*R*A*C*(A1*C-C1*A)/norm**2
    energy_E0 = W * (4.0*math.sqrt(2.0)/9.0)*R*C*E0/norm
    energy_F0 = -W * (4.0*math.sqrt(2.0)/9.0)*R*C*F0/norm

    a_LO = np.full_like(W, a_LO_number)
    a_amplitudes = np.full_like(W, a_amplitudes_number)
    a_D1 = np.full_like(W, D1)
    a_recoil = a_D1 + recoil
    a_plus_E0 = a_recoil + energy_E0
    a_final = a_plus_E0 + energy_F0

    return {'a_LO': a_LO, 'a_amplitudes': a_amplitudes,
            'a_D1': a_D1, 'a_recoil': a_recoil,
            'a_plus_E0': a_plus_E0, 'a_final': a_final,
            'delta_a': a_final-a_LO, 'beta_a': beta*a_final}


# ============================================================================
# 7. BETA ASYMMETRY A_beta(W) [BB]
# ============================================================================
def calculate_A_correlation(W, beta, ff, corrections, R, include_h0=False):
    """BB (14.147-14.149), simplified for mirror J=3/2 -> J=3/2 beta+."""
    A0, C0 = ff['F0000'], -ff['F0101']
    A = A0 + corrections['delta_A0']
    C = C0 + corrections['delta_C0']
    A1, C1, F0, H0 = corrections['A1'], corrections['C1'], corrections['F0'], corrections['H0']

    J = INITIAL_SPIN
    gamma_ratio = math.sqrt(2.0*J*(J+1.0))
    norm_LO = A0**2 + C0**2
    norm = A**2 + C**2

    # Mirror beta+ LO, with the BB angular and polarization conventions.
    A_LO_number = (C0**2 - math.sqrt(2.0)*gamma_ratio*A0*C0) / ((J+1.0)*norm_LO)
    A_amplitudes_number = (C**2 - math.sqrt(2.0)*gamma_ratio*A*C) / ((J+1.0)*norm)

    # Retained A1,C1 recoil piece; H0 is optional; Coulomb functions set to 1.
    energy_recoil = (W*R*(A*C1-C*A1)
                     * (2.0*C*A + math.sqrt(2.0)*gamma_ratio*(C*C-A*A))
                     / ((J+1.0)*norm**2))
    energy_F0 = (W*math.sqrt(2.0)/3.0*R
                 *(C+math.sqrt(2.0)*gamma_ratio*A)*F0 / ((J+1.0)*norm))
    # BB (14.149): H0 contribution using Gamma_12(1) < 0 for J -> J.
    # Gamma_12 = -sqrt((2J-1)(2J+3)/(30J(J+1))).
    energy_H0 = (W*R*math.sqrt(2.0*(2.0*J-1.0)*(2.0*J+3.0))
                 * C*H0/(3.0*(J+1.0)*norm))

    A_LO = np.full_like(W, A_LO_number)
    A_amplitudes = np.full_like(W, A_amplitudes_number)
    A_recoil = A_amplitudes + energy_recoil
    A_F0 = A_recoil + energy_F0
    A_with_H0 = A_F0 + energy_H0
    A_final = A_with_H0 if include_h0 else A_F0

    # The H0 stage remains visible for comparison even if --include-h0 is not selected.
    # Some BFF routines output abeta1 = beta_e * A_beta.
    return {'A_LO': A_LO, 'A_amplitudes': A_amplitudes,
            'A_recoil': A_recoil, 'A_F0': A_F0, 'A_H0': A_with_H0,
            'energy_H0': energy_H0, 'A_final': A_final,
            'delta_A': A_final-A_LO, 'abeta1': beta*A_final}


# ============================================================================
# 8. NEUTRINO ASYMMETRY B_nu(W) [HOLSTEIN, SELECTED FIRST-ORDER RECOIL]
# ============================================================================
def calculate_B_correlation(W, beta, ff, W0, R):
    """Holstein (1974): only a1, c1, weak magnetism b; other factors set to 0.

    The neutrino direction is observed; the positron direction is integrated.
    B = (F6 + beta_e^2*F5/3)/F1, expanded consistently to first order 1/M.
    This retains kinematic recoil even when weak magnetism b=0.
    """
    J = INITIAL_SPIN
    M = MASS_NUMBER * M_N_KEV / M_E_KEV  # Approx. nuclear mass in m_e units
    aH = ff['F0000']    # Holstein a1 = BB A0 = F000
    cH = ff['F0101']    # Holstein c1 = -BB C0 = F101
    bH = -math.sqrt(2.0/3.0) * M * R * ff['F0111']  # Victor HolsteinP.py
    s = math.sqrt(J/(J+1.0))
    norm = aH*aH + cH*cH

    B_LO_number = (2.0*s*aH*cH - cH*cH/(J+1.0))/norm
    numerator_LO = 2.0*s*aH*cH - cH*cH/(J+1.0)

    def first_order_B(weak_magnetism):
        # Simplified Holstein Appendix B, beta+ lower signs.
        delta_F1 = (-2.0*W0/(3.0*M)*cH*(cH-weak_magnetism)
                    + 2.0*W/(3.0*M)*(3.0*aH*aH+cH*(5.0*cH-2.0*weak_magnetism))
                    - (2.0*cH*cH-2.0*cH*weak_magnetism)/(3.0*M*W))

        F5 = (-W/M * (s*aH+cH/(2.0*(J+1.0)))
              * (5.0*cH-weak_magnetism))

        F6 = (s*aH*(2.0*cH + W/M*(5.0*cH-weak_magnetism)
                     - (cH-weak_magnetism)/(M*W))
              - cH/(J+1.0)*(cH - W0/M*(cH-weak_magnetism)
                       + W/(2.0*M)*(7.0*cH-3.0*weak_magnetism)
                       - (cH-weak_magnetism)/(2.0*M*W)))

        # First-order expansion of the ratio (avoid O(1/M^2) products).
        B = (B_LO_number + (F6-numerator_LO + (beta**2/3.0)*F5
                            -B_LO_number*delta_F1)/norm)
        return B, delta_F1, F5, F6

    B_final, delta_F1, F5, F6 = first_order_B(bH)
    B_kinematic, _, _, _ = first_order_B(0.0)
    B_LO = np.full_like(W, B_LO_number)

    # Independent LO consistency check using BB Eq. (14.258).
    A0, C0 = ff['F0000'], -ff['F0101']
    B_from_BB = -(C0*C0/(J+1.0)+2.0*s*A0*C0)/(A0*A0+C0*C0)
    if not math.isclose(B_LO_number, B_from_BB, rel_tol=1e-12, abs_tol=1e-12):
        raise AssertionError('BB and Holstein B_nu leading-order values differ')

    curves = {'B_LO': B_LO, 'B_kinematic': B_kinematic,
              'B_final': B_final, 'delta_B': B_final-B_LO,
              'delta_B_kinematic': B_kinematic-B_LO,
              'delta_B_weak_magnetism': B_final-B_kinematic,
              'Holstein_F1': norm+delta_F1,
              'Holstein_F5': F5, 'Holstein_F6': F6}
    parameters = {'holstein_a1': aH, 'holstein_c1': cH,
                  'holstein_b': bH, 'holstein_M': M, 'B_LO': B_LO_number}
    return curves, parameters


# ============================================================================
# 9. SAVE CSV, FIGURES AND A SHORT READABLE SUMMARY
# ============================================================================
def make_plots(results, output):
    """Save diagnostic figures, including the separate H0 contribution."""
    plots = [
        ('39Ca_a_vs_energy.png', r'$a_{\beta\nu}$',
         [('LO', 'a_LO'), ('Corrected C0', 'a_amplitudes'),
          ('+ E0 in D1', 'a_D1'), ('+ recoil', 'a_recoil'),
          ('+ E0(W)', 'a_plus_E0'), ('+ F0(W)', 'a_final')]),
        ('39Ca_A_vs_energy.png', r'$A_\beta$',
         [('LO', 'A_LO'), ('Corrected C0', 'A_amplitudes'),
          ('+ recoil', 'A_recoil'), ('+ F0(W)', 'A_F0'),
          ('+ H0(W)', 'A_H0')]),
        ('39Ca_delta_A_H0_vs_energy.png', r'$\Delta A_\beta^{(H_0)}$',
         [('H0 correction', 'energy_H0')]),
        ('39Ca_B_vs_energy.png', r'$B_\nu$',
         [('LO', 'B_LO'), ('Kinematic recoil only (b=0)', 'B_kinematic'),
          ('+ weak magnetism', 'B_final')]),
        ('39Ca_delta_B_vs_energy.png', r'$\Delta B_\nu$',
         [('Kinematic recoil', 'delta_B_kinematic'),
          ('Weak magnetism increment', 'delta_B_weak_magnetism'),
          ('Total', 'delta_B')]),
        ('39Ca_delta_vs_energy.png', r'Coefficient $-$ LO',
         [('Delta a', 'delta_a'), ('Delta A', 'delta_A'),
          ('Delta B', 'delta_B')]),
    ]
    for filename, ylabel, curves_to_draw in plots:
        plt.figure(figsize=(8, 5))
        for label, curve_name in curves_to_draw:
            plt.plot(results['T_keV'], results[curve_name], label=label)
        plt.xlabel('Positron kinetic energy [keV]')
        plt.ylabel(ylabel)
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(output / filename, dpi=180)
        plt.close()


def save_results(results, summary, args):
    """Save all values in one CSV; save human-readable model settings."""
    output = args.out
    output.mkdir(parents=True, exist_ok=True)

    # Dictionary insertion order is deliberately preserved for CSV compatibility.
    column_names = list(results.keys())
    columns = np.column_stack([results[name] for name in column_names])
    np.savetxt(output / '39Ca_minimal_scan.csv', columns, delimiter=',',
               header=','.join(column_names), comments='', fmt='%.12e')
    make_plots(results, output)

    with open(output / 'readme.txt', 'w') as file:
        file.write('39Ca -> 39K beta+ energy-dependent correlations\n')
        file.write('BB diagnostics for a_beta_nu and A_beta; Holstein for B_nu.\n')
        file.write('Selected corrections only; NO full Coulomb, alpha*Z, or complete recoil.\n')
        file.write('a/A and B use different truncations.\n')
        file.write('abeta1 = beta_e * A_beta in the selected orientation convention.\n')
        file.write('B_nu: a1,c1,b (weak magnetism); first order in 1/M.\n')
        file.write('B_nu currently does NOT include BB delta_C0.\n')
        file.write('H0 included in final A: ' + str(args.include_h0) + '\n')
        file.write('CVC in OBTD mode: ' + str(USE_CVC) + '\n')
        file.write('JSON mode: gV, gA and CVC are ALREADY encoded in input values.\n')
        file.write('Endpoint in JSON mode should match the endpoint used to compute form factors.\n')
        file.write('All energies in electron-mass units except kinetic T [keV].\n\n')
        for name, value in summary.items():
            file.write(f'{name} = {value:.12g}\n')

    print('\nSaved output files to:', output.resolve())
    for name, value in summary.items():
        print(f'{name:30s} = {value:+.10g}')


# ============================================================================
# 10. MAIN PROGRAM: READ FROM TOP TO BOTTOM
# ============================================================================
def main():
    args = read_command_line()
    form_factors = read_form_factors(args)

    T, W, beta, W0 = make_energy_grid(args.endpoint, args.points)
    R = nuclear_radius()
    corrections = nuclear_corrections(form_factors, W0, R)

    a_curves = calculate_a_correlation(W, beta, form_factors, corrections, W0, R)
    A_curves = calculate_A_correlation(W, beta, form_factors, corrections, R, args.include_h0)
    B_curves, B_parameters = calculate_B_correlation(W, beta, form_factors, W0, R)

    # Preserve original CSV column names and order for existing analysis scripts.
    results = {'T_keV': T, 'W': W, 'beta': beta}
    for name in ['a_LO', 'a_amplitudes', 'a_D1', 'a_recoil', 'a_plus_E0',
                 'a_final', 'delta_a', 'beta_a']:
        results[name] = a_curves[name]
    for name in ['A_LO', 'A_amplitudes', 'A_recoil', 'A_F0', 'A_H0', 'energy_H0',
                 'A_final', 'delta_A', 'abeta1']:
        results[name] = A_curves[name]
    for name in ['B_LO', 'B_kinematic', 'B_final', 'delta_B',
                 'delta_B_kinematic', 'delta_B_weak_magnetism',
                 'Holstein_F1', 'Holstein_F5', 'Holstein_F6']:
        results[name] = B_curves[name]

    summary = {'W0': W0, 'R': R,
               'A0': form_factors['F0000'], 'C0': -form_factors['F0101'],
               'dC0': corrections['delta_C0'],
               'A1': corrections['A1'], 'C1': corrections['C1'],
               'E0': corrections['E0'], 'F0': corrections['F0'],
               'H0': corrections['H0'], 'F0211': form_factors['F0211'],
                'H0_included': float(args.include_h0),
                'gV_OBTD_mode': args.gv, 'gA_OBTD_mode': args.ga,
                'CVC_OBTD_mode': float(USE_CVC),
                'T_endpoint_keV': args.endpoint,
                'H0_energy_slope': float(A_curves['energy_H0'][-1] / W[-1]),
               'a_LO': a_curves['a_LO'][0],
               'A_LO': A_curves['A_LO'][0],
               'B_LO': B_parameters['B_LO'],
               'holstein_b': B_parameters['holstein_b'],
               'holstein_a1': B_parameters['holstein_a1'],
               'holstein_c1': B_parameters['holstein_c1'],
               'holstein_M': B_parameters['holstein_M'],
               'angular_ratio_G01_over_G11': math.sqrt(2.0*INITIAL_SPIN*(INITIAL_SPIN+1.0))}

    save_results(results, summary, args)


if __name__ == '__main__':
    main()
