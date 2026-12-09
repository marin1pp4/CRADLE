#!/usr/bin/env python3
"""Minimal 11C -> 11B beta+ diagnostic: a_beta_nu(W) and A_beta(W).

NO BB.py, CoulFunc, Screening, ParticlesP_utilities imports.

Two input modes:
  --obtd FILE       : compute five basic form factors via Victor's FF.py.
  --ff-json FILE    : read those five precomputed numbers; only needs numpy/matplotlib.

The Coulomb radial factors are fixed to unity. Selected terms of BB.py
(Eq. 14.427-14.449) are kept; not a systematically complete expansion.
A_beta uses a J->J mirror-transition angular convention, whose relative
Fermi/GT sign must be benchmarked independently (BB/JTW) before physics use.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

# Constants
ME_KEV = 510.9989461
R0_FM = 1.2
E_COMPTON_FM = 386.15926744
JI = 1.5


# Load the
def load_form_factors(args):
    """Return basic form factors. In --obtd mode import only FF calculation stack."""
    required = ('A0', 'C0', 'F110', 'F111', 'V1000')
    if args.ff_json:
        values = json.loads(args.ff_json.read_text())
        missing = set(required) - set(values)
        if missing:
            raise ValueError('Missing JSON entries: ' + ', '.join(sorted(missing)))
        return {key: float(values[key]) for key in required}

    if not args.obtd.is_file():
        raise FileNotFoundError(f'OBTD missing: {args.obtd} (or use --ff-json)')

    # Minimal compatibility adapter for Victor's original nuclear FF.py.
    # FF.py itself imports ME/NWF/IF/Utilities/Constants: these remain
    # dependencies only when evaluating nuclear matrix elements from OBTDs.
    import sys
    import types
    from functools import lru_cache
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        import AO  # noqa: F401
    except ImportError:
        # Only for the FF calculation path that does not use AO.
        sys.modules['AO'] = types.ModuleType('AO')
    import Utilities
    import FF

    Utilities.GKLs2 = lru_cache(maxsize=None)(Utilities.GKLs)
    if hasattr(FF, '_FN_cache'):
        FF._FN_cache.clear()
    kind, mass, charge, spin, parity, _ = Utilities.find_nucleus(str(args.obtd))
    if (kind != 'beta+' or mass != 11 or charge != 6
            or not np.isclose(spin, 1.5) or not np.isclose(float(parity), 0.0)):
        raise ValueError('Expected OBTD header: # beta+ 11 6 1.5 0.0 C (Delta J = 0)')
    if not Utilities.read_obtd_lines(str(args.obtd), 0) or not Utilities.read_obtd_lines(str(args.obtd), 1):
        raise ValueError('OBTD must contain nonempty K=0 and K=1 rows')
    W0 = 1 + args.endpoint / ME_KEV
    R = R0_FM * 11**(1/3) / E_COMPTON_FM
    ff_args = (args.gv, args.ga, W0, R, False, 'beta+', str(args.obtd), None, 'theo')

    def ff(*indices):
        value = FF.FNKLs(*indices, *ff_args)
        if abs(np.imag(value)) > 1e-10:
            raise ValueError(f'Unexpected complex FF: {value}')
        return float(np.real(value))

    return {
        'A0': ff(0, 0, 0, 0, 1, 0, 0, 0),
        'C0': -ff(0, 1, 0, 1, 1, 0, 0, 0),
        'F110': ff(0, 1, 1, 0, 1, 0, 0, 0),
        'F111': ff(0, 1, 1, 1, 1, 0, 0, 0),
        'V1000': ff(1, 0, 0, 0, 1, 0, 0, 0),
    }


def calculate(values, endpoint, npoints):
    """Explicit selected BB expressions; Coulomb factors approximated by 1."""
    A0, C0 = values['A0'], values['C0']
    U, V, F1000 = values['F110'], values['F111'], values['V1000']
    W0 = 1.0 + endpoint / ME_KEV
    R = R0_FM * 11**(1/3) / E_COMPTON_FM
    T = np.linspace(5., endpoint - 5., npoints)
    W = 1.0 + T / ME_KEV
    beta = np.sqrt(1.0 - W**(-2))

    # Selected nuclear corrections: BB.py A0, C0, A1, C1, E00, F0.
    # Higher R^2, alpha*Z and other terms are intentionally omitted.
    # FF(0,0,1,1) is not requested in this minimal variant; dA0 = 0.
    dA0 = 0.0
    dC0 = W0*R/3.0 * (-U/math.sqrt(3.) + math.sqrt(2./3.)*V)
    A1 = 2*W0*R/9.0 * F1000
    C1 = -(2./3.)**1.5 * V
    E0 = math.sqrt(2./3.)*U + V/math.sqrt(3.)
    F0 = math.sqrt(2./3.)*U - V/math.sqrt(3.)

    # Mixed Fermi + GT leading term.
    den0 = A0*A0 + C0*C0
    if den0 < 1e-20 or abs(A0*C0) < 1e-12:
        raise ValueError('Expected nonzero, mixed Fermi and GT amplitudes')
    a_LO_value = (A0*A0-C0*C0/3.)/den0

    # Stage 1: only the selected correction to C0.
    A, C = A0 + dA0, C0 + dC0
    den = A*A+C*C
    a_base = (A*A-C*C/3.)/den

    # Stage 2: E0 contribution to D1^0 (BB Electron_Neutrino_Corr).
    D = a_base - 4*math.sqrt(2.)/9.*W0*R*C*E0/den

    # Stage 3: recoil + E0 and F0 energy terms (additive expression avoids
    # artificial singularities from dividing by small a or A values).
    a_recoil_add = W * (8./3.*R*A*C*(A1*C-C1*A)/den**2)
    a_E_add = W * (4*math.sqrt(2.)/9.*R*C*E0/den)
    a_F_add = W * (-4*math.sqrt(2.)/9.*R*C*F0/den)

    a_LO = np.full_like(W, a_LO_value)
    a_amplitudes = np.full_like(W, a_base)
    a_D1 = np.full_like(W, D)
    a_recoil = a_D1 + a_recoil_add
    a_E = a_recoil + a_E_add
    a_final = a_E + a_F_add

    # Mirror J->J LO angular coefficients for beta+ in a signed GT-amplitude
    # convention; benchmark the convention against BB/JTW prior to physical use.
    # The ratio Gamma01/Gamma11 is represented here by sqrt(2*J*(J+1)).
    # Corresponds to setting f1(J)*Gamma11=1/sqrt(6*J*(J+1)).
    J = JI
    ratio = math.sqrt(2*J*(J+1))
    norm = (J+1)*den

    def asymmetry_base(x, y):
        total = x*x+y*y
        return (y*y - math.sqrt(2.)*ratio*x*y)/((J+1)*total)

    A_LO_val = asymmetry_base(A0, C0)
    A_base = asymmetry_base(A, C)
    # Selected BB abeta first-order recoil and F0 terms, normalized so that
    # abeta1 = beta_e * A_beta in this angular convention.
    A_recoil_add = (W*R*(A*C1-C*A1)
                    * (2*C*A + math.sqrt(2.)*ratio*(C*C-A*A))
                    / ((J+1)*den**2))
    A_F_add = (W*math.sqrt(2.)/3.*R * (C+math.sqrt(2.)*ratio*A)*F0
               / ((J+1)*den))

    A_LO = np.full_like(W, A_LO_val)
    A_amplitudes = np.full_like(W, A_base)
    A_recoil = A_amplitudes + A_recoil_add
    A_final = A_recoil + A_F_add

    return dict(T_keV=T, W=W, beta=beta, a_LO=a_LO,
                a_amplitudes=a_amplitudes, a_D1=a_D1,
                a_recoil=a_recoil, a_plus_E0=a_E, a_final=a_final,
                delta_a=a_final-a_LO, beta_a=beta*a_final,
                A_LO=A_LO, A_amplitudes=A_amplitudes, A_recoil=A_recoil,
                A_final=A_final, delta_A=A_final-A_LO,
                abeta1=beta*A_final), dict(
                    W0=W0, R=R, A0=A0, C0=C0, dC0=dC0,
                    A1=A1, C1=C1, E0=E0, F0=F0,
                    a_LO=a_LO_value, A_LO=A_LO_val,
                    angular_ratio_G01_over_G11=ratio)


def save_results(curves, summary, output):
    output.mkdir(parents=True, exist_ok=True)
    headers = list(curves)
    np.savetxt(output/'11C_minimal_scan.csv',
               np.column_stack([curves[name] for name in headers]),
               delimiter=',', header=','.join(headers), comments='', fmt='%.12e')

    def plot(filename, ylabel, pairs):
        fig, ax = plt.subplots(figsize=(8, 5))
        for label, name in pairs:
            ax.plot(curves['T_keV'], curves[name], label=label)
        ax.set(xlabel='Positron kinetic energy [keV]', ylabel=ylabel)
        ax.grid(alpha=.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(output/filename, dpi=180)
        plt.close(fig)

    plot('11C_a_vs_energy.png', r'$a_{\beta\nu}$',
         [('LO', 'a_LO'), ('Corrected C0', 'a_amplitudes'),
          ('+ E0 in D1', 'a_D1'), ('+ recoil', 'a_recoil'),
          ('+ E0(W)', 'a_plus_E0'), ('+ F0(W)', 'a_final')])
    plot('11C_A_vs_energy.png', r'$A_\beta$',
         [('LO', 'A_LO'), ('Corrected C0', 'A_amplitudes'),
          ('+ recoil', 'A_recoil'), ('+ F0(W)', 'A_final')])
    plot('11C_delta_vs_energy.png', r'Coefficient $-$ LO',
         [('Delta a', 'delta_a'), ('Delta A', 'delta_A')])

    with (output/'readme.txt').open('w') as f:
        f.write('Minimal diagnostic of 11C -> 11B beta+\n')
        f.write('Selected BB form factors; NOT complete BB result.\n')
        f.write('Coulomb radial factors = 1; alpha*Z corrections omitted.\n')
        f.write('A_beta LO angular convention requires independent sign check.\n')
        f.write('abeta1 = beta_e * A_beta (under chosen polarization normalization).\n')
        f.write('B_nu not calculated.\n\n')
        for key, value in summary.items():
            f.write(f'{key} = {value:.12g}\n')
    print('Results:', output.resolve())
    for key, val in summary.items():
        print(f'{key:32s} = {val:+.10g}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--obtd', type=Path, help='Converted KSHELL OBTDs, ranks 0 and 1')
    source.add_argument('--ff-json', type=Path, help='Precomputed A0,C0,F110,F111,V1000 as JSON')
    p.add_argument('--endpoint', type=float, default=960.5, help='Positron kinetic endpoint [keV]')
    p.add_argument('--gv', type=float, default=1.0)
    p.add_argument('--ga', type=float, default=1.27)
    p.add_argument('--points', type=int, default=350)
    p.add_argument('--out', type=Path, default=Path('results_11C_minimal'))
    args = p.parse_args()
    if args.endpoint <= 10 or args.points < 10:
        p.error('Use --endpoint > 10 keV and --points >= 10')
    ffs = load_form_factors(args)
    curves, summary = calculate(ffs, args.endpoint, args.points)
    save_results(curves, summary, args.out)


if __name__ == '__main__':
    main()
