#!/usr/bin/env python3
"""Diagnostic 11C(3/2-) -> 11B(3/2-) beta+ angular coefficients.

Based on scan_6He_energy_dependent(1).py and Victor's BB.py.
Calculates a_beta_nu(W) and A_beta(W), but NOT B_nu(W).
Uses selected Behrens-Buehring nuclear corrections with Coulomb factors
Lambda_1 = eta_12/Lambda_1 = mu_1*gamma_1 = 1.
This is NOT a complete precision BB prediction.

Requires a correctly converted KSHELL OBTD file containing K=0 and K=1,
and Victor's modules including BB.py and ParticlesP_utilities.py.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path
import sys
import types
import warnings

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--obtd', type=Path, default=ROOT / 'OBTD_R01_11C.txt',
                        help='Converted KSHELL OBTDs (must include K=0 and K=1)')
    parser.add_argument('--q-kev', type=float, default=960.5,
                        help='Approximate positron kinetic endpoint in keV')
    parser.add_argument('--gv', type=float, default=1.0)
    parser.add_argument('--ga', type=float, default=1.27)
    parser.add_argument('--npoints', type=int, default=350)
    parser.add_argument('--output', type=Path, default=ROOT / 'results_11C_energy_scan')
    return parser.parse_args()


def main():
    args = parse_args()
    source = args.obtd.expanduser().resolve()
    if not source.is_file():
        sys.exit(f'Missing KSHELL OBTDs: {source}\n'
                 'Please provide --obtd PATH. Required header format:\n'
                 '# beta+ 11 6 1.5 -1.0 C\n'
                 'and rank-0 and rank-1 transition densities.')

    # This fallback matches the original 6He diagnostic script. It only
    # permits imports when AO is not required along the selected code path.
    try:
        import AO  # noqa: F401
    except ImportError:
        sys.modules['AO'] = types.ModuleType('AO')

    import Constants
    import Utilities
    import FF

    try:
        import BB
        import ParticlesP_utilities as PP
    except ImportError as err:
        sys.exit('Required BB dependency missing: ' + str(err) + '\n'
                 'Install/copy Victor\'s Corrections.py, Screening.py, '
                 'ParticlesP_utilities.py, CoulombAmplitude_optimized_test.py '
                 'and other imported modules alongside this script.')

    Utilities.GKLs2 = lru_cache(maxsize=None)(Utilities.GKLs)
    FF._FN_cache.clear()  # Important: cache keys in FF.py omit nuclear inputs.

    beta_type, mass_number, charge, Ji, parity, nucleus = Utilities.find_nucleus(str(source))
    if beta_type != 'beta+' or mass_number != 11 or charge != 6 or not np.isclose(Ji, 1.5):
        raise ValueError('Expected # beta+ 11 6 1.5 -1.0 C header; found '
                         f'{beta_type}, A={mass_number}, Z={charge}, Ji={Ji}.')
    if not np.isclose(float(parity), -1):
        raise ValueError('Expected negative parity for 11C(3/2-).')
    if not ({0, 1} <= {int(row[0]) for row in Utilities.read_obtd_lines(str(source), 0) +
                          Utilities.read_obtd_lines(str(source), 1)}):
        raise ValueError('OBTD file must include both K=0 and K=1 rows.')

    Jf = 1.5
    gv, ga = args.gv, args.ga
    Z_daughter = -(charge - 1)  # BB convention for beta+ Coulomb functions: -5.
    me = float(Constants.me)
    W0 = 1.0 + args.q_kev / me
    R = float(Constants.r0 * mass_number ** (1.0 / 3.0) / Constants.ERCWL)
    ffargs = (gv, ga, W0, R, False, beta_type, str(source), None, 'theo')
    bbargs = (Z_daughter, R, W0, gv, ga, False, beta_type, str(source), None, 'theo')

    def ff(*indices):
        return float(np.real(FF.FNKLs(*indices, *ffargs)))

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        A0_LO = ff(0, 0, 0, 0, 1, 0, 0, 0)
        C0_LO = -ff(0, 1, 0, 1, 1, 0, 0, 0)

        # BB.py gives complete truncated nuclear functions, computed ONCE.
        A0 = float(np.real(BB.A0(*bbargs)))
        C0 = float(np.real(BB.C0(*bbargs)))
        A1 = float(np.real(BB.A1(*bbargs)))
        C1 = float(np.real(BB.C1(*bbargs)))
        B0 = float(np.real(BB.B0(*bbargs)))
        D0 = float(np.real(BB.D0(*bbargs)))
        E0_BB = float(np.real(BB.E00(*bbargs)))
        F0_BB = float(np.real(BB.F0(*bbargs)))
        H0_BB = float(np.real(BB.H0(*bbargs)))

    if abs(A0_LO) < 1e-12 or abs(C0_LO) < 1e-12:
        raise ValueError('Expected a mixed transition: both A0 and C0 must be nonzero. '
                         'Check OBTD, K ranks, and coupling conventions.')

    # Angular-momentum factors: use EXACT conventions in Victor's BB.py.
    G01 = float(PP.GammaKK_tilde(Ji, Jf, 1, 0, 1))
    G11 = float(PP.GammaKK_tilde(Ji, Jf, 1, 1, 1))
    G12 = float(PP.GammaKK_tilde(Ji, Jf, 1, 1, 2))
    f1J = float(PP.f1_J(Ji))
    sign = -1.0  # Explicit beta+ sign in BB.BetaAsymmetryAngCorr().

    def a_leading(a0, c0):
        return (a0*a0 - c0*c0/3.0)/(a0*a0+c0*c0)

    def A_norm(a0, c0):
        # BB.py A01, with Lambda_1 set to 1 and multiplied by f1(J).
        numerator = G11*c0*c0 - np.sqrt(2.0)*G01*a0*c0
        return (-sign*np.sqrt(6*Ji/(Ji+1))*f1J
                * numerator/(a0*a0+c0*c0))

    a_LO_val = a_leading(A0_LO, C0_LO)
    a_amplitudes = a_leading(A0, C0)
    A_LO_val = A_norm(A0_LO, C0_LO)
    A_amplitudes = A_norm(A0, C0)

    # --- a_beta_nu: reproduce BB.Electron_Neutrino_Corr() diagnostics ---
    den = A0*A0 + C0*C0
    inter = A0*A0 - C0*C0/3.0
    D01 = (inter - (4*np.sqrt(2)/9)*W0*R*C0*E0_BB)/den
    if abs(inter) < 1e-10*den:
        raise ZeroDivisionError('BB a-beta-nu expansion singular near a_LO=0; '
                                'rewrite directly without dividing by inter.')
    alpha_a_recoil = (8.0/3.0 * R*A0*C0*(A1*C0-C1*A0)/den/inter)
    alpha_a_E = (4*np.sqrt(2)/9 * R*C0*E0_BB/inter)
    alpha_a_F = (-4*np.sqrt(2)/9 * R*C0*F0_BB/inter)
    b_BB = -2*R*(A0*B0+C0*D0)/den

    # --- A_beta: reproduce BB.BetaAsymmetryAngCorr() diagnostics ---
    asym_den = G11*C0*C0 - np.sqrt(2)*G01*A0*C0
    if abs(asym_den) < 1e-10*den:
        raise ZeroDivisionError('BB beta-asymmetry expansion has a near-zero '
                                'denominator; calculate unexpanded numerator instead.')
    alpha_A_recoil = (R*(A0*C1-C0*A1)/asym_den
        * (2*G11*C0*A0 + np.sqrt(2)*G01*(C0*C0-A0*A0))/den)
    alpha_A_F = (np.sqrt(2)/3*R
        * (G11*C0*F0_BB + np.sqrt(2)*G01*A0*F0_BB)/asym_den)
    alpha_A_H = (np.sqrt(2)/3*R
        * (-np.sqrt(5)*G12*C0*H0_BB)/asym_den)

    if not (0 < args.q_kev and args.npoints > 5):
        raise ValueError('Provide positive --q-kev and --npoints > 5.')
    T = np.linspace(5.0, args.q_kev-5.0, args.npoints)
    if T[0] >= T[-1]:
        raise ValueError('Positron endpoint too small for energy grid.')
    W = 1 + T/me
    beta_e = np.sqrt(1 - W**(-2))

    # Sequential a_beta_nu corrections (each column includes preceding terms).
    a_LO = np.full_like(W, a_LO_val)
    a_amp = np.full_like(W, a_amplitudes)
    a_D1 = np.full_like(W, D01)
    a_recoil = D01*(1 + alpha_a_recoil*W)
    a_E = D01*(1 + (alpha_a_recoil+alpha_a_E)*W)
    a_F = D01*(1 + (alpha_a_recoil+alpha_a_E+alpha_a_F)*W)
    a_final = a_F - D01*b_BB/W

    # Sequential A_beta diagnostics; A is the coefficient in front of
    # (polarization dot p_e/E_e), and NOT the BB abeta1 = beta_e * A.
    A_LO = np.full_like(W, A_LO_val)
    A_amp = np.full_like(W, A_amplitudes)
    A_recoil = A_amplitudes*(1 + alpha_A_recoil*W)
    A_F = A_amplitudes*(1 + (alpha_A_recoil+alpha_A_F)*W)
    A_final = A_amplitudes*(1 + (alpha_A_recoil+alpha_A_F+alpha_A_H)*W)
    abeta1 = beta_e*A_final

    args.output.mkdir(parents=True, exist_ok=True)
    out = args.output
    columns = {
        'T_eplus_keV': T, 'W_eplus': W, 'beta_eplus': beta_e,
        'a_LO': a_LO, 'a_amplitudes': a_amp, 'a_D1': a_D1,
        'a_recoil': a_recoil, 'a_plus_E0': a_E, 'a_plus_F0': a_F,
        'a_diagnostic': a_final, 'delta_a_total': a_final-a_LO,
        'beta_a_diagnostic': beta_e*a_final,
        'A_LO': A_LO, 'A_amplitudes': A_amp,
        'A_recoil': A_recoil, 'A_plus_F0': A_F,
        'A_diagnostic': A_final, 'delta_A_total': A_final-A_LO,
        'abeta1_diagnostic': abeta1,
    }
    np.savetxt(out/'11C_a_A_energy_diagnostic.csv',
               np.column_stack(list(columns.values())), delimiter=',',
               header=','.join(columns), comments='', fmt='%.12e')

    def plot_curves(name, ylabel, curves):
        fig, ax = plt.subplots(figsize=(9, 6))
        for label, y in curves:
            ax.plot(T, y, label=label)
        ax.set(xlabel='Positron kinetic energy [keV]', ylabel=ylabel,
               title=r'$^{11}$C $\to$ $^{11}$B: '+name)
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out/(name.replace(' ', '_')+'.png'), dpi=200)
        plt.close(fig)

    plot_curves('a_vs_energy', r'$a_{\beta\nu}(T)$', [
        ('LO', a_LO), ('Corrected A0,C0', a_amp), ('D1', a_D1),
        ('+ recoil', a_recoil), ('+ E0', a_E), ('+ F0', a_F),
        ('+ nuclear b', a_final)])
    plot_curves('A_vs_energy', r'$A_\beta(T)$', [
        ('LO', A_LO), ('Corrected A0,C0', A_amp),
        ('+ recoil A1,C1', A_recoil), ('+ F0', A_F), ('+ H0', A_final)])
    plot_curves('delta_a_contributions', r'$\Delta a_{\beta\nu}$', [
        ('Amplitudes', a_amp-a_LO), ('D1', a_D1-a_amp),
        ('Recoil', a_recoil-a_D1), ('E0', a_E-a_recoil),
        ('F0', a_F-a_E), ('nuclear b', a_final-a_F),
        ('Total', a_final-a_LO)])
    plot_curves('delta_A_contributions', r'$\Delta A_\beta$', [
        ('Amplitudes', A_amp-A_LO), ('Recoil', A_recoil-A_amp),
        ('F0', A_F-A_recoil), ('H0', A_final-A_F),
        ('Total', A_final-A_LO)])

    # Illustrative fully polarized initial state: P=+1 and cos(theta)=x.
    x = np.linspace(-1, 1, 401)
    energies = (100., 400., 800.)
    fig, ax = plt.subplots(figsize=(9, 6))
    for energy in energies:
        if energy >= args.q_kev:
            continue
        W_i = 1+energy/me
        v_i = np.sqrt(1-W_i**(-2))
        A_i = A_amplitudes*(1+(alpha_A_recoil+alpha_A_F+alpha_A_H)*W_i)
        ax.plot(x, .5*(1+v_i*A_i*x), label=f'T={energy:.0f} keV')
    ax.plot(x, .5*(1+beta_e[np.argmin(np.abs(T-400))]*A_LO_val*x),
            '--', label='LO at T≈400 keV')
    ax.set(xlabel=r'$\cos\theta_{e^+,J}$',
           ylabel=r'$P(\cos\theta_{e^+,J}|T,P=1)$',
           title=r'$^{11}$C: positron-spin asymmetry (illustrative)')
    ax.grid(alpha=.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out/'11C_A_angular_distributions.png', dpi=200)
    plt.close(fig)

    report = {
        'OBTD_file': str(source), 'A': mass_number, 'Z_parent': charge,
        'Z_daughter_signed_for_BB': Z_daughter, 'Ji': Ji, 'Jf': Jf,
        'Q_beta_plus_keV_approx': args.q_kev, 'W0': W0, 'R': R,
        'A0_LO': A0_LO, 'C0_LO': C0_LO,
        'A0_BB': A0, 'C0_BB': C0, 'A1_BB': A1, 'C1_BB': C1,
        'B0_BB': B0, 'D0_BB': D0, 'E0_BB': E0_BB,
        'F0_BB': F0_BB, 'H0_BB': H0_BB,
        'Gamma_01': G01, 'Gamma_11': G11, 'Gamma_12': G12, 'f1_J': f1J,
        'a_LO': a_LO_val, 'A_beta_LO': A_LO_val,
        'alpha_a_recoil': alpha_a_recoil, 'alpha_a_E': alpha_a_E,
        'alpha_a_F': alpha_a_F, 'b_BB': b_BB,
        'alpha_A_recoil': alpha_A_recoil, 'alpha_A_F': alpha_A_F,
        'alpha_A_H': alpha_A_H,
    }
    with (out/'readme.txt').open('w') as f:
        f.write('11C -> 11B beta+ angular correlations, diagnostics only.\n'
                'Selected BB nuclear terms, with Lambda1=eta12/Lambda1=mu1*gamma1=1.\n'
                'A_beta = abeta1 / beta_e; B_nu NOT calculated.\n'
                'No claims of a full precision Behrens-Buehring truncation.\n'
                'Use energy bins and polarization in CRADLE++ comparisons.\n\n')
        for key, val in report.items():
            f.write(f'{key:32s}: {val}\n')
    print('--- Nuclear inputs / coefficients ---')
    for key, val in report.items():
        print(f'{key:32s}: {val}')
    print('\nOutput:', out.resolve())
    print('WARNING: diagnostic Coulomb-unity approximation; B_nu not implemented.')


if __name__ == '__main__':
    main()
