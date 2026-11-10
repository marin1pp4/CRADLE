#!/usr/bin/env python3
"""Independent 6He Gamow-Teller normalization benchmark.

Input: OBTD_R1_6He_Ji0_corrected.txt (BFF densities = sqrt(3)*KSHELL densities)
Dependencies: supplied FF.py, ME.py, IF.py, NWF.py, Utilities.py, Constants.py
and NumPy, SciPy, SymPy. Original files are never modified.

The analytic GKLs implementation is used instead of missing GKLs tables.
The AO module, needed by unrelated Utilities functions, is stubbed only if absent.
"""
from pathlib import Path
from functools import lru_cache
import sys
import types
import warnings

import numpy as np
from scipy.integrate import simpson
from sympy import S, sqrt, simplify
from sympy.physics.wigner import clebsch_gordan

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
try:
    import AO  # noqa: F401
except ImportError:
    sys.modules['AO'] = types.ModuleType('AO')
import Constants
import Utilities
import NWF
import FF

Utilities.GKLs2 = lru_cache(maxsize=None)(Utilities.GKLs)


def coupled_state(j, m):
    """|l=1,s=1/2;j,m> in uncoupled orbital-spin basis."""
    result = {}
    for ms in (S(-1)/2, S(1)/2):
        ml = m-ms
        if abs(ml) <= 1:
            result[(ml, ms)] = clebsch_gordan(S(1), S(1)/2, j, ml, ms, m)
    return result


def sigma_reduced(kappa_f, kappa_i):
    """Reduced Pauli spin operator using CG coefficients and Wigner-Eckart."""
    jf = S(1)/2 if kappa_f == 1 else S(3)/2
    ji = S(1)/2 if kappa_i == 1 else S(3)/2
    sigma_q = {
        0: {(S(1)/2, S(1)/2): 1, (S(-1)/2, S(-1)/2): -1},
        1: {(S(1)/2, S(-1)/2): -sqrt(2)},
        -1: {(S(-1)/2, S(1)/2): sqrt(2)},
    }
    for mi2 in range(-int(2*ji), int(2*ji)+1, 2):
        mi = S(mi2)/2
        for q in (-1, 0, 1):
            mf = mi + q
            if abs(mf) > jf:
                continue
            cg = clebsch_gordan(ji, S(1), jf, mi, S(q), mf)
            if cg == 0:
                continue
            bra, ket = coupled_state(jf, mf), coupled_state(ji, mi)
            elem = sum(
                vf*vi*sigma_q[q].get((msf, msi), 0)
                for (mlf, msf), vf in bra.items()
                for (mli, msi), vi in ket.items()
                if mlf == mli
            )
            return float(simplify(elem*sqrt(2*jf+1)/cg))
    raise ValueError(f'No matrix element for kappa_f={kappa_f}, kappa_i={kappa_i}')


def form_factor(path, ga, large_only=False):
    original_nwf = NWF.NWF
    if large_only:
        def large_component_only(n, k, nu, r):
            l = abs(k)-1 if k < 0 else k
            g = NWF.radial_ho(n, l, nu, r)
            g = g / np.sqrt(simpson(g*g*r*r, x=r))
            return g, np.zeros_like(g)
        NWF.NWF = large_component_only
    try:
        FF._FN_cache.clear()
        radius = Constants.r0 * 6**(1/3) / Constants.ERCWL
        # E0 does not enter the leading axial form factor at these indices.
        endpoint = 1 + 3507.8 / Constants.me
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return -FF.FNKLs(0, 1, 0, 1, 1, 0, 0, 0,
                             1.0, ga, endpoint, radius, False,
                             'beta-', str(path), None, 'theo')
    finally:
        NWF.NWF = original_nwf
        FF._FN_cache.clear()


def main():
    path = ROOT / 'OBTD_R1_6He_Ji0_corrected.txt'
    if not path.exists():
        raise FileNotFoundError(path)
    betatype, A, Z, Ji, dJ, name = Utilities.find_nucleus(str(path))
    assert (betatype, A, Z, Ji) == ('beta-', 6, 2, 0.0)
    data = np.loadtxt(path)
    assert data.shape == (4, 6)

    # The format conversion multiplies KSHELL densities by sqrt(2K+1).
    mgt = 0.0
    print('ki  kf    OBTD_BFF     sigma_reduced      contribution_raw')
    for rank, ki, kf, ni, nf, density in data:
        assert rank == 1 and ni == 1 and nf == 1
        reduced = sigma_reduced(int(kf), int(ki))
        contribution = density / np.sqrt(3) * reduced
        mgt += contribution
        print(f'{int(ki):2d}  {int(kf):2d}  {density:+.10f}  '
              f'{reduced:+.10f}  {contribution:+.10f}')

    bgt = abs(mgt)**2 / (2*Ji+1)
    ga = 1.27
    cfull = form_factor(path, ga, large_only=False)
    clarge = form_factor(path, ga, large_only=True)
    print('\nIndependent Pauli-spin matrix element:')
    print(f'M_GT^red                    = {mgt:+.12f}')
    print(f'B(GT)                      = {bgt:.12f}')
    print('\nBehrens-Buehring form factor:')
    print(f'C0 (full nuclear spinors)   = {cfull:+.12f}')
    print(f'C0 / gA (full)              = {cfull/ga:+.12f}')
    print(f'C0 / gA (large-only)        = {clarge/ga:+.12f}')
    delta_matrix = clarge / ga - mgt
    print(f'large-only minus Pauli      = {delta_matrix:+.3e}')
    print(f'relative amplitude shift    = {100*(cfull/clarge-1):+.5f}%')
    assert np.isclose(clarge/ga, mgt, rtol=1e-10, atol=1e-12)
    print('PASS: independent GT and BB large-component limits match')


if __name__ == '__main__':
    main()
