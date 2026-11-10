#!/usr/bin/env python3
"""Leading-order 6He -> 6Li beta-neutrino angular-correlation test.

This script validates the rank-1 OBTD input and the pure-GT angular
correlation. It does NOT calculate the axial form factor from the OBTDs;
that requires FF.py and its supporting physics routines.

Usage:
    python test_delta_a_6He_OBTD.py --obtd OBTD_R1_6He.txt
"""
from __future__ import annotations
import argparse
from pathlib import Path
import math


def read_obtd(path: Path):
    lines = path.read_text(encoding='utf-8').splitlines()
    header = next((line.strip() for line in lines if line.strip().startswith('#')), None)
    rows = []
    for lineno, line in enumerate(lines, 1):
        item = line.strip()
        if not item or item.startswith('#'):
            continue
        fields = item.split()
        if len(fields) != 6:
            raise ValueError(f'Line {lineno}: expected 6 fields; got {len(fields)}')
        K, ki, kf, ni, nf = (int(z) for z in fields[:5])
        rho = float(fields[5])
        if not math.isfinite(rho):
            raise ValueError(f'Line {lineno}: nonfinite OBTD')
        rows.append((K, ki, kf, ni, nf, rho))
    return header, rows


def jtw_a(B_F, B_GT, gv=1.0, ga=1.27):
    F = gv**2 * B_F
    GT = ga**2 * B_GT
    if F + GT <= 0:
        raise ValueError('Vanishing transition strength')
    return (F - GT / 3.0) / (F + GT)


def bb_a(A0, C0):
    den = A0**2 + C0**2
    if den <= 0:
        raise ValueError('Vanishing transition strength')
    return (A0**2 - C0**2 / 3.0) / den


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--obtd', type=Path, default=Path(__file__).with_name('OBTD_R1_6He.txt'))
    args = p.parse_args()
    header, rows = read_obtd(args.obtd)
    if not rows:
        raise SystemExit('No OBTD records found')

    ranks = sorted({r[0] for r in rows})
    if ranks != [1]:
        raise AssertionError(f'Expected exclusively K=1 for supplied GT file; got {ranks}')

    print('6He(0+) -> 6Li(1+) | OBTD rank and LO correlation benchmark')
    print(f'File: {args.obtd}')
    print(f'Header: {header}')
    print(f'OBTD rows: {len(rows)}; available tensor ranks: {ranks}')
    print('Rows: K, kappa_i, kappa_f, n_i, n_f, OBTD')
    for row in rows:
        print('  {:d} {:3d} {:3d} {:d} {:d} {:+.12f}'.format(*row))

    # Fermi K=0 is forbidden for Ji=0 -> Jf=1.
    # K=1 OBTD rows are compatible with GT, but nonzero GT amplitude is not
    # numerically evaluated here: it needs single-particle matrix elements.
    # The following nonzero strengths are normalized placeholders; they cancel
    # from the pure-GT ratio. They are NOT derived from the OBTD amplitudes.
    a_jtw = jtw_a(B_F=0.0, B_GT=1.0)
    a_bb = bb_a(A0=0.0, C0=1.0)
    delta = a_bb - a_jtw
    print('\nLeading-order correlation (pure-GT selection rule):')
    print(f'  a_JTW   = {a_jtw:+.12f}')
    print(f'  a_BB,LO = {a_bb:+.12f}')
    print(f'  delta_a = {delta:+.3e}')
    assert abs(delta) < 1e-14
    print('PASS: rank-1 input and angular-limit check.')
    print('NOT TESTED: nuclear GT strength, C0 normalization, full FF.py calculation.')

if __name__ == '__main__':
    main()
