r"""Experiment 3: can the signer's double path avoid Zarhin's trick?

Page, Robert and Soumier build a double path from two orthogonal full
submodules of degrees `(d_1, d_2)` and `(d_1', d_2')`.  Their Lemma 5.18 makes
the paths scalar by multiplying the `i`-th factor by the cofactor `D/d_i`,
`D = \mathrm{lcm}(d_i)`, and realises that cofactor as a diagonal `[D/d_i]`
on `E_0^4` through Zarhin's trick, which needs `D/d_i` as a sum of four
squares.  Over `\mathcal{A}_0 = E_0^2` the same cofactor can instead be an
endomorphism `\theta \in \mathcal{O}_0` of reduced norm `D/d_i`, which keeps
the construction in dimension 2 and the splitting in dimension 4 instead of 8
and 16.

The construction then needs `D/d_i` to be a reduced norm.  This script measures
how often that holds, using :meth:`IKO.represent_integer`, which finds `\theta`
when `M \ge p` and falls back to a sum of two squares when `M < p`.  It reports
the success rate against the size of the cofactor.

Usage::

    python exp3_cofactors.py p samples

- ``p``: prime for :class:`IKO`.
- ``samples``: number of random pairs `(d_1, d_2)` per size band.

Run with Sage's interpreter and ``PYTHONPATH`` set to ``scripts``.
"""

# ****************************************************************************
#       Copyright (C) 2026 Jamie Low Jiaqi <m230143@e.ntu.edu.sg>
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 2 of the License, or
# (at your option) any later version.
#                  https://www.gnu.org/licenses/
# ****************************************************************************

import sys

from sage.all import ZZ, gcd, lcm, set_random_seed

from klpt2.iko import IKO


def run(p, samples):
    r"""Report how often both cofactors of a random pair are reduced norms.

    Used by the command line of this module.
    """
    p = ZZ(p)
    iko = IKO(p)
    print(f"p = {p}", flush=True)
    for band in (-2, -1, 0, 1, 2):
        lo = max(2, ZZ(p) ** 2 // 2 ** (4 * (2 - band)) if band < 2 else ZZ(p) ** 2)
        hi = 2 * lo
        ok = both = 0
        sizes = []
        for s in range(samples):
            set_random_seed(s + 1000 * band)
            d1 = ZZ.random_element(lo, hi)
            d2 = ZZ.random_element(lo, hi)
            D = lcm(d1, d2)
            c1, c2 = D // d1, D // d2
            sizes.append(max(c1, c2))
            θ1 = iko.represent_integer(c1, tries=200) if c1 > 1 else iko.O0(1)
            θ2 = iko.represent_integer(c2, tries=200) if c2 > 1 else iko.O0(1)
            ok += (θ1 is not None) + (θ2 is not None)
            both += θ1 is not None and θ2 is not None
        med = sorted(sizes)[len(sizes) // 2]
        print(f"  d ~ 2^{lo.nbits()} (p^{float(lo.nbits()) / p.nbits():.2f}): "
              f"median cofactor 2^{ZZ(med).nbits()}, "
              f"single cofactor a norm {ok}/{2 * samples}, "
              f"both {both}/{samples}", flush=True)

    # When the cofactor is too small to be a norm, a path lengthened by a
    # small factor u fixes it.  Report the smallest such u.
    for band in (-2, 0):
        lo = max(2, ZZ(p) ** 2 // 2 ** (4 * (2 - band)))
        us = []
        for s in range(samples):
            set_random_seed(s + 1000 * band)
            d1 = ZZ.random_element(lo, 2 * lo)
            d2 = ZZ.random_element(lo, 2 * lo)
            D = lcm(d1, d2)
            for u in range(1, 65):
                c1, c2 = u * (D // d1), u * (D // d2)
                if (iko.represent_integer(c1, tries=200) is not None
                        and iko.represent_integer(c2, tries=200) is not None):
                    us.append(u)
                    break
            else:
                us.append(None)
        good = [u for u in us if u is not None]
        med = sorted(good)[len(good) // 2] if good else None
        print(f"  d ~ 2^{lo.nbits()}: lengthening by u <= 64 works for "
              f"{len(good)}/{samples}, median u = {med}, max u = "
              f"{max(good) if good else None}", flush=True)


if __name__ == '__main__':
    run(int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 200)
