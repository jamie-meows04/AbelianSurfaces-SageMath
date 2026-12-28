"""
Print the sizes in a KLPT² run (reduced polarisation entries, ``e_klpt``,
``e_top`` and the degree exponent) at p = 6143 and p = 5·2²⁴⁸ − 1.

Usage::

    sage g2sqisign/research/short_connections/sizes.py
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

from sage.all import ZZ, set_random_seed
from klpt2.cdklpt import KLPT2
from klpt2.iko import IKO
for p in [6143, 5 * 2**248 - 1]:
    iko = IKO(ZZ(p)); K = KLPT2(iko)
    set_random_seed(0)
    λ = K.random_polarisation()
    λr, φ = K.reduce(λ)
    s, r, _, t = λr.list()
    e = K.top_exponent(λr)
    print(f"log2 p={float(ZZ(p).log(2)):.1f} e_klpt={K.e_klpt} reduced s={s} (log2 {float(ZZ(s).log(2)):.1f}) t log2 {float(ZZ(t).log(2)):.1f} "
          f"n(r) log2 {float(ZZ(r.reduced_norm()).log(2)):.1f} e_top={e}; N exponent = 2*e_top + 4*e_klpt = {2*e + 4*K.e_klpt}")
