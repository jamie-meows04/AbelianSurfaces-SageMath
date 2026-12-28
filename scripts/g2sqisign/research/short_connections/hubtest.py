"""Does a KLPT2 connecting matrix pass through (A0, I)?  And test the
generalised Lemma 3.2: γ = [[s_λ, r_λ - r_μ], [0, s_μ]] has γ* μ γ = s_λ s_μ λ.

Usage::

    sage g2sqisign/research/short_connections/hubtest.py p seeds

- ``p``: prime for ``IKO``.
- ``seeds``: number of random pairs (seeds 0, 1, ...).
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

import sys, time
from short2 import *
p = int(sys.argv[1])
iko = IKO(ZZ(p)); K = KLPT2(iko); A = Arith(iko)
for seed in range(int(sys.argv[2])):
    set_random_seed(seed)
    λ, μ = K.random_polarisation(), K.random_polarisation()
    # generalised Lemma 3.2 on reduced forms
    λr, Uλ = iko.reduce_polarisation(λ)
    μr, Uμ = iko.reduce_polarisation(μ)
    sλ, sμ = ZZ(λr[0, 0]), ZZ(μr[0, 0])
    g = iko.matrix(sλ, λr[0, 1] - μr[0, 1], 0, sμ)
    assert IKO.CT(g) * μr * g == sλ * sμ * λr
    γh = Uμ * g * IKO.inverse(Uλ)          # λ -> μ in the original bases
    assert IKO.CT(γh) * μ * γh == sλ * sμ * λ
    # KLPT2
    print('hub ok', flush=True)
    t = time.time()
    γ, N = K.connecting_matrix(λ, μ)
    print('klpt2', time.time()-t, flush=True)
    steps = iko.factor_matrix22(γ, λ)
    print('factored', len(steps), time.time()-t, flush=True)
    pol = λ
    hits = []
    for k, st in enumerate(steps, 1):
        pol = IKO.codomain(st, pol)
        if k < len(steps):
            red, _ = iko.reduce_polarisation(pol)
            if red[0, 0] == 1:
                hits.append((k, red[1, 1]))
    print(f"seed {seed}: s_λ={sλ} s_μ={sμ} hub N={sλ*sμ} (log2 {float((sλ*sμ).log(2)):.1f}); "
          f"KLPT2 N=2^{N.valuation(2)}, {len(steps)} steps, through (A0,I) at steps {hits}  "
          f"[{time.time()-t:.0f}s]", flush=True)
