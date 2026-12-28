"""
Count product surfaces among random polarisations, and check which surfaces
along a KLPT² chain have an E₀ factor.

Usage::

    sage g2sqisign/research/short_connections/prodtest2.py p

- ``p``: prime for ``IKO``, e.g. 6143.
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
from prodtest import *

def has_E0_factor(iko, A, λ):
    λ = iko.reduce_polarisation(λ)[0]
    bs = list(iko.O0.basis())
    vecs = [(b, 0 * b) for b in bs] + [(0 * b, b) for b in bs]
    def K(v):
        a, c = v
        return ZZ(λ[0, 0]) * a.reduced_norm() + ZZ(λ[1, 1]) * c.reduced_norm() + (a.conjugate() * λ[0, 1] * c).reduced_trace()
    G = matrix(ZZ, 8, 8, lambda x, y: K((vecs[x][0] + vecs[y][0], vecs[x][1] + vecs[y][1])) - K(vecs[x]) - K(vecs[y]) if x != y else 2 * K(vecs[x]))
    U = G.LLL_gram(); G = U.T * G * U
    return int(pari(G).qfminim(2, 10, 2)[0]) > 0          # vector with K = 1

p = int(sys.argv[1])
iko = IKO(ZZ(p)); K = KLPT2(iko); A = Arith(iko)
cnt = 0
for s in range(200):
    set_random_seed(1000 + s)
    λ = iko.reduce_polarisation(K.random_polarisation())[0]
    cnt += is_product(iko, λ)
print("random polarisations that are products:", cnt, "/ 200")
set_random_seed(0)
λ, μ = K.random_polarisation(), K.random_polarisation()
γ, N = K.connecting_matrix(λ, μ)
steps = iko.factor_matrix22(γ, λ)
pol = λ
for k, st in enumerate(steps, 1):
    pol = IKO.codomain(st, pol)
    if k in (290, 297, 298, 300, 320, 373, 400, 446, 447, 448, 460):
        print(k, "product", is_product(iko, pol), "E0 factor", has_E0_factor(iko, A, pol), flush=True)
