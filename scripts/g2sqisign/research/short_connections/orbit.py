"""Minimise Tr(adj(λ) U* μ U) over U ∈ GL2(O0); the two-reflection connection
then has degree N = Tr(adj λ μ') - 2 (times |det v|, v ∈ λ^⊥).

Usage::

    sage g2sqisign/research/short_connections/orbit.py p trials X

- ``p``: prime for ``IKO``.
- ``trials``: number of random pairs.
- ``X``: search bound on the trace form.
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
from refl import *
from short1 import gram

p = int(sys.argv[1]); trials = int(sys.argv[2]); X = int(sys.argv[3])
iko = IKO(ZZ(p)); K = KLPT2(iko); A = Arith(iko)
for tr in range(trials):
    set_random_seed(tr)
    λ, _ = reduce_pol(iko, A, K.random_polarisation())
    μ, _ = reduce_pol(iko, A, K.random_polarisation())
    if μ[0, 0] < λ[0, 0]:
        λ, μ = μ, λ
    G, basis = gram(iko, K, λ, μ)       # 2Q, Q(U) = Tr(adj λ U* μ U)
    U0 = G.LLL_gram(); Gr = U0.T * G * U0
    n, _, vecs = pari(Gr).qfminim(2 * X, 10 ** 6, 2)
    V = (U0 * matrix(ZZ, vecs)).columns()
    found = []
    for c in V:
        U = sum((ZZ(c[m]) * basis[m] for m in range(16)), 0 * basis[0])
        if IKO.deg(U) != 1:
            continue
        μ2 = IKO.CT(U) * μ * U
        tr_ = ZZ(c * G * c) // 2
        Nr, qv, qw, cont = best(iko, λ, μ2, 30)
        found.append((Nr, tr_ - 2, qv, cont))
    found.sort()
    print(f"p={p} tr={tr}: {int(n)} lattice vectors, {len(found)} unimodular; "
          f"best (N, Tr-2, |Q(v)|, content): {found[:4]}", flush=True)
