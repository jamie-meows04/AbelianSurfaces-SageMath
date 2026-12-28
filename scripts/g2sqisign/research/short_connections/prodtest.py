"""Does a KLPT2 chain pass through an elliptic product?  Kani: (A, λ) is a product
iff its refined Humbert invariant q(h) = Tr(adj(λ) h)^2 - 4 det(h) on NS/Zλ
(NS = Hermitian matrices over O0) primitively represents 1.

Usage::

    sage g2sqisign/research/short_connections/prodtest.py p seeds

- ``p``: prime for ``IKO``.
- ``seeds``: number of random pairs.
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
from refl import *

def humbert_gram(iko, λ):
    H = herm_basis(iko)
    coords = vector(ZZ, [ZZ(c) for c in herm_coords(iko, λ)])
    # basis of L with λ first: extend the primitive vector coords to a unimodular matrix
    M = matrix(ZZ, [coords])
    _, U = M.hermite_form(transformation=False), None
    S = coords.column().matrix_from_columns([0])  # placeholder
    # Smith-type completion
    D, A_, B_ = matrix(ZZ, [coords]).smith_form()
    # coords * B_ = D -> first column of B_^{-1}... complete basis: rows of B_^{-1}
    Binv = B_.inverse()
    rows = Binv.rows()           # rows[0] = coords (up to sign), others complete a basis
    assert rows[0] == coords or rows[0] == -coords
    vs = [sum(c * h for c, h in zip(r, H)) for r in rows[1:]]
    def q(h): return (adj(iko, λ) * h).trace()  # placeholder, not used
    def tr(h):
        X = adj(iko, λ) * h
        return ZZ(X[0, 0].reduced_trace() + X[1, 1].reduced_trace()) / 2
    def Q(h): return tr(h) ** 2 - 4 * det(h)
    n = len(vs)
    G = matrix(QQ, n, n, lambda a, b: (Q(vs[a] + vs[b]) - Q(vs[a]) - Q(vs[b])))
    for a in range(n):
        G[a, a] = 2 * Q(vs[a])
    return G.change_ring(ZZ)

def herm_coords(iko, h):
    return [ZZ(h[0, 0]), ZZ(h[1, 1])] + [ZZ(c) for c in iko.change_basis(h[0, 1])]

def is_product(iko, λ):
    G = humbert_gram(iko, λ)
    U = G.LLL_gram(); G = U.T * G * U
    return int(pari(G).qfminim(2, 10, 2)[0]) > 0      # vectors with q <= 1

if __name__ == '__main__':
    p = int(sys.argv[1])
    iko = IKO(ZZ(p)); K = KLPT2(iko)
    print("I2 product?", is_product(iko, iko.I2))
    for seed in range(int(sys.argv[2])):
        set_random_seed(seed)
        λ, μ = K.random_polarisation(), K.random_polarisation()
        γ, N = K.connecting_matrix(λ, μ)
        steps = iko.factor_matrix22(γ, λ)
        pol, hits = λ, []
        for k, st in enumerate(steps, 1):
            pol = IKO.codomain(st, pol)
            if k < len(steps) and is_product(iko, pol):
                hits.append(k)
        print(f"seed {seed}: {len(steps)} steps; products at steps {hits}", flush=True)
