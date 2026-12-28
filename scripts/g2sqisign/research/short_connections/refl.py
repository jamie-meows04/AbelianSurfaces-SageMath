"""Two-reflection connections: γ = adj(λ - μ) v, v ∈ λ^⊥ (quinary lattice),
γ* μ γ = det(v) det(λ - μ) λ.

Usage::

    sage g2sqisign/research/short_connections/refl.py p trials

- ``p``: prime for ``IKO``.
- ``trials``: number of random pairs.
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

import sys, itertools
from short2 import *
from sage.all import QQ

def det(h): return ZZ(h[0, 0]) * ZZ(h[1, 1]) - ZZ(h[0, 1].reduced_norm())
def adj(iko, h): return iko.matrix(h[1, 1], -h[0, 1], -h[1, 0], h[0, 0])
def bil(h, v): return (det(h + v) - det(h) - det(v)) / 2

def herm_basis(iko):
    bs = list(iko.O0.basis())
    out = [iko.matrix(1, 0, 0, 0), iko.matrix(0, 0, 0, 1)]
    out += [iko.matrix(0, b, b.conjugate(), 0) for b in bs]
    return out

def quinary(iko, λ):
    """Basis and Gram (of -2 det) of the quinary lattice λ^⊥ in the Hermitian lattice."""
    H = herm_basis(iko)
    lin = vector(ZZ, [ZZ(2 * bil(h, λ)) for h in H])
    Kb = matrix(ZZ, [lin]).right_kernel().basis_matrix()
    vs = [sum(c * h for c, h in zip(row, H)) for row in Kb.rows()]
    G = matrix(ZZ, 5, 5, lambda a, b: -2 * bil(vs[a], vs[b]))
    return vs, G

def content(iko, γ):
    from sage.all import gcd
    g = 0
    for x in γ.list():
        for c in iko.change_basis(x):
            g = gcd(g, ZZ(c))
    return g

def best(iko, λ, μ, nv=60):
    vs, G = quinary(iko, λ)
    U = G.LLL_gram(); G2 = U.T * G * U
    vs = [sum(c * v for c, v in zip(col, vs)) for col in U.columns()]
    _, _, vecs = pari(G2).qfminim(4 * max(G2.diagonal()), nv, 2)
    w = λ - μ
    res = []
    for col in matrix(ZZ, vecs).columns():
        v = sum(c * b for c, b in zip(col, vs))
        γ = adj(iko, w) * v
        N = det(v) * det(w)
        c = content(iko, γ)
        γ = γ * (QQ(1) / c); N = N / c ** 2
        assert IKO.CT(γ) * μ * γ == N * λ
        res.append((N, -det(v), -det(w), c))
    return min(res)

if __name__ == '__main__':
    p = int(sys.argv[1]); trials = int(sys.argv[2])
    iko = IKO(ZZ(p)); K = KLPT2(iko); A = Arith(iko)
    for tr in range(trials):
        set_random_seed(tr)
        λ, _ = reduce_pol(iko, A, K.random_polarisation())
        μ, _ = reduce_pol(iko, A, K.random_polarisation())
        if μ[0, 0] < λ[0, 0]:
            λ, μ = μ, λ
        N, qv, qw, c = best(iko, λ, μ)
        # also try frames μ -> U* μ U for small elementary U
        bestN = (N, 'id')
        bs = list(iko.O0.basis())
        for cs in itertools.product(range(-1, 2), repeat=4):
            α = sum(ci * b for ci, b in zip(cs, bs))
            for U in (iko.matrix(1, α, 0, 1), iko.matrix(1, 0, α, 1)):
                μ2 = IKO.CT(U) * μ * U
                N2 = best(iko, λ, μ2, 20)[0]
                if N2 < bestN[0]:
                    bestN = (N2, 'U')
        print(f"p={p} tr={tr}: λ=({λ[0,0]},{λ[1,1]}) μ=({μ[0,0]},{μ[1,1]}) B-term |det(λ-μ)|={qw}; "
              f"min N (frame fixed) = {N} [|Q(v)|={qv}, content {c}]; min over small frames = {bestN[0]}; p^.75/5={p**.75/5:.1f}", flush=True)
