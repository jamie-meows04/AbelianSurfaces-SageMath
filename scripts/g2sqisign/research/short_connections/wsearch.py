"""γ = adj(w) v with v = Q(w)(μ - λ) - 2B(μ,w) w: r_v r_w μ = λ; search small w in the
rank-6 Hermitian lattice using the majorant 2B(w,λ)^2 - det w.

Usage::

    sage g2sqisign/research/short_connections/wsearch.py p trials bound

- ``p``: prime for ``IKO``.
- ``trials``: number of random pairs.
- ``bound``: search bound on the majorant of w.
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

def search_w(iko, λ, μ, bound, cap=200000):
    H = herm_basis(iko)
    n = len(H)
    Bm = matrix(QQ, n, n, lambda a, b: bil(H[a], H[b]))
    l = vector(QQ, [bil(h, λ) for h in H])
    M = 2 * (2 * l.outer_product(l) - Bm)          # 2 * majorant, integral
    M = M.change_ring(ZZ)
    U = M.LLL_gram(); Mr = U.T * M * U
    _, _, vecs = pari(Mr).qfminim(2 * bound, cap, 2)
    out = []
    for c in (U * matrix(ZZ, vecs)).columns():
        w = sum((ZZ(ci) * h for ci, h in zip(c, H)), 0 * H[0])
        qw = det(w)
        if qw == 0:
            continue
        v = qw * (μ - λ) - 2 * bil(μ, w) * w
        v = v.change_ring(iko.O0.quaternion_algebra()) if False else v
        if det(v) == 0:
            continue
        γ = adj(iko, w) * v
        cont = content(iko, γ)
        N = det(v) * qw / cont ** 2
        γ = γ * (QQ(1) / cont)
        if N <= 0:
            continue
        out.append((ZZ(N), w, γ))
    out.sort(key=lambda t: t[0])
    return out

if __name__ == '__main__':
    p = int(sys.argv[1]); trials = int(sys.argv[2]); bound = int(sys.argv[3])
    iko = IKO(ZZ(p)); K = KLPT2(iko); A = Arith(iko)
    for tr in range(trials):
        set_random_seed(tr)
        λ, _ = reduce_pol(iko, A, K.random_polarisation())
        μ, _ = reduce_pol(iko, A, K.random_polarisation())
        if μ[0, 0] < λ[0, 0]:
            λ, μ = μ, λ
        out = search_w(iko, λ, μ, bound)
        for N, w, γ in out[:3]:
            assert IKO.CT(γ) * μ * γ == N * λ, N
        Ns = sorted(set(int(N) for N, _, _ in out))
        print(f"p={p} tr={tr}: {len(out)} w's; smallest N {Ns[:8]}; p^.75/5={p**.75/5:.1f}", flush=True)
