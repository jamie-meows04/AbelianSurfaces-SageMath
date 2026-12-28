"""Three KLPT2 responses from λ_pk; take a product surface P_i inside each chain,
split P_i = E_i × E_i' via an orthogonal decomposition of (O0^2, λ_{P_i}), and test
whether the loop of elliptic entries E_1 -> E_2 -> E_3 -> E_1 is a non-scalar
endomorphism of E_1 (which an attacker could evaluate).

Usage::

    sage g2sqisign/research/short_connections/leak3.py p [k]

- ``p``: prime for ``IKO``.
- ``k``: unused (default 350).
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

def coords8(iko, v):
    return vector(ZZ, [ZZ(c) for c in iko.change_basis(v[0])] + [ZZ(c) for c in iko.change_basis(v[1])])

def from8(iko, c):
    bs = list(iko.O0.basis())
    return (sum(ZZ(c[m]) * bs[m] for m in range(4)), sum(ZZ(c[4 + m]) * bs[m] for m in range(4)))

def Kform(λ, v):
    a, c = v
    return ZZ(λ[0, 0]) * a.reduced_norm() + ZZ(λ[1, 1]) * c.reduced_norm() + (a.conjugate() * λ[0, 1] * c).reduced_trace()

def herm(λ, x, y):   # x* λ y
    return (x[0].conjugate() * (λ[0, 0] * y[0] + λ[0, 1] * y[1])
            + x[1].conjugate() * (λ[1, 0] * y[0] + λ[1, 1] * y[1]))

def split(iko, λ):
    bs = list(iko.O0.basis())
    vecs = [(b, 0 * b) for b in bs] + [(0 * b, b) for b in bs]
    G = matrix(ZZ, 8, 8, lambda x, y: Kform(λ, (vecs[x][0] + vecs[y][0], vecs[x][1] + vecs[y][1]))
               - Kform(λ, vecs[x]) - Kform(λ, vecs[y]) if x != y else 2 * Kform(λ, vecs[x]))
    U = G.LLL_gram()
    _, _, V = pari(U.T * G * U).qfminim(2 * min((U.T * G * U).diagonal()), 50, 2)
    for col in (U * matrix(ZZ, V)).columns():
        x = from8(iko, col)
        span = matrix(QQ, [coords8(iko, (x[0] * b, x[1] * b)) for b in bs])
        M1 = span.row_space().intersection((QQ ** 8).span(identity_matrix_ZZ(8).rows(), ZZ)) if False else None
        # saturation of the rational span
        S = span.change_ring(QQ)
        M1 = matrix(ZZ, S.denominator() * S).saturation() if hasattr(matrix(ZZ, S.denominator() * S), 'saturation') else None
        lin = matrix(QQ, [[herm(λ, x, from8(iko, e))[0:4][t] if False else 0 for t in range(1)] for e in identity_matrix_ZZ(8).rows()])
        L = matrix(ZZ, [list(iko.change_basis(herm(λ, x, from8(iko, e))) * 2) for e in identity_matrix_ZZ(8).rows()])
        M2 = L.left_kernel().basis_matrix()
        if M1 is None:
            raise RuntimeError
        if abs((M1.stack(M2)).det()) == 1:
            return x
    return None

from sage.all import identity_matrix
def identity_matrix_ZZ(n): return identity_matrix(ZZ, n)

if __name__ == '__main__':
    p = int(sys.argv[1]); k = int(sys.argv[2]) if len(sys.argv) > 2 else 350
    iko = IKO(ZZ(p)); K = KLPT2(iko)
    set_random_seed(7)
    λ = K.random_polarisation()
    data = []
    tried = 0
    while len(data) < 3:
        tried += 1
        μ = K.random_polarisation()
        γ, N = K.connecting_matrix(λ, μ)
        steps = iko.factor_matrix22(γ, λ)
        S, pol = iko.I2, λ
        for n_, st in enumerate(steps, 1):
            S, pol = st * S, IKO.codomain(st, pol)
            if n_ >= 280 and is_product(iko, pol):
                break
        print("  chain", tried, ": first product at step", n_ if n_ < len(steps) else None, flush=True)
        if n_ >= len(steps):
            continue
        x = split(iko, pol)
        assert x is not None
        data.append((S, pol, x))
        print("response", len(data) - 1, "split found; K(x) =", Kform(pol, x), flush=True)
    def beta(i, j):
        Si, _, xi = data[i]; Sj, polj, xj = data[j]
        F = Sj * IKO.inverse(Si)                      # P_i -> P_j through A_pk (up to scalar)
        y = (F[0, 0] * xi[0] + F[0, 1] * xi[1], F[1, 0] * xi[0] + F[1, 1] * xi[1])
        return herm(polj, xj, y) / Kform(polj, xj)
    b12, b23, b31 = beta(0, 1), beta(1, 2), beta(2, 0)
    loop = b31 * b23 * b12
    print("loop endomorphism of E_1:", loop, " scalar?", loop in QQ or all(c == 0 for c in list(loop)[1:]))
    two = beta(1, 0) * b12
    print("control (back and forth, should be scalar):", all(c == 0 for c in list(two)[1:]))
