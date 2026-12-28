"""Do TWO KLPT2 responses already leak?  Each response passes through a product
P_i = E_i × E_i', so two responses give four elliptic factors.  Within one
surface the two factors are λ-orthogonal, so any map between them is zero, and
the shortest candidate loop alternates between the two surfaces:

    E_1 -> E_2 -> E_1' -> E_2' -> E_1.

This script builds that loop and tests whether it is a non-scalar endomorphism
of E_1 (which an attacker could evaluate), as leak3.py does for the three-response
loop E_1 -> E_2 -> E_3 -> E_1.

Usage::

    sage g2sqisign/research/short_connections/leak2.py p [seeds] [minstep]

- ``p``: prime for ``IKO``.
- ``seeds``: number of random seeds to try (default 1).
- ``minstep``: ignore products before this step of the chain (default 280).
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
from sage.all import identity_matrix
from leak3 import *


def gram(iko, λ, basis):
    """Gram matrix of 2·Kform(λ, ·) on the given ZZ-basis of a submodule of O0².

    Used by :func:`norm1_vectors`.
    """
    n = len(basis)

    def add(u, v):
        return (u[0] + v[0], u[1] + v[1])

    return matrix(ZZ, n, n,
                  lambda a, b: (Kform(λ, add(basis[a], basis[b]))
                                - Kform(λ, basis[a]) - Kform(λ, basis[b]))
                  if a != b else 2 * Kform(λ, basis[a]))


def norm1_vectors(iko, λ, rows, limit=400):
    """Vectors of λ-norm 1 in the submodule of O0² spanned by ``rows``.

    Used by :func:`split1` and :func:`complement`.
    """
    basis = [from8(iko, r) for r in rows]
    G = gram(iko, λ, basis)
    U = G.LLL_gram()
    GR = U.T * G * U
    try:
        _, _, V = pari(GR).qfminim(2, limit, 2)
    except Exception:
        return []
    V = matrix(ZZ, V)
    if V.nrows() == 0 or V.ncols() == 0:
        return []
    out = []
    R = matrix(ZZ, rows)
    for col in (U * V).columns():
        c = R.T * col
        y = from8(iko, c)
        if Kform(λ, y) == 1:
            out.append(y)
    return out


def complement(iko, λ, x):
    """A nonzero vector of the λ-orthogonal complement of x in O0².

    The complement is a rank-1 module over B, so any nonzero vector in it spans
    the same ℚ-line of the second factor, and the loop of :func:`main` only
    depends on that line up to a rational factor.

    Used by :func:`factors`.
    """
    rows = identity_matrix(ZZ, 8).rows()
    L = matrix(ZZ, [list(2 * iko.change_basis(herm(λ, x, from8(iko, e)))) for e in rows])
    M2 = L.left_kernel().basis_matrix()
    if M2.nrows() != 4:
        return None
    return from8(iko, M2.rows()[0])


def factors(iko, λ):
    """The two factor directions (x, x') of a product polarisation λ.

    ``x`` spans the first factor; its λ-norm is the degree of the smallest
    isogeny from E0 to that factor, so it need not be 1.

    Used by :func:`main`.
    """
    x = split(iko, λ)
    if x is None:
        print("    no splitting vector", flush=True)
        return None
    xp = complement(iko, λ, x)
    if xp is None:
        print("    complement is not rank 4", flush=True)
        return None
    assert herm(λ, x, xp) == 0
    return x, xp


def beta(data, i, u, j, w):
    """The elliptic map E_u -> E_w, where E_u is a factor of P_i and E_w of P_j.

    Used by :func:`main`.
    """
    Si, _, _ = data[i]
    Sj, polj, _ = data[j]
    F = Sj * IKO.inverse(Si)                       # P_i -> P_j through A_pk
    y = (F[0, 0] * u[0] + F[0, 1] * u[1], F[1, 0] * u[0] + F[1, 1] * u[1])
    return herm(polj, w, y) / Kform(polj, w)


def scalar(z):
    """Is the quaternion ``z`` rational?

    Used by :func:`main`.
    """
    return all(c == 0 for c in list(z)[1:])


def main(p, seeds=1, minstep=280):
    iko = IKO(ZZ(p))
    K = KLPT2(iko)
    for seed in range(seeds):
        set_random_seed(seed)
        λ = K.random_polarisation()
        data = []
        tried = 0
        while len(data) < 2 and tried < 12:
            tried += 1
            μ = K.random_polarisation()
            γ, N = K.connecting_matrix(λ, μ)
            steps = iko.factor_matrix22(γ, λ)
            S, pol = iko.I2, λ
            n_ = 0
            for n_, st in enumerate(steps, 1):
                S, pol = st * S, IKO.codomain(st, pol)
                if n_ >= minstep and n_ < len(steps) and is_product(iko, pol):
                    break
            else:
                print(f"  seed {seed} chain {tried}: no product after step {minstep}", flush=True)
                continue
            if n_ >= len(steps):
                continue
            f = factors(iko, pol)
            if f is None:
                print(f"  seed {seed} chain {tried}: no unimodular splitting", flush=True)
                continue
            data.append((S, pol, f))
            print(f"  seed {seed} chain {tried}: product at step {n_} of {len(steps)}, "
                  f"K(x) = {Kform(pol, f[0])}, K(x') = {Kform(pol, f[1])}", flush=True)
        if len(data) < 2:
            print(f"seed {seed}: not enough chains through products", flush=True)
            continue
        (x0, x0p), (x1, x1p) = data[0][2], data[1][2]

        # the four-cycle E_1 -> E_2 -> E_1' -> E_2' -> E_1
        b1 = beta(data, 0, x0, 1, x1)            # E_1  -> E_2
        b2 = beta(data, 1, x1, 0, x0p)           # E_2  -> E_1'
        b3 = beta(data, 0, x0p, 1, x1p)          # E_1' -> E_2'
        b4 = beta(data, 1, x1p, 0, x0)           # E_2' -> E_1
        loop = b4 * b3 * b2 * b1
        print(f"seed {seed}: four-cycle = {loop}")
        print(f"seed {seed}: non-scalar? {not scalar(loop)}   "
              f"(norm {loop.reduced_norm() if loop != 0 else 0})")

        # controls
        back = beta(data, 1, x1, 0, x0) * b1
        print(f"  control, E_1 -> E_2 -> E_1 scalar? {scalar(back)}")
        same = beta(data, 0, x0, 0, x0p)
        print(f"  control, E_1 -> E_1' inside P_1 zero? {same == 0}")
        print(f"  individual maps zero? {[b == 0 for b in (b1, b2, b3, b4)]}", flush=True)


if __name__ == '__main__':
    main(int(sys.argv[1]),
         int(sys.argv[2]) if len(sys.argv) > 2 else 1,
         int(sys.argv[3]) if len(sys.argv) > 3 else 280)
