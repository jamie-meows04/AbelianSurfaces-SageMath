r"""Experiment 1: how dense are polarised responses in the response lattice?

A genus-2 SQIsign2D-West response is a matrix `\sigma \in \mathrm{M}_2(\mathcal{O}_0)`
with `\sigma^* \lambda_{\mathrm{chl}} \sigma = q \lambda_{\mathrm{pk}}` and `q`
small. The ambient set `\mathrm{M}_2(\mathcal{O}_0)` is a rank-16 lattice, and

.. MATH::

    Q(\sigma) = \mathrm{trd}\,\mathrm{tr}\!\left(
        \mathrm{adj}(\lambda_{\mathrm{pk}})\, \sigma^* \lambda_{\mathrm{chl}} \sigma
    \right)

is a positive definite quadratic form on it with `Q(\sigma) = 4q` on polarised
`\sigma`.  So lattice reduction on `Q` is the dimension-1 strategy (LLL on the
ideal lattice) transplanted to genus 2.  This script measures what it gives.

For each random pair of reduced polarisations it reports

- the lattice minimum `\min Q / 4` (what reduction reaches, polarised or not),
- the smallest polarised degree `q_{\min}` found by the column search of
  :mod:`short2` (the true answer),
- the number of lattice vectors with `Q \le 4 q_{\min}` against the number of
  polarised ones among them, i.e. the rejection rate of "reduce, then test".

Usage::

    python exp1_lattice.py p X [trials]

- ``p``: prime for :class:`IKO`.
- ``X``: bound on the polarised degree for the column search.
- ``trials``: number of random pairs (default 3).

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

import os
import sys
import time
from collections import defaultdict

import numpy as np
from sage.all import ZZ, matrix, pari, set_random_seed, vector

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                '..', 'short_connections'))

from klpt2.cdklpt import KLPT2                                   # noqa: E402
from klpt2.iko import IKO                                        # noqa: E402
from short2 import Arith, reduce_pol, search, to_matrix          # noqa: E402


def response_gram(A, λ_pk, λ_chl):
    r"""Return the `16 \times 16` Gram matrix of `Q` on `\mathrm{M}_2(\mathcal{O}_0)`.

    A matrix is written as a pair of columns, each a vector of `\mathbb{Z}^8`
    in the basis of `\mathcal{O}_0^2`, so the coordinates are
    ``(column 1, column 2)``.  Used by :func:`run`.
    """
    B = A.herm_tensor(λ_chl)                       # B[x, y] = coords of e_x* λ_chl e_y
    s, r, _, t = λ_pk.list()
    rbar = A.conj(A.q(r))
    trd = A.TRD

    H = np.einsum('xyc,c->xy', B, trd)             # trd(e_x* λ_chl e_y)
    Hmix = np.zeros((8, 8))
    for x in range(8):
        prod = A.mul(np.repeat(rbar[None, :], 8, axis=0), B[x])
        Hmix[x] = prod @ trd                       # trd(r̄ · e_x* λ_chl e_y)

    G = np.zeros((16, 16), dtype=object)
    s, t = ZZ(s), ZZ(t)
    for x in range(8):
        for y in range(8):
            G[x, y] = t * ZZ(H[x, y])
            G[8 + x, 8 + y] = s * ZZ(H[x, y])
            G[x, 8 + y] = -ZZ(Hmix[x, y])
            G[8 + y, x] = -ZZ(Hmix[x, y])
    return matrix(ZZ, 16, 16, G.tolist())


def unpack(A, x):
    r"""Return the matrix with coordinate vector ``x`` of `\mathbb{Z}^{16}`.

    Used by :func:`run`.
    """
    v, w = vector(ZZ, x[:8]), vector(ZZ, x[8:])
    return to_matrix(A, np.array(v, dtype=np.int64), np.array(w, dtype=np.int64))


def polarised_degree(σ, λ_pk, λ_chl):
    r"""Return `q` if `\sigma^* \lambda_{\mathrm{chl}} \sigma = q \lambda_{\mathrm{pk}}`, else ``None``.

    Used by :func:`run`.
    """
    P = IKO.CT(σ) * λ_chl * σ
    a, b, _, d = P.list()
    s, r, _, t = λ_pk.list()
    if a == 0:
        return None
    if a * t != d * s or a * r != b * s:
        return None
    q = ZZ(a) / ZZ(s)
    return q if q in ZZ else None


def scaling(p, trials, Xs):
    r"""Report the discriminant and the vector counts without the column search.

    The number of polarised `\sigma` with `q \le X` is taken from the counting
    heuristic `720 X^4 / p^3` of ``short2.py`` instead of being enumerated, so
    this runs at primes where the column search is out of reach.  ``Xs`` is the
    list of degree bounds to report.  Used by the command line of this module.
    """
    iko = IKO(ZZ(p))
    K = KLPT2(iko)
    A = Arith(iko)
    for tr in range(trials):
        set_random_seed(tr)
        λ_pk, _ = reduce_pol(iko, A, K.random_polarisation())
        λ_chl, _ = reduce_pol(iko, A, K.random_polarisation())
        if λ_chl[0, 0] < λ_pk[0, 0]:
            λ_pk, λ_chl = λ_chl, λ_pk
        G = response_gram(A, λ_pk, λ_chl)
        U = G.LLL_gram()
        Gr = U.T * G * U
        q_lat = min(Gr.diagonal()) / 4
        out = []
        for X in Xs:
            n_lat = 2 * ZZ(pari(Gr).qfminim(4 * X, 0, 2)[0])
            n_pol = 720.0 * X ** 4 / p ** 3
            model = 2 * 15420.0 * X ** 8 / p ** 4
            out.append(f"X={X}: {n_lat} (model {model:.3g}) vs ~{n_pol:.3g} "
                       f"(1 in {n_lat / max(n_pol, 1e-9):.3g}, "
                       f"law 21X^4/p = {21.4 * X ** 4 / p:.3g})")
        print(f"p={p} tr={tr}: λ_pk=({λ_pk[0,0]},{λ_pk[1,1]}) "
              f"λ_chl=({λ_chl[0,0]},{λ_chl[1,1]}) | det(G)={G.det().factor()} "
              f"| lattice min Q/4={q_lat} | " + "; ".join(out), flush=True)


def run(p, X, trials):
    r"""Report the lattice minimum, the true minimum and the density.

    Used by the command line of this module.
    """
    iko = IKO(ZZ(p))
    K = KLPT2(iko)
    A = Arith(iko)
    for tr in range(trials):
        set_random_seed(tr)
        λ_pk, _ = reduce_pol(iko, A, K.random_polarisation())
        λ_chl, _ = reduce_pol(iko, A, K.random_polarisation())
        if λ_chl[0, 0] < λ_pk[0, 0]:
            λ_pk, λ_chl = λ_chl, λ_pk

        t0 = time.time()
        sols, _, _, _ = search(A, λ_pk, λ_chl, X)
        t_brute = time.time() - t0
        if not sols:
            print(f"p={p} tr={tr}: no polarised σ with q <= {X}", flush=True)
            continue
        q_min = min(N for N, _, _ in sols)

        G = response_gram(A, λ_pk, λ_chl)
        # sanity: Q(σ) = 4q on the polarised solutions
        for N, v1, v2 in sols[:3]:
            x = vector(ZZ, list(v1) + list(v2))
            assert x * G * x == 4 * N, (x * G * x, N)

        t0 = time.time()
        U = G.LLL_gram()
        Gr = U.T * G * U
        q_lat = min(Gr.diagonal()) / 4
        bound = 4 * q_min
        n_short = ZZ(pari(Gr).qfminim(bound, 0, 2)[0])
        _, _, vecs = pari(Gr).qfminim(bound, min(n_short, 200000), 2)
        V = (U * matrix(ZZ, vecs)).columns()
        t_lat = time.time() - t0

        n_pol = defaultdict(int)
        for x in V:
            q = polarised_degree(unpack(A, x), λ_pk, λ_chl)
            if q is not None:
                n_pol[ZZ(q)] += 1
        n_pol_tot = sum(n_pol.values())
        print(f"p={p} tr={tr}: λ_pk=({λ_pk[0,0]},{λ_pk[1,1]}) "
              f"λ_chl=({λ_chl[0,0]},{λ_chl[1,1]}) | "
              f"q_min={q_min} (brute {t_brute:.1f}s), "
              f"lattice min Q/4={q_lat} ({t_lat:.1f}s), "
              f"pairs with Q<=4q_min: {2 * n_short} of which polarised "
              f"{2 * n_pol_tot} (1 in {float(n_short / max(n_pol_tot, 1)):.3g}); "
              f"p^0.75={p ** 0.75:.1f}", flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'scaling':
        scaling(int(sys.argv[2]), int(sys.argv[3]),
                [int(x) for x in sys.argv[4].split(',')])
    else:
        run(int(sys.argv[1]), int(sys.argv[2]),
            int(sys.argv[3]) if len(sys.argv) > 3 else 3)
