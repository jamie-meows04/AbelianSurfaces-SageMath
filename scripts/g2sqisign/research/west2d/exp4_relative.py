r"""Experiment 4: how close can the two surfaces be put, and what hub degree follows?

A one-hub response has degree about `2 b(\lambda_{\mathrm{pk}},
\lambda_{\mathrm{chl}})` for the Lorentzian form `b` on Hermitian matrices.
The signer may replace `\lambda_{\mathrm{chl}}` by `u^* \lambda_{\mathrm{chl}}
u` for any `u \in \mathrm{GL}_2(\mathcal{O}_0)`, since that is an isomorphism
of polarised surfaces, so what counts is

.. MATH::

    B_{\min} = \min_{u} b(\lambda_{\mathrm{pk}}, u^* \lambda_{\mathrm{chl}} u),
    \qquad
    b(\lambda_{\mathrm{pk}}, u^* \lambda_{\mathrm{chl}} u) = Q(u) / 4,

with `Q` the rank-16 form of :mod:`exp1_lattice`.  So `B_{\min}` is the
shortest vector of `Q` of degree 1, and the degree-1 condition is the same
obstruction that stopped the October search: a short vector rarely completes
to a basis.  This script enumerates short vectors of `Q`, reports the smallest
degree-1 one and the proportion of short vectors that have degree 1, then
reruns the hub search of :mod:`exp2_reflections` on the reduced pair.

Usage::

    python exp4_relative.py p bound [trials]

- ``p``: prime for :class:`IKO`.
- ``bound``: bound on `Q/4`, i.e. on `b`; take a few times `p^{3/4}`.
- ``trials``: number of random pairs (default 2).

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
from itertools import product

import numpy as np
from sage.all import QQ, ZZ, matrix, pari, set_random_seed

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                '..', 'short_connections'))

from klpt2.cdklpt import KLPT2                                   # noqa: E402
from klpt2.iko import IKO                                        # noqa: E402
from exp1_lattice import response_gram, unpack                   # noqa: E402
from exp2_reflections import hubs                                # noqa: E402
from refl import adj, bil, content, det                          # noqa: E402
from short2 import Arith, reduce_pol                             # noqa: E402


def nrm(A, x):
    r"""Return the reduced norms of the quaternions with coordinates ``x``.

    Used by :func:`smallest_isomorphism`.
    """
    return A.mul(x, A.conj(x)) @ A.TRD // 2


def smallest_isomorphism(A, λ_pk, λ_chl, bound):
    r"""Return the shortest degree-1 vector of `Q`, with the counts.

    The output is ``(u, b, n_short, n_unimodular)``, where ``u`` minimises
    `b(\lambda_{\mathrm{pk}}, u^* \lambda_{\mathrm{chl}} u) = b`.  Used by
    :func:`run`.
    """
    G = response_gram(A, λ_pk, λ_chl)
    U = G.LLL_gram()
    Gr = U.T * G * U
    n = ZZ(pari(Gr).qfminim(4 * bound, 0, 2)[0])
    _, _, vecs = pari(Gr).qfminim(4 * bound, min(n, 4000000), 2)
    V = (U.numpy(dtype='int64') @ matrix(ZZ, vecs).numpy(dtype='int64')).T
    a, c, b_, d = V[:, :4], V[:, 4:8], V[:, 8:12], V[:, 12:]
    deg = (nrm(A, a) * nrm(A, d) + nrm(A, b_) * nrm(A, c)
           - A.mul(A.mul(A.conj(a), b_), A.mul(A.conj(d), c)) @ A.TRD)
    keep = np.nonzero(deg == 1)[0]
    Gn = np.array(G, dtype=np.int64)
    best, n_uni = None, len(keep)
    for idx in keep:
        bval = QQ(ZZ(int(V[idx] @ Gn @ V[idx]))) / 4
        if best is None or bval < best[1]:
            best = (unpack(A, V[idx]), bval)
    return best, n, n_uni


def generators(iko, rng=1):
    r"""Return elementary generators of `\mathrm{GL}_2(\mathcal{O}_0)`.

    These are the two families of elementary matrices whose entry has
    coordinates at most ``rng`` in absolute value, the swap, and the units of `\mathcal{O}_0`.  Used by
    :func:`descend`.
    """
    basis = list(iko.O0.basis())
    out = [iko.matrix(0, 1, 1, 0)]
    for cs in product(range(-rng, rng + 1), repeat=4):
        α = sum(c * b for c, b in zip(cs, basis))
        if not α:
            continue
        out.append(iko.matrix(1, α, 0, 1))
        out.append(iko.matrix(1, 0, α, 1))
        if α.reduced_norm() == 1:
            out.append(iko.matrix(α, 0, 0, 1))
    return out


def descend(iko, A, λ_pk, λ_chl, gens, steps=400):
    r"""Reduce `b(\lambda_{\mathrm{pk}}, u^* \lambda_{\mathrm{chl}} u)` greedily.

    This starts at `u = 1` and repeatedly multiplies by the generator that
    lowers `b` the most, which is what a signer would run.  The output is
    ``(u, b, number of steps)``.  Used by :func:`run`.
    """
    u = iko.I2
    μ = λ_chl
    b = QQ(bil(λ_pk, μ))
    for step in range(steps):
        best = None
        for E in gens:
            μ2 = IKO.CT(E) * μ * E
            b2 = QQ(bil(λ_pk, μ2))
            if b2 >= 1 and (best is None or b2 < best[1]):
                best = (E, b2, μ2)
        if best is None or best[1] >= b:
            return u, b, step
        E, b, μ = best
        u = u * E
    return u, b, steps


def run(p, bound, trials):
    r"""Report `B_{\min}` and the hub degree it gives.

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
        b0 = QQ(bil(λ_pk, λ_chl))

        t0 = time.time()
        best, n, n_uni = smallest_isomorphism(A, λ_pk, λ_chl, bound)
        t_iso = time.time() - t0
        if best is None:
            print(f"p={p} tr={tr}: no degree-1 vector with b <= {bound} "
                  f"among {n} short vectors ({t_iso:.1f}s)", flush=True)
            continue
        u, b_min = best
        λ_new = IKO.CT(u) * λ_chl * u
        λ_new.set_immutable()
        assert iko.is_polarisation(λ_new)
        assert QQ(bil(λ_pk, λ_new)) == b_min

        t0 = time.time()
        zs, nz = hubs(iko, λ_pk, λ_new, 16)
        res = []
        for z in zs:
            w, v = λ_new - z, λ_pk - z
            X = adj(iko, w) * v
            if not X:
                continue
            N = det(v) * det(w)
            c = content(iko, X)
            X = X * (QQ(1) / c)
            N = ZZ(N / c ** 2)
            assert IKO.CT(X) * λ_new * X == N * λ_pk, (N, z)
            res.append(N)
        t_hub = time.time() - t0
        res.sort()
        print(f"p={p} tr={tr}: b before {b0}, B_min {b_min} "
              f"({n_uni} degree-1 of {n} short vectors, 1 in "
              f"{float(n / max(n_uni, 1)):.3g}, {t_iso:.1f}s) | "
              f"hubs {len(zs)} of {nz} ({t_hub:.1f}s), best q {res[:4]} | "
              f"2B_min={2 * b_min}, p^0.75/5={p ** 0.75 / 5:.1f}, p+1={p + 1}",
              flush=True)


def run_descent(p, trials, rng=1):
    r"""Report what the greedy descent reaches, with the hub degree.

    Used by the command line of this module.
    """
    iko = IKO(ZZ(p))
    K = KLPT2(iko)
    A = Arith(iko)
    gens = generators(iko, rng)
    for tr in range(trials):
        set_random_seed(tr)
        λ_pk, _ = reduce_pol(iko, A, K.random_polarisation())
        λ_chl, _ = reduce_pol(iko, A, K.random_polarisation())
        if λ_chl[0, 0] < λ_pk[0, 0]:
            λ_pk, λ_chl = λ_chl, λ_pk
        b0 = QQ(bil(λ_pk, λ_chl))
        t0 = time.time()
        u, b, steps = descend(iko, A, λ_pk, λ_chl, gens)
        t_des = time.time() - t0
        λ_new = IKO.CT(u) * λ_chl * u
        λ_new.set_immutable()
        assert iko.is_polarisation(λ_new)
        zs, nz = hubs(iko, λ_pk, λ_new, 16)
        res = []
        for z in zs:
            w, v = λ_new - z, λ_pk - z
            X = adj(iko, w) * v
            if not X:
                continue
            c = content(iko, X)
            N = ZZ(det(v) * det(w) / c ** 2)
            assert IKO.CT(X * (QQ(1) / c)) * λ_new * (X * (QQ(1) / c)) == N * λ_pk
            res.append(N)
        res.sort()
        print(f"p={p} tr={tr}: b {b0} -> {b} in {steps} steps ({t_des:.1f}s) | "
              f"hubs {len(zs)} of {nz}, best q {res[:4]} | "
              f"p^0.75/5={p ** 0.75 / 5:.1f}, p+1={p + 1}", flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'descent':
        run_descent(int(sys.argv[2]),
                    int(sys.argv[3]) if len(sys.argv) > 3 else 3,
                    int(sys.argv[4]) if len(sys.argv) > 4 else 1)
    else:
        run(int(sys.argv[1]), int(sys.argv[2]),
            int(sys.argv[3]) if len(sys.argv) > 3 else 2)
