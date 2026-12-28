r"""Experiment 2: responses built from two reflections, i.e. from one hub surface.

The two-reflection formula ``X = adj(w) v`` gives `X^* h X = \det v \det w \cdot
r_v r_w(h)`.  A response needs `r_v r_w(\lambda_{\mathrm{chl}}) = \lambda_{\mathrm{pk}}`.
Writing `z = r_w(\lambda_{\mathrm{chl}})` for the vector halfway along, both
reflections are reflections in a difference of principal polarisations, so

.. MATH::

    w = \lambda_{\mathrm{chl}} - z, \quad v = \lambda_{\mathrm{pk}} - z, \quad
    X = \mathrm{adj}(w)\, v, \quad
    q = \frac{\det(\lambda_{\mathrm{chl}} - z) \det(\lambda_{\mathrm{pk}} - z)}{c^2},

where `c` is the content of `X`.  Every such `X` factors through the surface
`\mathcal{A}_z`, so the family is parametrised by one hub `z`, and

.. MATH::

    |\det(\lambda - z)| = 2 b(\lambda, z) - 2 = 2(\cosh d(\lambda, z) - 1)

for the Lorentzian form `b` on Hermitian matrices.  A good hub is therefore one
close to both `\lambda_{\mathrm{pk}}` and `\lambda_{\mathrm{chl}}` in the
hyperbolic metric.  This script enumerates hubs through the positive definite
form `P(z) = 2 b(T, z)^2 / \det T - \det z` for `T = \lambda_{\mathrm{pk}} +
\lambda_{\mathrm{chl}}`, keeps the principal polarisations among them, and
reports the best degree.  It also says whether the best hubs are products,
since a response through a new elliptic product leaks the key.

Usage::

    python exp2_reflections.py p bound [trials]

- ``p``: prime for :class:`IKO`.
- ``bound``: multiple of ``det T`` bounding `P(z)`; 4 to 16 is a sensible range.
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

from sage.all import QQ, ZZ, matrix, pari, set_random_seed, vector

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                '..', 'short_connections'))

from klpt2.cdklpt import KLPT2                                   # noqa: E402
from klpt2.iko import IKO                                        # noqa: E402
from refl import adj, bil, content, det, herm_basis              # noqa: E402
from short2 import Arith, reduce_pol                             # noqa: E402


def hub_form(iko, T):
    r"""Return a basis of the Hermitian lattice and the Gram matrix of `P`.

    `P(z) = 2 b(T, z)^2 / \det T - \det z` is positive definite for timelike
    ``T``.  The Gram is cleared of denominators by `\det T`.  Used by
    :func:`hubs`.
    """
    H = herm_basis(iko)
    dT = det(T)
    lin = vector(ZZ, [ZZ(2 * bil(T, h)) for h in H])
    G = matrix(QQ, 6, 6,
               lambda a, b: QQ(lin[a] * lin[b]) / (2 * dT) - QQ(bil(H[a], H[b])))
    return H, (G * dT * 2).change_ring(ZZ), dT


def hubs(iko, λ_pk, λ_chl, bound):
    r"""Return the principal polarisations ``z`` with `P(z)` small.

    Used by :func:`run`.
    """
    T = λ_pk + λ_chl
    H, G, dT = hub_form(iko, T)
    U = G.LLL_gram()
    Gr = U.T * G * U
    n = ZZ(pari(Gr).qfminim(2 * bound * dT, 0, 2)[0])
    _, _, vecs = pari(Gr).qfminim(2 * bound * dT, min(n, 400000), 2)
    out = []
    for col in (U * matrix(ZZ, vecs)).columns():
        for sign in (1, -1):
            z = sum(sign * c * h for c, h in zip(col, H))
            if det(z) == 1 and ZZ(z[0, 0]) > 0:
                out.append(z)
    return out, n


def is_product(iko, z):
    r"""Return whether the polarisation ``z`` is a product polarisation.

    A product is a polarisation whose reduction is diagonal.  Used by
    :func:`run`.
    """
    red, _ = iko.reduce_polarisation(z)
    return red[0, 1] == 0


def run(p, bound, trials):
    r"""Report the best hub degree against the counting heuristic.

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
        zs, n = hubs(iko, λ_pk, λ_chl, bound)
        res = []
        for z in zs:
            w, v = λ_chl - z, λ_pk - z
            X = adj(iko, w) * v
            if not X:
                continue
            N = det(v) * det(w)
            c = content(iko, X)
            X = X * (QQ(1) / c)
            N = ZZ(N / c ** 2)
            assert IKO.CT(X) * λ_chl * X == N * λ_pk, (N, z)
            res.append((N, c, z))
        dt = time.time() - t0
        if not res:
            print(f"p={p} tr={tr}: no hub found from {n} vectors ({dt:.1f}s)",
                  flush=True)
            continue
        res.sort(key=lambda u: u[0])
        best = res[:5]
        prod = sum(1 for N, _, z in best if is_product(iko, z))
        print(f"p={p} tr={tr}: λ_pk=({λ_pk[0,0]},{λ_pk[1,1]}) "
              f"λ_chl=({λ_chl[0,0]},{λ_chl[1,1]}) b={QQ(bil(λ_pk, λ_chl))} | "
              f"{len(zs)} hubs of {n} vectors ({dt:.1f}s) | "
              f"best q: {[ZZ(N) for N, _, _ in best]} "
              f"(contents {[ZZ(c) for _, c, _ in best]}) | "
              f"products among the best 5: {prod} | "
              f"2b={QQ(2 * bil(λ_pk, λ_chl))}, p^0.75/5={p ** 0.75 / 5:.1f}",
              flush=True)


if __name__ == '__main__':
    run(int(sys.argv[1]), int(sys.argv[2]),
        int(sys.argv[3]) if len(sys.argv) > 3 else 3)
