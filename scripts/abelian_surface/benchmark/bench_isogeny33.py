r"""
Benchmark the five kinds of `(3,3)`-isogenies in ``abelian_surface.py``.

For each characteristic `p \equiv 11 \bmod 12` this times, over
``reps`` kernels of each kind:

- Jacobian isogenies, on a quintic model of the superspecial curve `y^2 =
  x^6 + 1`;
- splittings, on Jacobians glued from `E \times E`, with `E: y^2 = x^3 + x`,
  along the kernel of the dual splitting;
- gluings, products of `3`-isogenies and anti-isometries, on `E \times E`.

Each isogeny is timed in three parts:

- setup: the data read off the kernel generators
  (:meth:`HyperellipticJacobian_g2_generic._kernel33_data` for Jacobians,
  :meth:`EllipticProduct._classify_kernel33` for products, which includes
  the theta section of a gluing kernel);
- codomain: the rest of the construction, including the certificate of a
  Jacobian or gluing codomain
  (:meth:`HyperellipticJacobian_g2_generic._u_from_section33` and
  :meth:`HyperellipticJacobian_g2_generic.jacobian33`,
  :meth:`HyperellipticJacobian_g2_generic.split33`,
  :meth:`EllipticProduct.gluing33`, :meth:`EllipticProduct.product33` or
  :meth:`EllipticProduct.anti_isometry33`); the row "Jacobian, square
  pencils" uses :meth:`HyperellipticJacobian_g2_generic._u_candidates33`
  in place of :meth:`HyperellipticJacobian_g2_generic._u_from_section33`,
  and the row "gluing, candidates" uses
  :meth:`EllipticProduct._fourth_branch_point33` (in the setup) and
  :meth:`EllipticProduct._glue33_by_candidates` in place of the theta
  route of :meth:`EllipticProduct.gluing33`;
- evaluation: the mean time of one image of a random point.

The kernel generators (a symplectic basis of the `3`-torsion) are computed
beforehand and are not timed. Primality proofs are turned off
(``proof.arithmetic(False)``) unless ``--proof`` is given: Sage proves the
primality of `p` whenever it builds certain fields and isomorphisms, which
costs about `0.2` s per proof at `512` bits. The script prints one Markdown
table, with times in milliseconds.

Usage::

    sage abelian_surface/benchmark/bench_isogeny33.py [bits ...] [--reps=5]
        [--points=20] [--proof]

- ``bits``: bit lengths of the characteristics; each `p` is the smallest
  prime `p \equiv 11 \bmod 12` of that length (default 6, 64, 128 and 256,
  where 6 gives `p = 47`).
- ``--reps``: kernels timed per kind (default 5).
- ``--points``: points evaluated per isogeny (default 20).
- ``--proof``: keep Sage's primality proofs.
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
import time

from sage.all import (GF, ZZ, EllipticCurve, next_prime, polygen, proof,
                      set_random_seed)

from abelian_surface.abelian_surface import (
    EllipticProduct, HyperellipticJacobian_g2_generic)


def prime_11_mod_12(bits):
    r"""Return the smallest prime `p \equiv 11 \bmod 12` with ``bits`` bits."""
    p = next_prime(ZZ(2) ** (bits - 1))
    while p % 12 != 11:
        p = next_prime(p)
    return p


def timed(f, *args):
    """Return ``f(*args)`` and its running time in milliseconds."""
    t = time.perf_counter()
    r = f(*args)
    return r, (time.perf_counter() - t) * 1000


def evaluation_ms(φ, points):
    """Return the mean time of ``φ`` on ``points``, in milliseconds."""
    t = time.perf_counter()
    for P in points:
        φ(P)
    return (time.perf_counter() - t) * 1000 / len(points)


def surfaces(p):
    r"""
    Return the quintic model `J` of `y^2 = x^6 + 1` and `E \times E` over
    `\mathbb{F}_{p^2}`, with their Frobenius polynomials cached.
    """
    t = polygen(GF(p))
    F = GF((p, 2), 'ω', modulus=t ** 2 + 1)
    x = polygen(F)
    J = HyperellipticJacobian_g2_generic(x ** 6 + 1)
    J.frobenius_polynomial.set_cache((polygen(ZZ) + p) ** 4)
    J = J.transform_to_quintic().codomain()
    E = EllipticCurve(F, [1, 0])
    E.set_order((p + 1) ** 2)
    A = EllipticProduct(E, E)
    A.frobenius_polynomial()
    return J, A


def bench_prime(p, reps, n_points):
    """Return the rows of the table for the characteristic ``p``."""
    J, A = surfaces(p)
    rows = {}

    def record(kind, setup, codomain, φ, points):
        row = rows.setdefault(kind, [0.0, 0.0, 0.0, 0])
        row[0] += setup
        row[1] += codomain
        row[2] += evaluation_ms(φ, points)
        row[3] += 1

    # Jacobian isogenies
    Ks = J.max_iso_33_subgroup_gens()
    points = [J.random_element() for _ in range(n_points)]
    for K in Ks[:: max(1, len(Ks) // reps)][:reps]:
        for kind, u_part in (('Jacobian', J._u_from_section33),
                             ('Jacobian, square pencils', J._u_candidates33)):
            data, t_setup = timed(J._kernel33_data, K)
            t = time.perf_counter()
            candidates = u_part(data)
            φ = J.jacobian33(K, data, candidates)
            t_codomain = (time.perf_counter() - t) * 1000
            record(kind, t_setup, t_codomain, φ, points)

    # products: gluing, product and anti-isometry kernels
    by_kind = {}
    for K in A.max_iso_33_subgroup_gens():
        by_kind.setdefault(A._classify_kernel33(K)[0], []).append(K)
    points = [A.random_element() for _ in range(n_points)]
    glued = []
    for K in by_kind.get('gluing', [])[:reps]:
        data, t_setup = timed(A._classify_kernel33, K)
        φ, t_codomain = timed(A.gluing33, K, data)
        record('gluing', t_setup, t_codomain, φ, points)
        glued.append(φ)
        t = time.perf_counter()
        data = A._classify_kernel33(K)
        γ = A._fourth_branch_point33(data[1])
        t_setup = (time.perf_counter() - t) * 1000
        φ, t_codomain = timed(A._glue33_by_candidates, K, γ)
        record('gluing, candidates', t_setup, t_codomain, φ, points)
    for kind, name, method in (('product', 'product', A.product33),
                               ('anti_isometry', 'anti-isometry',
                                A.anti_isometry33)):
        for K in by_kind.get(kind, [])[:reps]:
            data, t_setup = timed(A._classify_kernel33, K)
            φ, t_codomain = timed(method, K, data)
            record(name, t_setup, t_codomain, φ, points)

    # splittings, along the kernels of the duals of the gluings
    for ψ in glued:
        C = ψ.codomain()
        K = ψ.dual().kernel_gens()
        data, t_setup = timed(C._kernel33_data, K)
        φ, t_codomain = timed(C.split33, K, data)
        points = [C.random_element() for _ in range(n_points)]
        record('splitting', t_setup, t_codomain, φ, points)

    order = ['Jacobian', 'Jacobian, square pencils', 'splitting', 'gluing',
             'gluing, candidates', 'product', 'anti-isometry']
    return [(kind, *[v / rows[kind][3] for v in rows[kind][:3]],
             rows[kind][3]) for kind in order if kind in rows]


def main(args):
    opts = dict(a[2:].split('=') for a in args
                if a.startswith('--') and '=' in a)
    proof.arithmetic('--proof' in args)
    bits = [int(a) for a in args if not a.startswith('--')] or [6, 64, 128,
                                                                256]
    reps = int(opts.get('reps', 5))
    n_points = int(opts.get('points', 20))
    set_random_seed(2026)
    print("| kind | p (bits) | setup (ms) | codomain (ms) "
          "| evaluation (ms/point) | kernels |")
    print("|---|---|---|---|---|---|")
    for b in bits:
        p = prime_11_mod_12(b)
        for kind, s, c, e, n in bench_prime(p, reps, n_points):
            print(f"| {kind} | {p.nbits()} | {s:.2f} | {c:.2f} | {e:.3f} "
                  f"| {n} |", flush=True)


if __name__ == '__main__':
    main(sys.argv[1:])
