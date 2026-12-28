r"""
Tests for the duals of `(3,3)`-isogenies (``dual`` methods in
``abelian_surface_hom.py``) and for their base change.

For every kind of `(3,3)`-isogeny (Jacobian, splitting, gluing, product,
anti-isometry), on quintic and sextic models, over extensions and for short
chains, the dual `\hat\varphi` is checked to satisfy `\hat\varphi \circ
\varphi = [d]` and `\varphi \circ \hat\varphi = [d]` on random points, to
kill its stored kernel, and to have dual `\varphi`. The base change
``change_ring`` of a `(3,3)`-isogeny is checked to agree with the isogeny on
base changed points.

Usage::

    sage tests/test_dual33.py [quick]

- ``quick``: shorter run with fewer kernels.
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

from sage.all import GF, EllipticCurve, polygen, set_random_seed

from abelian_surface.abelian_surface import (
    EllipticProduct, HyperellipticJacobian_g2_generic as Jac)
from abelian_surface.abelian_surface_hom import AbelianSurfaceHom_composite
from test_isogenies import field
from test_isogenies33 import split_kernels, superspecial

QUICK = 'quick' in sys.argv
FAILURES = []


def check(name, ok, detail=''):
    """Record and print the result of one check."""
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)
    if not ok:
        FAILURES.append(name)


def check_dual(φ, name, n_points=3):
    r"""
    Check `\hat\varphi \circ \varphi = [d]`, `\varphi \circ \hat\varphi =
    [d]`, that `\hat\varphi` kills its kernel and that its dual is
    `\varphi`.
    """
    t = time.time()
    φ̂ = φ.dual()
    t = time.time() - t
    A, B = φ.domain(), φ.codomain()
    d = φ.reduced_degree()
    ok = (φ̂.domain() is B and φ̂.reduced_degree() == d
          and all(φ̂(φ(P)) == d * P
                  for P in (A.random_element() for _ in range(n_points)))
          and all(φ(φ̂(Q)) == d * Q
                  for Q in (B.random_element() for _ in range(n_points)))
          and φ̂.dual() is φ
          and all(φ̂(G) == A() for G in φ̂.kernel_gens()))
    check(name, ok, f"{type(φ̂).__name__} ({t * 1000:.0f} ms)")


def run():
    set_random_seed(2026)
    step = 13 if QUICK else 3

    print("\n=== Jacobian isogenies ===")
    for p in ([47] if QUICK else [47, 227]):
        J = superspecial(p)
        Ks = J.max_iso_33_subgroup_gens()
        for i in range(0, 40, step):
            check_dual(J.isogeny33(Ks[i]), f"jacobian33 p={p} kernel {i}")
    J6 = superspecial(47, quintic=False)
    K = J6.max_iso_33_subgroup_gens()[4]
    check_dual(J6.isogeny33(K), "isogeny33 on a sextic model")

    print("\n=== splitting and gluing ===")
    keys = (['p47', 'bhls_30'] if QUICK
            else ['p47', 'p227', 'bhls_30', 'bhls_90'])
    for i, (key, J, K, _) in enumerate(split_kernels(keys)):
        if i % step:
            continue
        φ = J.split33(K)
        check_dual(φ, f"split33 {key}")
        if φ.dual().kernel_gens():
            A = φ.codomain()
            check_dual(A.gluing33(φ.dual().kernel_gens()),
                       f"gluing33 {key}")

    print("\n=== products ===")
    F = field(47)
    E = EllipticCurve(F, [1, 0])
    A = EllipticProduct(E, E)
    seen = {}
    for K in A.max_iso_33_subgroup_gens():
        kind = A._classify_kernel33(K)[0]
        seen[kind] = seen.get(kind, 0) + 1
        if seen[kind] <= (1 if QUICK else 3):
            check_dual(A.isogeny33(K), f"{kind} on E x E")

    print("\n=== extensions and base change ===")
    J1 = Jac(polygen(GF(47)) ** 6 + 1)
    L = F
    G = J1.change_ring(L).max_iso_33_subgroup_gens()[2]
    φ = J1.isogeny33(G)
    check_dual(φ, "isogeny33 with a kernel over an extension")
    J = superspecial(47)
    φ = J.isogeny33(J.max_iso_33_subgroup_gens()[7])
    M = F.extension(2, 'β')
    φM = φ.change_ring(M)
    JM = φM.domain()
    ok = all(φM(JM.base_change_point(D))
             == φM.codomain().base_change_point(φ(D))
             for D in (J.random_element() for _ in range(3)))
    P = JM.random_element()
    check("change_ring of a JacobianIsogeny33", ok
          and φM(2 * P) == 2 * φM(P))

    print("\n=== chains ===")
    J = superspecial(47)
    factors, A = [], J
    for k in range(3):
        Ks = A.max_iso_33_subgroup_gens()
        ψ = A.isogeny33(Ks[(11 * k + 5) % 40])
        factors.append(ψ)
        A = ψ.codomain()
    φ = AbelianSurfaceHom_composite.from_factors(factors, ())
    check_dual(φ, "chain of three (3,3)-isogenies", n_points=2)

    print(f"\n{len(FAILURES)} failures", FAILURES)


if __name__ == '__main__':
    t = time.time()
    run()
    print(f"time {time.time() - t:.1f}s")
    sys.exit(1 if FAILURES else 0)
