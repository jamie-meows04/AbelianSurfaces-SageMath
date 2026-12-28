"""
Round-trip tests for ``IKO.isogeny_to_matrix`` and ``IKO.matrix_to_isogeny``
(Algorithms 4 and 2 of CDKLPT2025, Section 4).

Usage::

    sage tests/test_iko_conversion.py [quick]

- ``quick``: shorter run with fewer random cases.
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

from sage.all import Integer, randrange
from klpt2.iko import IKO

QUICK = 'quick' in sys.argv
failures = []


def check(name, ok):
    print(("PASS  " if ok else "FAIL  ") + name)
    if not ok:
        failures.append(name)


def random_kernel(A0, e):
    """Return a random maximal isotropic kernel of type (2^e, 2^e)."""
    P1, P2, Q1, Q2 = A0.symplectic_torsion_basis(2 ** e)
    a, b, c = [randrange(2 ** e) for _ in range(3)]
    # (P1 + a Q1 + b Q2, P2 + b Q1 + c Q2) is isotropic (symmetric matrix)
    X = P1 + a * Q1 + b * Q2
    Y = P2 + b * Q1 + c * Q2
    return (X, Y)


def run(iko, es, trials):
    A0 = iko.A0
    O0 = iko.O0
    for e in es:
        ok = True
        for _ in range(trials):
            K = random_kernel(A0, e)
            γ = iko.isogeny_to_matrix(K)
            μ = IKO.codomain(γ, iko.I2)
            ok &= IKO.degrd(γ) == 2 ** e and iko.is_polarisation(μ)
            ψ = iko.matrix_to_isogeny(γ)
            ok &= all(ψ(G) == ψ.codomain()() for G in K)
            ok &= ψ.degrd() == 2 ** e
            γ2 = iko.isogeny_to_matrix(ψ.kernel_gens())
            υ = γ2 * IKO.inverse(γ)
            ok &= IKO.degrd(υ) == 1 and all(t in O0 for t in υ.list())
        check(f"p={iko.p if iko.p < 10**6 else 'big'} (2^{e},2^{e}) round "
              f"trip x{trials}", ok)


iko = IKO(Integer(6143))
t = time.time()
run(iko, [1, 2, 5, 11] if QUICK else [1, 2, 3, 5, 8, 10, 11], 3)

# kernels of type (2^e, 2^(e-f), 2^f)
A0 = iko.A0
ok = True
for e, f in [(5, 2), (6, 3), (11, 4)]:
    B = A0.symplectic_torsion_basis(2 ** e)
    P1, P2, Q1, Q2 = B
    K = (P1 + P2, 2 ** f * (Q1 - Q2), 2 ** (e - f) * P1)
    γ = iko.isogeny_to_matrix(K)
    ok &= IKO.degrd(γ) == 2 ** e
    ok &= iko.is_polarisation(IKO.codomain(γ, iko.I2))
    ψ = iko.matrix_to_isogeny(γ)
    ok &= all(ψ(G) == ψ.codomain()() for G in K)
    ok &= ψ.codomain().is_isomorphic(A0.isogeny(K).codomain())
check("(2^e, 2^(e-f), 2^f) kernels", ok)

# the 15 polarised matrices of matrices22
ok = True
n = 0
for γ in iko.matrices22:
    if iko.is_polarisation(IKO.codomain(γ, iko.I2)):
        n += 1
        ψ = iko.matrix_to_isogeny(γ)
        γ2 = iko.isogeny_to_matrix(ψ.kernel_gens())
        υ = γ2 * IKO.inverse(γ)
        ok &= IKO.degrd(υ) == 1 and all(t in iko.O0 for t in υ.list())
check(f"matrices22: {n} polarised steps round trip", ok and n == 15)

# non-isotropic kernels are rejected
P1, P2, Q1, Q2 = A0.symplectic_torsion_basis(8)
try:
    iko.isogeny_to_matrix((P1, Q1))
    check("non-isotropic kernel rejected", False)
except ValueError:
    check("non-isotropic kernel rejected", True)

# isogenies A -> B between codomains of matrices (Jamie's method: multiply
# the matrices first, take the kernel of φγ, push it through γ')
A0 = iko.A0
_, i, ζ, ξ = iko.O0.gens()
units = [iko.I2, iko.matrix(0, 1, 1, 0), iko.matrix(1, i, 0, 1),
         iko.matrix(i, 0, 0, 1), iko.matrix(1, 0, ζ, 1)]


def subgroup_hnf(columns, N):
    """HNF of the lattice spanned by ``columns`` and N Z^4."""
    from sage.all import matrix, ZZ, identity_matrix
    M = matrix(ZZ, [list(map(ZZ, c)) for c in columns]
               + list(N * identity_matrix(ZZ, 4)))
    return M.echelon_form()[:4]


ok_rel = ok_adj = True
cases = [(2, 3), (5, 5), (1, 9), (4, 7), (6, 5)] if QUICK else [
    (1, 1), (2, 3), (5, 5), (1, 9), (4, 7), (6, 5), (3, 8), (10, 1)]
for m, n in cases:
    for u in units[:2] if QUICK else units:
        # K1 = ker γ (type (2^m, 2^m)) inside K2 = ker φγ (type 2^(m+n))
        P1, P2, Q1, Q2 = A0.symplectic_torsion_basis(2 ** (m + n))
        a, b, c = [randrange(2 ** (m + n)) for _ in range(3)]
        X, Y = P1 + a * Q1 + b * Q2, P2 + b * Q1 + c * Q2
        K1, K2 = (2 ** n * X, 2 ** n * Y), (X, Y)
        γ = u * iko.isogeny_to_matrix(K1)   # any matrix with kernel K1
        φγ = iko.isogeny_to_matrix(K2)
        φ = φγ * IKO.inverse(γ)
        λ = IKO.codomain(γ, iko.I2)
        μ = IKO.codomain(φ, λ)
        ok = (all(t in iko.O0 for t in φ.list()) and IKO.degrd(φ) == 2 ** n
              and iko.is_polarisation(λ) and iko.is_polarisation(μ))
        γ1 = iko.matrix_to_isogeny(γ)
        φ1 = iko.matrix_to_isogeny(φ, γ, γ1)
        ok &= φ1.domain() is γ1.codomain() and φ1.degrd() == 2 ** n
        ok &= all(φ1(γ1(G)) == φ1.codomain()() for G in K2)
        ok &= φ1.codomain().is_isomorphic(A0.isogeny(K2).codomain())
        ok_rel &= ok
        # the adjoint 2^(m+n) (φγ)^(-1) maps A0[2^(m+n)] onto ker φγ
        e = m + n
        adj = 2 ** e * IKO.inverse(φγ)
        Madj = iko._action_matrix(adj)
        N = 2 ** iko._torsion_basis()[0]
        basis = [2 ** (11 - e) * col for col in Madj.columns()]
        ok_adj &= (all(t in iko.O0 for t in adj.list())
                   and subgroup_hnf(basis, N) == subgroup_hnf(
                       iko._kernel_coordinates(φγ, 2).columns(), N))
check("A -> B from (φ, γ): kernel, degree, codomain", ok_rel)
check("adjoint image of A0[2^e] == kernel of φγ (Smith form)", ok_adj)

# ℓ = 3, lightly: kernels of polarised 3^n matrices
p3 = next(q for q in (8 * 9 * k - 1 for k in range(1, 1000))
          if Integer(q).is_prime() and q % 8 == 7 and (q + 1) % 27 == 0)
iko3 = IKO(Integer(p3))
_, i3, ζ3, ξ3 = iko3.O0.gens()
step3 = iko3.matrix(1 + i3, 1, -1, 1 - i3)   # γγ* = 3 I
shear3 = iko3.matrix(1, i3, 0, 1)
ok = True
# (3,3), backtracking (kernel A0[3]) and (9,9) polarised endomorphisms
for φ3, orders in [(step3, [3, 3]),
                   (step3 * iko3.matrix(0, 1, 1, 0) * step3, [3, 3, 3, 3]),
                   (step3 * shear3 * step3, [9, 9])]:
    ok &= iko3.is_polarisation(IKO.codomain(φ3, iko3.I2))
    K3 = iko3.matrix_kernel(φ3)
    ok &= [iko3.A0._order_of(R) for R in K3] == orders
    ok &= all(IKO.map_point(φ3, R) == iko3.A0() for R in K3)
check(f"ℓ = 3 kernels (p = {p3})", ok)
print(f"time {time.time() - t:.1f}s")

if not QUICK:
    t = time.time()
    big = IKO(Integer(5 * 2 ** 248 - 1))
    big._torsion_action()
    print(f"big prime precomputation {time.time() - t:.1f}s")
    t = time.time()
    run(big, [248], 1)
    print(f"big prime (2^248,2^248) round trip {time.time() - t:.1f}s")

print()
print(len(failures), "failures", failures)
