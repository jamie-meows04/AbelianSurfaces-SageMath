r"""
Randomised tests for ``cdklpt.py`` (the `\mathrm{KLPT}^2` algorithm).

Besides checking every step of Algorithm 1 of [CDKLPT2025]_, each bug of the
proof-of-concept code (https://github.com/KLPT2/KLPT2) gets a regression
check, labelled ``[Bn]``.

Usage::

    sage tests/test_klpt2.py [quick]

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

from sage.all import ZZ, gcd, next_prime, set_random_seed

from klpt2.cdklpt import KLPT2
from klpt2.iko import IKO, _cornacchia_prime, _two_squares

QUICK = 'quick' in sys.argv
FAILURES = []

# The prime of the proof-of-concept code, and a larger one.
P45 = ZZ(3 * 2 ** 43 - 1)
P127 = ZZ(2 ** 127 - 1)


def check(name, ok, detail=''):
    """Record and print the result of one check."""
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)
    if not ok:
        FAILURES.append(name)


def integral(K, M):
    """Return whether all entries of the matrix ``M`` lie in `O_0`."""
    return all(x in K.O0 for x in M.list())


def random_O0(K, size):
    """Return a random element of `O_0` with coordinates in [-size, size]."""
    return K.from_coordinates([ZZ.random_element(-size, size + 1)
                               for _ in range(4)])


def random_coprime_pair(K, size):
    """Return random non-zero `a, c \\in O_0` with coprime norms."""
    while True:
        a, c = random_O0(K, size), random_O0(K, size)
        if a and c and gcd(ZZ(a.reduced_norm()), ZZ(c.reduced_norm())) == 1:
            return a, c


def test_number_theory():
    for bits in (20, 64, 200):
        ok = True
        for _ in range(20):
            q = next_prime(ZZ.random_element(2 ** bits))
            xy = _cornacchia_prime(q)
            ok &= (xy is None) == (q % 4 == 3)
            ok &= xy is None or xy[0] ** 2 + xy[1] ** 2 == q
        check(f"Cornacchia on {bits}-bit primes", ok)
    ok = True
    for _ in range(200):
        n = ZZ.random_element(1, 2 ** 40)
        xy = _two_squares(n)
        truth = all(e % 2 == 0 for q, e in n.factor() if q % 4 == 3)
        rest = n.factor(limit=2 ** 12)[-1][0]
        easy = rest <= 2 ** 12 or rest.is_prime()
        ok &= (xy is not None) == (truth and easy)
        ok &= xy is None or xy[0] ** 2 + xy[1] ** 2 == n
    check("two squares agrees with factorisation on easy n", ok)


def test_matrix_helpers(K):
    iko = K.iko
    ok_adj = ok_inv = ok_norm = True
    for _ in range(20):
        φ = iko.matrix(*[random_O0(K, 5) for _ in range(4)])
        N = K.reduced_norm(φ)
        if N == 0:
            continue
        adj = K.adjugate(φ)
        ok_adj &= integral(K, adj) and adj * φ == N * iko.I2   # Lemma 2.12
        ok_inv &= adj == N * IKO.inverse(φ)     # same as the PoC's MatInverse
        ok_norm &= N == IKO.deg(φ)              # Lemma 2.9
    check("adjugate is integral and inverts", ok_adj)
    check("adjugate equals N(φ) φ^-1 (IKO.inverse)", ok_inv)
    check("reduced norm formula equals det(φ φ*)", ok_norm)


def test_klpt(K, n):
    O0 = K.O0
    _, i, ζ, ξ = O0.gens()
    t0, ok = time.time(), True
    ideals = [O0.left_ideal([K.Hp(2), 1 + i]),          # principal, Gaussian
              O0.left_ideal([K.Hp(4), 2 * i]),          # principal, 2 O0
              O0.left_ideal([K.Hp(5), 2 + i])]          # Gaussian prime
    for _ in range(n):
        N = ZZ.random_element(2, 10 ** 6)
        β = random_O0(K, 10 ** 4)
        I = O0.left_ideal([K.Hp(N), β])
        if I.norm() > 1:
            ideals.append(I)
    special = []
    for I in ideals:
        e = K.e_klpt
        try:
            ω = K.klpt(I, e)
        except RuntimeError:        # a special class: retry with larger e
            special.append(I)
            e += K.p.nbits() + 8
            ω = K.klpt(I, e)
        ok &= ω in I and ω.reduced_norm() == I.norm() * K.ell ** e
    check(f"[B7,B8] KLPT gives norm exactly n(I) {K.ell}^e", ok,
          f"{len(ideals)} ideals incl. principal ones, "
          f"{(time.time() - t0) / len(ideals):.3f}s each")
    # For odd 𝓁, the 𝓁-part trick of KLPT2._prime_norm_elements does not
    # help with the even norms of small ideals: about 40% of random ideals
    # need the larger e at p = 3 * 2^43 - 1 (none for 𝓁 = 2), so the count
    # is only reported for odd 𝓁.
    if K.ell == 2:
        check("KLPT needs a larger e for few ideals",
              len(special) <= len(ideals) // 5,
              f"{len(special)} of {len(ideals)}")
    else:
        print(f"INFO  KLPT needed a larger e for {len(special)} of "
              f"{len(ideals)} ideals")
    I = next(J for J in reversed(ideals) if J not in special)
    ok = all(K.klpt(I, e).reduced_norm() == I.norm() * K.ell ** e
             for e in (K.e_klpt + 1, K.e_klpt + 7))
    check("KLPT exponent can be chosen", ok)


def test_complete_matrix(K, n):
    t0, ok, ok_int = time.time(), True, True
    for m in range(n):
        # Half of the pairs are small, which is atypical for large p: KLPT
        # may then need a larger exponent (see KLPT2.klpt).
        size = 50 if m % 2 else 2 ** (K.p.nbits() // 2)
        a, c = random_coprime_pair(K, size)
        e = K.e_klpt
        try:
            φ = K.complete_matrix(a, c, e)
        except RuntimeError:
            e += K.p.nbits() + 8
            φ = K.complete_matrix(a, c, e)
        ok &= (φ[0, 0], φ[1, 0]) == (a, c)
        ok &= K.reduced_norm(φ) == K.ell ** e
        ok_int &= integral(K, φ)
    check("[B6] completed matrix has entries in O0", ok_int)
    check("[B7] completed matrix has reduced norm 𝓁^e0 (Section 3.2)", ok,
          f"{(time.time() - t0) / n:.3f}s each")


def test_decompose(K):
    _, i, ζ, ξ = K.O0.gens()
    ok = True
    for _ in range(50):
        a, c = random_coprime_pair(K, 20)
        y1, y2 = K.Hp(c.reduced_norm()), a * c.conjugate()
        o1, o2 = random_O0(K, 100), random_O0(K, 100)
        ω = y1 * o1 + y2 * o2           # has half-integer coordinates often
        x1, x2 = K._decompose(ω, y1, y2)
        ok &= x1 in K.O0 and x2 in K.O0 and y1 * x1 + y2 * x2 == ω
    check("[B6] decomposition in n(c) O0 + a cbar O0 is integral", ok)


def test_size_reduction(K):
    iko = K.iko
    ok = True
    for _ in range(50):
        s = next_prime(ZZ.random_element(10, 10 ** 6))
        r = random_O0(K, 10 ** 9)       # half-integer coordinates allowed
        t = ZZ(r.reduced_norm()) // s + ZZ.random_element(1, 10 ** 6)
        λ = iko.matrix(s, r, r.conjugate(), t)
        φ = K._size_reduction(λ)
        if φ is None:
            continue
        λ_red = IKO.CT(φ) * λ * φ
        r2, t2 = λ_red[0, 1], ZZ(λ_red[1, 1])
        ok &= λ_red[0, 0] == s and λ_red[1, 0] == r2.conjugate()
        ok &= all(abs(x) <= s // 2 + s + 1 for x in K.coordinates(r2))
        ok &= t2 % K.ell != 0 and t2 % s != 0
        ok &= KLPT2.determinant(λ_red) == KLPT2.determinant(λ)
    check("[B9] size reduction is a congruence and reduces r", ok)


def test_reduce(K, λs):
    t0, ok = time.time(), True
    for λ in λs:
        λ_red, φ = K.reduce(λ)
        ok &= λ_red == IKO.CT(φ) * λ * φ and K.is_reduced(λ_red)
        ok &= KLPT2.determinant(λ_red) == K.ell ** K.e_klpt
        ok &= integral(K, φ)
    check("[B10,B12] reduce gives an 𝓁-reduced matrix (Def. 3.11)", ok,
          f"{(time.time() - t0) / len(λs):.3f}s each")


def test_top_left(K, λs):
    t0, ok = time.time(), True
    for λ in λs:
        λ_red, _ = K.reduce(λ)
        e = K.top_exponent(λ_red)
        for e2 in (e, e + 3):
            a, c = K.top_left_power(λ_red, e2)
            ok &= KLPT2.top_left(a, c, λ_red) == K.ell ** e2
            ok &= gcd(ZZ(a.reduced_norm()), ZZ(c.reduced_norm())) == 1
            ok &= a != 0 and c != 0
    check("[B11] top left entry is exactly 𝓁^e2, coprime norms "
          "(Thm 3.12)", ok, f"{(time.time() - t0) / len(λs):.3f}s each")


def test_connecting(K, λs, label):
    t0, ok, ok_int, ok_cod, ok_exp = time.time(), True, True, True, True
    pairs = list(zip(λs, λs[1:] + λs[:1]))
    for λ, μ in pairs:
        γ, N = K.connecting_matrix(λ, μ)
        ok &= IKO.CT(γ) * μ * γ == N * λ
        ok_int &= integral(K, γ)
        ok_cod &= IKO.codomain(γ, λ) == μ
        ok_exp &= N.is_power_of(K.ell) and IKO.deg(γ) == N ** 2
    dt = (time.time() - t0) / len(pairs)
    check(f"[B1,B2] {label}: γ^* μ γ = N λ", ok,
          f"log_𝓁 N = {N.exact_log(K.ell)}, {dt:.2f}s each")
    check(f"{label}: γ has entries in O0", ok_int)
    check(f"{label}: IKO.codomain(γ, λ) == μ", ok_cod)
    check(f"{label}: N is an 𝓁-power and deg γ = N^2", ok_exp)


def test_special_polarisations(K):
    iko = K.iko
    cods = [IKO.codomain(M, iko.I2) for M in iko.matrices22]
    cods = [λ for λ in cods if iko.is_polarisation(λ)]
    check("15 principal codomains of (2,2)-isogenies from A0",
          len(cods) == 15)
    test_connecting(K, cods + [iko.I2], "(2,2)-neighbours of A0 and I2")
    λ = K.random_polarisation()
    γ, N = K.connecting_matrix(λ, λ)
    check("connecting λ to itself", IKO.CT(γ) * λ * γ == N * λ)


def test_reference_example():
    r"""
    The hard-coded input of ``FastExample()`` in ``example.sage``.

    These matrices are not principal polarisations (`\det = 2^{130}`) and not
    `\ell`-reduced, but the ``reduced=True`` path accepts them like the
    proof-of-concept's ``ChoosePolarisationPrimePower_Reduced``.
    """
    iko = IKO(P45)
    K = KLPT2(iko)
    i, j, k = iko.Hp.gens()
    r1 = -863067848249479309881 + 1137349014214088243244 * i + j - k
    r2 = -923954084130295985514 + 159836740039816258651 * i + j - 15 * k
    λ = iko.matrix(50890016657, r1, r1.conjugate(),
                   40082714730313402201920563137231)
    μ = iko.matrix(9649191169, r2, r2.conjugate(),
                   91261541728430194367609532073051)
    check("[B12] the PoC's 'reduced' matrices are not reduced (Def. 3.11)",
          not K.is_reduced(λ) and not K.is_reduced(μ)
          and K.determinant(λ) == 2 ** 130)
    γ, N = K.connecting_matrix(λ, μ, reduced=True)
    check("[B2] FastExample input connects", IKO.CT(γ) * μ * γ == N * λ,
          f"N = 2^{N.exact_log(2)} (PoC: 2^1192)")


def test_random_polarisation(K):
    ok = all(K.iko.is_polarisation(K.random_polarisation())
             for _ in range(20))
    check("[B13] random polarisations are principal polarisations", ok)


def run():
    set_random_seed(2026)
    n = 5 if QUICK else 20
    test_number_theory()
    test_reference_example()

    for p, ell in [(ZZ(6143), 2), (P45, 2), (P45, 3), (P127, 2)]:
        if QUICK and p == P127:
            continue
        print(f"\n--- p = {p} ({p.nbits()} bits), 𝓁 = {ell} ---")
        K = KLPT2(IKO(p), ell=ell)
        λs = [K.random_polarisation() for _ in range(n // 2 + 2)]
        test_matrix_helpers(K)
        test_random_polarisation(K)
        test_decompose(K)
        test_klpt(K, n)
        test_complete_matrix(K, n)
        test_size_reduction(K)
        test_reduce(K, λs)
        test_top_left(K, λs)
        test_connecting(K, λs, "random polarisations")
        if ell == 2:
            test_special_polarisations(K)

    print()
    if FAILURES:
        print(f"{len(FAILURES)} FAILURES: {FAILURES}")
        sys.exit(1)
    print("ALL PASSED")


if __name__ == '__main__':
    run()
