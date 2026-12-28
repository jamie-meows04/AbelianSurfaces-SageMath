r"""
Compare the Mumford `(3,3)`-isogenies of ``abelian_surface.py`` with
Kummer and theta formulae from the literature.

Methods, all run in SageMath on the same field `\mathbb{F}_{p^2} =
\mathbb{F}_p(i)`, `i^2 = -1`:

- ``Mumford``: this library (:meth:`HyperellipticJacobian_g2_generic.
  jacobian33`, :meth:`EllipticProduct.gluing33`,
  :meth:`HyperellipticJacobian_g2_generic.split33`);
- ``DK23 Kummer``: Decru–Kunzweiler (Africacrypt 2023) on Cassels–Flynn
  Kummer surfaces, ported from Magma (``dk_kummer33.py``), with the
  normal form found by Gröbner bases as in the Magma code
  (``groebner``) or by our closed form (``closed form``);
- ``CCS fast Kummer``: Corte-Real Santos–Costello–Smith (ANTS 2024) on fast
  Kummer surfaces, their Sage code with native field arithmetic
  (``ccs/``, ``ccs_convert.py``);
- ``DK26 level-3 theta``: Decru–Kunzweiler (arXiv 2601.05922) on abelian
  surfaces in Hesse form, their Sage package (``level3/``).

The Jacobian kernels are the same for ``Mumford``, ``DK23`` and ``CCS``: a
Jacobian three random `(3,3)`-steps away from `y^2 = x^6 + 1`, and kernels
whose generators have `\deg u = 2`. The level-3 formulae start from a
product `E_1 \times E_2` in Hesse form (`E_1: y^2 = x^3 + x`, `E_2` at the
end of a random `2`-isogeny walk) and need `9`-torsion points above the
kernel, so they run along `(3^3, 3^3)`-chains on `E_1 \times E_2`: the first
step is a gluing, the next two are generic. Splitting is the second step of a
`(9,9)`-isogeny `E_1 \times E_2 \to E_2 \times E_1` from a `5`-isogeny
(Kani's lemma, as in the package README). ``Mumford`` gluing uses the same
`E_1 \times E_2`, and its splittings are along the duals of its gluings.

Times are in milliseconds:

- setup: data read off the kernel (``Mumford``: ``_kernel33_data``;
  ``DK23``: cubics and normal form; ``CCS``: tripling constants);
- codomain: the rest of the construction;
- eval: one image (``DK23`` and ``CCS``: Kummer point to Kummer point;
  ``DK26``: in `\mathbb{P}^8`, with the package's on-surface check and,
  in brackets, the bare cubing, Fourier transform and scaling);
- lift: ``DK23`` only, the square root that turns the Kummer image back
  into a Mumford divisor.

Primes are the smallest `p \equiv -1 \bmod 1620` of each bit length, so
that `27 \mid p + 1` (for level-3 chains) and `5 \mid p + 1` (for the
splitting example). Primality proofs are off.

Usage::

    sage abelian_surface/benchmark/compare33/bench_compare33.py [bits ...]
        [--reps=5] [--points=10] [--groebner-reps=1]

- ``bits``: bit lengths of `p` (default 11, 64, 128, 256 and 512)
- ``--reps``: kernels (or chains) per method and kind (default 5)
- ``--points``: points evaluated per isogeny (default 10)
- ``--groebner-reps``: kernels timed with the Gröbner-basis normal form
  (default 1; each costs about a second)

.. NOTE::

    ``dk_kummer33.py`` ports the Magma file ``33_hash_BFT.m`` of
    https://github.com/KULeuven-COSIC/3_3_isogenies (T. Decru and
    S. Kunzweiler). That repository has no licence, so the port is kept out
    of version control and is not distributed with this library. The
    ``DK23 Kummer`` rows run only where a local copy of the port is present;
    without it they are skipped.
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

from sage.all import (GF, ZZ, EllipticCurve, discrete_log, next_prime,
                      polygen, proof, set_random_seed)

from abelian_surface.abelian_surface import (
    EllipticProduct, HyperellipticJacobian_g2_generic)

import ccs.isogeny33 as ccs_isogeny
from ccs.kummer_arithmetic import TripleConstantsFromThetas
from ccs_convert import FastKummer
try:
    # Not distributed: see the note in the module docstring.
    from dk_kummer33 import (DKIsogeny33, kummer_to_mumford,
                             mumford_to_kummer)
    HAVE_DK23 = True
except ImportError:
    HAVE_DK23 = False
from level3.hessian_arithmetic_dim1 import EllipticCurveHessianForm
from level3.hessian_arithmetic_dim2 import AbelianSurfaceHessianForm


def benchmark_prime(bits):
    r"""
    Return the smallest prime `p \equiv -1 \bmod 1620` with ``bits`` bits.
    """
    p = next_prime(ZZ(2) ** (bits - 1))
    while p % 1620 != 1619:
        p = next_prime(p)
    return p


def ms(t):
    """Return the time since ``t`` in milliseconds."""
    return (time.perf_counter() - t) * 1000


def mean_ms(f, args):
    """Return the mean running time of ``f`` over ``args``, in milliseconds."""
    t = time.perf_counter()
    for a in args:
        f(a)
    return ms(t) / len(args)


def multiplication_us(F, n=20000):
    r"""Return the time of one multiplication in ``F``, in microseconds."""
    xs = [F.random_element() for _ in range(100)]
    t = time.perf_counter()
    for k in range(n):
        xs[k % 100] * xs[(k + 1) % 100]
    return ms(t) * 1000 / n


def random_jacobian(F, steps=3):
    r"""
    Return a Jacobian ``steps`` random `(3,3)`-isogenies away from `y^2 =
    x^6 + 1`, with its Frobenius polynomial cached.
    """
    p = F.characteristic()
    x = polygen(F)
    J = HyperellipticJacobian_g2_generic(x ** 6 + 1)
    χ = (polygen(ZZ) + p) ** 4
    J.frobenius_polynomial.set_cache(χ)
    for _ in range(steps):
        Ks = J.max_iso_33_subgroup_gens()
        while True:
            C = J.isogeny33(Ks[ZZ.random_element(len(Ks))]).codomain()
            if isinstance(C, HyperellipticJacobian_g2_generic):
                break
        J = C
        J.frobenius_polynomial.set_cache(χ)
    return J


class Table:
    """Rows of the result table, averaged over repetitions."""

    def __init__(self):
        self.rows = {}

    def add(self, method, kind, bits, **cols):
        """Record one repetition."""
        row = self.rows.setdefault((method, kind, bits), {'n': 0})
        row['n'] += 1
        for k, v in cols.items():
            row[k] = row.get(k, 0.0) + v

    def print_rows(self, bits):
        """Print the rows for one bit length as Markdown."""
        def cell(row, k, fmt):
            return fmt.format(row[k] / row['n']) if k in row else '–'
        for (method, kind, b), row in self.rows.items():
            if b != bits:
                continue
            ev = cell(row, 'eval', '{:.3f}')
            if 'eval_core' in row:
                ev += ' (' + cell(row, 'eval_core', '{:.3f}') + ')'
            print(f"| {method} | {kind} | {b} | {cell(row, 'setup', '{:.2f}')}"
                  f" | {cell(row, 'codomain', '{:.2f}')} | {ev} "
                  f"| {cell(row, 'lift', '{:.3f}')} | {row['n']} |",
                  flush=True)


def bench_jacobian(J, table, bits, reps, n_points, groebner_reps):
    """Time ``Mumford``, ``DK23`` and ``CCS`` on the same Jacobian kernels."""
    f = J.curve().hyperelliptic_polynomials()[0]
    Ks = [K for K in J.max_iso_33_subgroup_gens()
          if all(T[0].degree() == 2 for T in K)]
    points = [J.random_element() for _ in range(n_points)]
    if HAVE_DK23:
        kummer_points = [mumford_to_kummer(f, P[0], P[1]) for P in points]
    FK = FastKummer(f)
    fast_points = [FK.jacobian_to_kummer(P[0], P[1]) for P in points]
    done = {'Mumford': 0, 'CCS': 0}
    if HAVE_DK23:
        done.update({'DK23': 0, 'DK23 groebner': 0})
    for K in Ks:
        if min(done.values()) >= min(reps, groebner_reps) \
                and done['Mumford'] >= reps:
            break
        if done['Mumford'] < reps:
            t = time.perf_counter()
            data = J._kernel33_data(K)
            t_setup = ms(t)
            t = time.perf_counter()
            φ = J.jacobian33(K, data, J._u_from_section33(data))
            t_cod = ms(t)
            table.add('Mumford', 'Jacobian', bits, setup=t_setup,
                      codomain=t_cod, eval=mean_ms(φ, points))
            done['Mumford'] += 1
        T1, T2 = [(T[0], T[1]) for T in K]
        if HAVE_DK23 and done['DK23'] < reps:
            ψ = DKIsogeny33(f, T1, T2, 'closed_form')
            try:
                t = time.perf_counter()
                ψ.setup()
                t_setup = ms(t)
                t = time.perf_counter()
                ψ.codomain()
                t_cod = ms(t)
            except (ValueError, ZeroDivisionError):
                pass
            else:
                images = [ψ(ξ) for ξ in kummer_points]
                g = ψ.f_codomain
                table.add('DK23 Kummer', 'Jacobian (closed form)', bits,
                          setup=t_setup, codomain=t_cod,
                          eval=mean_ms(ψ, kummer_points),
                          lift=mean_ms(lambda ξ: kummer_to_mumford(g, ξ),
                                       images))
                done['DK23'] += 1
        if HAVE_DK23 and done['DK23 groebner'] < groebner_reps:
            ψ = DKIsogeny33(f, T1, T2, 'groebner')
            try:
                t = time.perf_counter()
                ψ.setup()
                t_setup = ms(t)
                t = time.perf_counter()
                ψ.codomain()
                t_cod = ms(t)
            except (ValueError, ZeroDivisionError):
                pass
            else:
                table.add('DK23 Kummer', 'Jacobian (Gröbner)', bits,
                          setup=t_setup, codomain=t_cod,
                          eval=mean_ms(ψ, kummer_points))
                done['DK23 groebner'] += 1
        if done['CCS'] < reps:
            R, S = [FK.jacobian_to_kummer(*T) for T in (T1, T2)]
            t = time.perf_counter()
            TC = TripleConstantsFromThetas(FK.K[1])
            t_setup = ms(t)
            t = time.perf_counter()
            ccs_isogeny.Isogeny33ImageAndPoints(R, S, TC, [])
            t_cod = ms(t)
            captured = []
            original = ccs_isogeny.Isogeny33Evaluate

            def capture(P, coeffs):
                captured.append(coeffs)
                return original(P, coeffs)
            ccs_isogeny.Isogeny33Evaluate = capture
            try:
                ccs_isogeny.Isogeny33ImageAndPoints(R, S, TC, [[R, S]])
            finally:
                ccs_isogeny.Isogeny33Evaluate = original
            coeffs = captured[0]
            table.add('CCS fast Kummer', 'Jacobian', bits, setup=t_setup,
                      codomain=t_cod,
                      eval=mean_ms(lambda P: original(P, coeffs),
                                   fast_points))
            done['CCS'] += 1


def product_curves(F, steps=10):
    r"""
    Return `E_1: y^2 = x^3 + x` and a curve `E_2` at the end of a random
    walk of ``steps`` `2`-isogenies from `E_1`.
    """
    p = F.characteristic()
    E1 = EllipticCurve(F, [1, 0])
    E1.set_order((p + 1) ** 2)
    E2 = E1
    for _ in range(steps):
        T = [P for P in E2(0).division_points(2) if not P.is_zero()]
        E2 = E2.isogeny(T[ZZ.random_element(len(T))]).codomain()
        E2 = E2.short_weierstrass_model()
    E2.set_order((p + 1) ** 2)
    return E1, E2


def retry(f, *args, tries=5):
    """Call ``f(*args)`` until it raises no ``AssertionError``."""
    for _ in range(tries - 1):
        try:
            return f(*args)
        except (AssertionError, ValueError, ZeroDivisionError):
            pass
    return f(*args)


def bench_products(E1, E2, table, bits, reps, n_points):
    """Time ``Mumford`` gluings and the splittings along their duals."""
    A = EllipticProduct(E1, E2)
    A.frobenius_polynomial()
    gluings = [K for K in A.max_iso_33_subgroup_gens()
               if A._classify_kernel33(K)[0] == 'gluing'][:reps]
    points = [A.random_element() for _ in range(n_points)]
    for K in gluings:
        t = time.perf_counter()
        data = A._classify_kernel33(K)
        t_setup = ms(t)
        t = time.perf_counter()
        φ = A.gluing33(K, data)
        t_cod = ms(t)
        table.add('Mumford', 'gluing', bits, setup=t_setup, codomain=t_cod,
                  eval=mean_ms(φ, points))
        C = φ.codomain()
        Kd = φ.dual().kernel_gens()
        C_points = [C.random_element() for _ in range(n_points)]
        t = time.perf_counter()
        data = C._kernel33_data(Kd)
        t_setup = ms(t)
        t = time.perf_counter()
        ψ = C.split33(Kd, data)
        t_cod = ms(t)
        table.add('Mumford', 'splitting', bits, setup=t_setup,
                  codomain=t_cod, eval=mean_ms(ψ, C_points))


def level3_basis(E1, E2, k, ω):
    r"""
    Return a symplectic basis `(P_1, P_2, Q_1, Q_2)` of `(E_1 \times
    E_2)[3^k]` as ``create_basis`` of the level-3 package does.

    The package takes the discrete logarithm in the whole of
    `\mathbb{F}_{p^2}^*`, which needs the factorisation of `p^2 - 1` and
    stalls at `512` bits; here it is taken in the subgroup of order `3^k`.
    Untimed set-up.
    """
    P1, Q1 = E1.torsion_basis(3 ** k)
    if (3 ** (k - 1) * P1).weil_pairing(3 ** (k - 1) * Q1, 3) != ω ** 2:
        Q1 = 2 * Q1
    a1 = P1.weil_pairing(Q1, 3 ** k)
    P2, Q2 = E2.torsion_basis(3 ** k)
    a2 = P2.weil_pairing(Q2, 3 ** k)
    Q2 = discrete_log(a1, a2, ord=3 ** k, operation='*') * Q2
    assert P2.weil_pairing(Q2, 3 ** k) == a1
    return P1, P2, Q1, Q2


def level3_kernel(basis, k, scalars):
    r"""
    Return the kernel generators and the `9`-torsion points above them in
    Hesse form, as ``translate_to_Hessian`` of the level-3 package does.

    The package's Hesse curves pick a point of order greater than `3` by
    computing orders of random points, which factors `p + 1` and stalls at
    `512` bits; here `P_1` and `P_2` are passed as that point. Untimed
    set-up.
    """
    P1, P2, Q1, Q2 = basis
    E1, E2 = P1.curve(), P2.curve()
    m = 3 ** (k - 1)
    ω = (m * P1).weil_pairing(m * Q1, 3) ** 2
    H1 = EllipticCurveHessianForm(E1, basis=[m * P1, m * Q1], P=P1)
    H2 = EllipticCurveHessianForm(E2, basis=[m * P2, m * Q2], P=P2)
    A0 = AbelianSurfaceHessianForm([H2, H1], omega=ω ** 2)
    a, b, c = scalars
    gens = [(b * Q2, P1 + a * Q1), (P2 + c * Q2, b * Q1)]
    R, S = [A0([H2.map_point(T2), H1.map_point(T1)]) for T2, T1 in gens]
    n = 3 ** (k - 2)
    R9, S9 = [A0([H2.map_point(n * T2), H1.map_point(n * T1)])
              for T2, T1 in gens]
    return (R, S), (R9, S9)


def _level3_step(A, P9, Q9, Xs, auxP=None):
    r"""
    Time one step of ``compute_isogeny_chain``: Fourier transform, negation
    and the canonical isogeny with kernel `3 \langle P_9, Q_9\rangle`.

    Return the maps, the codomain time, the time of the scalars alone, the
    mean evaluation time of the points ``Xs`` through the step (as
    implemented, and the bare arithmetic) and their images.
    """
    t = time.perf_counter()
    dft = A.DFT()
    neg = dft.codomain().negation()
    B = neg.codomain()
    P9b, Q9b = neg(dft(P9)), neg(dft(Q9))
    if auxP is not None:
        auxP = neg(dft(auxP))
    φ = B.canonical_isogeny(P9b, Q9b, auxP=auxP)
    t_cod = ms(t)
    t = time.perf_counter()
    φ._find_scalars(P9b, Q9b)
    t_scalars = ms(t)
    t = time.perf_counter()
    Ys = [φ(neg(dft(X))) for X in Xs]
    t_eval = ms(t) / len(Xs)
    t = time.perf_counter()
    for X in Xs:
        Z = X._DFT()
        x0, x1, x2, x3, x4, x5, x6, x7, x8 = Z._coords
        Z = Z._parent([x0, x2, x1, x6, x8, x7, x3, x5, x4], check=False)
        Z._cubing()._DFT()._scale(φ._scalars)
    t_core = ms(t) / len(Xs)
    return (dft, neg, φ), t_cod, t_scalars, t_eval, t_core, Ys


def _push(maps, P):
    """Return the image of ``P`` under the list of maps."""
    for m in maps:
        P = m(P)
    return P


def bench_level3_chain(E1, E2, table, bits, n_points):
    r"""
    Time a `(27,27)`-chain on `E_1 \times E_2` with the level-3 formulae:
    step 1 is a gluing, steps 2 and 3 are generic.
    """
    k = 4
    x = polygen(E1.base_field())
    ω = (x ** 2 + x + 1).roots(multiplicities=False)[0]
    P1, P2, Q1, Q2 = level3_basis(E1, E2, k, ω)
    a = ZZ.random_element(3 ** (k - 1))
    b = 1 + 3 * ZZ.random_element(3 ** (k - 2))
    c = ZZ.random_element(3 ** (k - 1))
    (R, S), (R9, S9) = level3_kernel((P1, P2, Q1, Q2), k, (a, b, c))
    A0 = R._parent
    H2, H1 = A0._ellitpic_curves
    Xs = [A0([H2.map_point(E2.random_element()),
              H1.map_point(E1.random_element())]) for _ in range(n_points)]
    trafo = A0.symplectic_transformation(a, b, c)
    R, S, R9, S9 = [trafo(T) for T in (R, S, R9, S9)]
    Xs = [trafo(X) for X in Xs]
    A = trafo.codomain()
    n = k - 1
    for step in range(n):
        maps, t_cod, t_sc, t_ev, t_core, Xs = _level3_step(A, R9, S9, Xs)
        kind = 'gluing' if step == 0 else 'Jacobian'
        table.add('DK26 level-3 theta', kind, bits, setup=t_sc,
                  codomain=t_cod - t_sc, eval=t_ev, eval_core=t_core)
        if step < n - 1:
            dft, neg, φ = maps
            R, S = neg(dft(R)), neg(dft(S))
            R9, S9 = R, S
            for _ in range(n - step - 2):
                R9, S9 = R9.triple(), S9.triple()
            R9, S9, R, S = φ(R9), φ(S9), φ(R), φ(S)
            A = φ.codomain()


def bench_level3_splitting(E1, table, bits, n_points):
    r"""
    Time the splitting step of the `(9,9)`-isogeny `E_1 \times E_2 \to E_2
    \times E_1` built from a `5`-isogeny `E_1 \to E_2`.
    """
    p = E1.base_field().characteristic()
    P5 = ZZ((p + 1) // 5) * E1.random_element()
    while P5.is_zero():
        P5 = ZZ((p + 1) // 5) * E1.random_element()
    φ5 = E1.isogeny(P5)
    E2 = φ5.codomain()
    E2.set_order((p + 1) ** 2)
    P27, Q27 = E1.torsion_basis(27)
    P1, Q1 = 2 * P27, 2 * Q27
    P2, Q2 = φ5(Q27), φ5(P27)
    H1 = EllipticCurveHessianForm(E1, basis=[9 * P1, 9 * Q1], P=P1)
    H2 = EllipticCurveHessianForm(E2, basis=[9 * P2, 9 * Q2], P=P2)
    ω = (9 * P1).weil_pairing(9 * Q1, 3)
    A0 = AbelianSurfaceHessianForm([H2, H1], omega=ω)
    R = A0([H2.map_point(Q2), H1.map_point(P1)])
    S = A0([H2.map_point(P2), H1.map_point(Q1)])
    R9 = A0([H2.map_point(3 * Q2), H1.map_point(3 * P1)])
    S9 = A0([H2.map_point(3 * P2), H1.map_point(3 * Q1)])
    aux = A0([H2.map_point(E2.random_element()),
              H1.map_point(E1.random_element())])
    Xs = [A0([H2.map_point(E2.random_element()),
              H1.map_point(E1.random_element())]) for _ in range(n_points)]
    trafo = A0.symplectic_transformation(0, 1, 0)
    R, S, R9, S9, aux = [trafo(T) for T in (R, S, R9, S9, aux)]
    Xs = [trafo(X) for X in Xs]
    A = trafo.codomain()
    # step 1: gluing
    maps, _, _, _, _, Xs = _level3_step(A, R9, S9, Xs)
    aux = _push(maps, aux)
    R9, S9 = _push(maps, R), _push(maps, S)
    A = maps[2].codomain()
    # step 2: splitting, with the auxiliary point
    maps, t_cod, t_sc, t_ev, t_core, _ = _level3_step(A, R9, S9, Xs,
                                                      auxP=aux)
    if not maps[2].codomain().is_reducible():
        raise ValueError("the level-3 splitting example did not split")
    table.add('DK26 level-3 theta', 'splitting', bits, setup=t_sc,
              codomain=t_cod - t_sc, eval=t_ev, eval_core=t_core)


def main(args):
    opts = dict(a[2:].split('=') for a in args
                if a.startswith('--') and '=' in a)
    bits_list = [int(a) for a in args if not a.startswith('--')] or [
        11, 64, 128, 256, 512]
    reps = int(opts.get('reps', 5))
    n_points = int(opts.get('points', 10))
    groebner_reps = int(opts.get('groebner-reps', 1))
    proof.arithmetic(False)
    set_random_seed(2026)
    table = Table()
    print("| method | kind | p (bits) | setup (ms) | codomain (ms) "
          "| eval (ms/point) | lift (ms/point) | reps |")
    print("|---|---|---|---|---|---|---|---|")
    mults = {}
    for bits in bits_list:
        p = benchmark_prime(bits)
        F = GF((p, 2), 'i', modulus=polygen(GF(p)) ** 2 + 1)
        mults[bits] = multiplication_us(F)
        J = random_jacobian(F)
        bench_jacobian(J, table, bits, reps, n_points, groebner_reps)
        E1, E2 = product_curves(F)
        bench_products(E1, E2, table, bits, reps, n_points)
        for _ in range(reps):
            retry(bench_level3_chain, E1, E2, table, bits, n_points)
            retry(bench_level3_splitting, E2, table, bits, n_points)
        table.print_rows(bits)
    print()
    print("| p (bits) | one multiplication in F_{p^2} (µs) |")
    print("|---|---|")
    for bits, t in mults.items():
        print(f"| {bits} | {t:.3f} |")


if __name__ == '__main__':
    main(sys.argv[1:])
