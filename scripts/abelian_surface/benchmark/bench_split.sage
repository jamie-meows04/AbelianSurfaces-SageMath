r"""
Benchmark the splitting (2,2)-isogeny: ``FromJacToProd`` (old, from
``richelot_aux.py``) against ``HyperellipticJacobian_g2_generic.split22`` (new).

Usage, from any directory::

    sage bench_split.sage [SCRIPTS_DIR]

where ``SCRIPTS_DIR`` is the folder that contains the packages
``abelian_surface``, ``klpt2``, ... (only needed if the package is not
installed with ``pip install -e``).

For each prime p and each kind of curve, it builds ``N_CURVES`` split
Jacobians over GF(p^2) and times

- construction: computing the codomain and the map;
- evaluation: mapping ``N_POINTS`` random divisor classes (deg u = 2).

Both implementations get exactly the same inputs. The old code is only fed
inputs it can handle (rational homography, deg u = 2, no division by zero);
the new code handles all inputs, but it is timed on the same ones.

Two kinds of curves are used:

- ``type-1``: y^2 = Ex(x^2 - Ax + 1)(x^2 - Bx + 1) with the standard kernel
  <[x], [x^2 - Ax + 1]> (as in a (2^n,2^n)-chain that splits at its last
  step);
- ``generic``: y^2 = G1 G2 G3 of degree 6 with G3 = r G1 + s G2, kernel
  <[G1], [G2]>.

At the end it prints the rows of the LaTeX table in the progress report.
"""
import os
import sys
import time

from sage.all import (GF, PolynomialRing, ZZ, set_random_seed, randrange,
                      Matrix)

if len(sys.argv) > 1:
    sys.path.insert(0, os.path.abspath(sys.argv[1]))

from abelian_surface.abelian_surface import HyperellipticJacobian_g2_generic
from abelian_surface.third_party.richelot_aux import FromJacToProd

N_CURVES = 10
N_POINTS = 50
PRIMES = [("2^{31}-1", 2**31 - 1),
          ("2^{127}-1", 2**127 - 1),
          ("5\\cdot 2^{248}-1", 5 * 2**248 - 1)]


def field(p):
    # p = 3 mod 4 for all primes above, so x^2 + 1 is irreducible
    F = GF((p, 2), modulus=[1, 0, 1], names="i")
    return F, PolynomialRing(F, "x").gen()


def type_1_inputs(F, x):
    """Yield (J, (G1, G2, G3)) for split type-1 curves."""
    while True:
        A, B, E = F.random_element(), F.random_element(), F.random_element()
        f = E * x * (x**2 - A * x + 1) * (x**2 - B * x + 1)
        if not E or not f.is_squarefree():
            continue
        J = HyperellipticJacobian_g2_generic(f, type_1_inv=(A, B, 1, E))
        yield J, (x, x**2 - A * x + 1, E * (x**2 - B * x + 1))


def generic_inputs(F, x):
    """Yield (J, (G1, G2, G3)) for split degree-6 curves whose homography is
    rational (so that FromJacToProd works)."""
    while True:
        G1 = x**2 + F.random_element() * x + F.random_element()
        G2 = x**2 + F.random_element() * x + F.random_element()
        G3 = F.random_element() * G1 + F.random_element() * G2
        f = G1 * G2 * G3
        if f.degree() != 6 or not f.is_squarefree():
            continue
        # FromJacToProd needs the roots of X^2 - vX + wd/2 to be rational
        M = Matrix(F, [G.padded_list(3) for G in (G1, G2, G3)])
        u, v, w = M.right_kernel().gen()
        if not u or not (v * v - u * w).is_square():
            continue
        yield HyperellipticJacobian_g2_generic(f), (G1, G2, G3)


def random_points(J, n):
    """n random divisor classes with deg u = 2."""
    pts = []
    while len(pts) < n:
        D = J.random_element()
        if D.uv()[0].degree() == 2:
            pts.append(D)
    return pts


def bench(inputs, n_curves, n_points):
    t_old_c = t_new_c = t_old_e = t_new_e = 0
    skipped = 0
    done = 0
    for J, (G1, G2, G3) in inputs:
        if done == n_curves:
            break
        pts = random_points(J, n_points)
        uvs = [D.uv() for D in pts]

        t = time.perf_counter()
        old, (E1, E2) = FromJacToProd(G1, G2, G3)
        t_old_c += time.perf_counter() - t

        t = time.perf_counter()
        φ = J.split22((G1, G2))
        t_new_c += time.perf_counter() - t

        # old code: skip inputs on which it divides by zero
        old_imgs = []
        t = time.perf_counter()
        for uv in uvs:
            try:
                old_imgs.append(old(uv))
            except (ZeroDivisionError, ValueError, ArithmeticError):
                old_imgs.append(None)
        t_old_e += time.perf_counter() - t
        skipped += old_imgs.count(None)

        t = time.perf_counter()
        new_imgs = [φ(D) for D in pts]
        t_new_e += time.perf_counter() - t

        # sanity check: same codomain up to isomorphism, and images agree
        # whenever both codomains are literally equal
        C1, C2 = φ.codomain().cartesian_factors()
        assert {E1.j_invariant(), E2.j_invariant()} == \
            {C1.j_invariant(), C2.j_invariant()}
        if (E1, E2) == (C1, C2):
            for a, b in zip(old_imgs, new_imgs):
                if a is not None:
                    assert tuple(a) == tuple(b), (a, b)
        done += 1
    n = n_curves
    m = n_curves * n_points
    return (t_old_c / n, t_new_c / n, t_old_e / m, t_new_e / m, skipped)


def fmt(t):
    return f"{t * 1000:.2f}"


set_random_seed(2026)
# warm-up (caches, lazy imports), not timed
F, x = field(ZZ(PRIMES[0][1]))
bench(type_1_inputs(F, x), 1, 2)
bench(generic_inputs(F, x), 1, 2)

rows = []
for name, p in PRIMES:
    F, x = field(ZZ(p))
    for kind, gen in (("type-1", type_1_inputs), ("generic", generic_inputs)):
        oc, nc, oe, ne, sk = bench(gen(F, x), N_CURVES, N_POINTS)
        print(f"p = {name:>16} {kind:>8}: construction {fmt(oc)} -> "
              f"{fmt(nc)} ms ({oc / nc:.1f}x), evaluation {fmt(oe)} -> "
              f"{fmt(ne)} ms ({oe / ne:.1f}x); old code failed on {sk} "
              "inputs", flush=True)
        rows.append(f"${name}$ & {kind} & {fmt(oc)} & {fmt(nc)} & "
                    f"{fmt(oe)} & {fmt(ne)} \\\\")

print("\nLaTeX rows (times in ms):")
print("\n".join(rows))
