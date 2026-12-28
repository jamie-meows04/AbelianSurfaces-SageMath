"""KLPT² between surfaces that are close in the (2,2)-graph.

For a large p, build mu = codomain of a random (2^d, 2^d)-walk from
(A0, I) and run KLPT2.connecting_matrix(I, mu); also between two walks
from A0 ("siblings", distance <= 2d). Compare log2 N with the trivial
connection of degree 2^d (resp. 2^(2d)).

Usage::

    sage g2sqisign/research/near/near.py [p]

- ``p``: prime for ``IKO`` (default 5·2²⁴⁸ − 1).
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
from sage.all import ZZ, set_random_seed, randint
from klpt2.cdklpt import KLPT2
from klpt2.iko import IKO

p = ZZ(sys.argv[1]) if len(sys.argv) > 1 else 5 * ZZ(2)**248 - 1
iko = IKO(p)
K = KLPT2(iko)
A0 = iko.A0
I2 = iko.I2
print(f"log2 p = {float(p.log(2)):.1f}, e_klpt = {K.e_klpt}", flush=True)


def walk(d):
    P1, P2, Q1, Q2 = A0.symplectic_torsion_basis(2**d)
    a, b, c = (randint(0, 2**d - 1) for _ in range(3))
    γ = iko.isogeny_to_matrix((P1 + a * Q1 + b * Q2, P2 + b * Q1 + c * Q2))
    return γ, IKO.codomain(γ, I2)


def size(μ):
    μ = iko.reduce_polarisation(μ)[0]
    return max(float(ZZ(x.reduced_norm()).log(2)) / 2 if x else 0
               for x in (μ[0, 0], μ[1, 1]))


def run(λ, μ, label):
    t = time.time()
    try:
        γ, N = K.connecting_matrix(λ, μ)
    except RuntimeError as err:
        print(f"  {label}: KLPT2 failed: {err} ({time.time() - t:.1f}s)",
              flush=True)
        return None
    assert IKO.CT(γ) * μ * γ == N * λ
    print(f"  {label}: log2 N = {N.exact_log(2)} "
          f"({time.time() - t:.1f}s)", flush=True)
    return N.exact_log(2)


if __name__ == '__main__':
    set_random_seed(0)
    for d in [1, 4, 16, 64, 200]:
        γ, μ = walk(d)
        print(f"d = {d}: log2 s,t of mu ~ {size(μ):.1f}", flush=True)
        run(I2, μ, f"A0 -> walk_d (trivial 2^{d})")
        γ2, μ2 = walk(d)
        run(μ, μ2, f"sibling walks (trivial 2^{2 * d})")
    λ, μ = K.random_polarisation(), K.random_polarisation()
    print("random pair:", flush=True)
    run(λ, μ, "random")
