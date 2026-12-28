"""How many responses does the product leak of report §2b need?

leak3.py builds the loop E_1 -> E_2 -> E_3 -> E_1 from three responses.  This
script asks whether fewer suffice, by collecting several products per chain and
then testing every triple of products, labelled by the chain it came from:

- (A, A, A): three products on ONE chain, so one response;
- (A, A, B) and (A, B, B): two responses;
- a two-response four-cycle E_1 -> E_2 -> E_1' -> E_2' -> E_1, with the
  complementary factors, is tested by leak2.py and is always scalar.

Usage::

    sage g2sqisign/research/short_connections/leak_multi.py p [chains] [perchain] [minstep] [seed]

- ``p``: prime for ``IKO``.
- ``chains``: how many responses to build (default 2).
- ``perchain``: how many products to keep from each chain (default 2).
- ``minstep``: ignore products before this step (default 100).
- ``seed``: random seed (default 7).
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
from itertools import permutations
from leak2 import beta, factors, scalar
from leak3 import *


def collect(iko, K, λ, chains, perchain, minstep, maxtries=12):
    """Products found inside ``chains`` KLPT² chains out of λ.

    Each entry is ``(chain, step, S, pol, (x, x'))``.  Used by :func:`main`.
    """
    out = []
    tried = 0
    chain = 0
    while chain < chains and tried < maxtries:
        tried += 1
        μ = K.random_polarisation()
        γ, N = K.connecting_matrix(λ, μ)
        steps = iko.factor_matrix22(γ, λ)
        S, pol = iko.I2, λ
        found = []
        for n_, st in enumerate(steps, 1):
            S, pol = st * S, IKO.codomain(st, pol)
            if n_ < minstep or n_ >= len(steps) or len(found) >= perchain:
                continue
            if found and n_ - found[-1][1] < 20:      # space them along the chain
                continue
            if not is_product(iko, pol):
                continue
            f = factors(iko, pol)
            if f is None:
                continue
            found.append((chain, n_, S, pol, f))
        if not found:
            print(f"  chain {tried}: no usable product", flush=True)
            continue
        print(f"  chain {tried} -> label {chain}: {len(steps)} steps, products at "
              f"{[e[1] for e in found]}", flush=True)
        out += found
        chain += 1
    return out


def loop3(entries, i, j, k):
    """The loop E_i -> E_j -> E_k -> E_i on the first factors of three products.

    Used by :func:`main`.
    """
    data = [(e[2], e[3], e[4]) for e in entries]
    xs = [e[4][0] for e in entries]
    b_ij = beta(data, i, xs[i], j, xs[j])
    b_jk = beta(data, j, xs[j], k, xs[k])
    b_ki = beta(data, k, xs[k], i, xs[i])
    return b_ki * b_jk * b_ij


def main(p, chains=2, perchain=2, minstep=100, seed=7):
    iko = IKO(ZZ(p))
    K = KLPT2(iko)
    set_random_seed(seed)
    λ = K.random_polarisation()
    entries = collect(iko, K, λ, chains, perchain, minstep)
    print(f"{len(entries)} products: "
          f"{[(e[0], e[1]) for e in entries]}", flush=True)
    seen = set()
    for i, j, k in permutations(range(len(entries)), 3):
        pattern = tuple(entries[t][0] for t in (i, j, k))
        if len(set(pattern)) > 2 and chains <= 2:
            continue
        key = (pattern, i, j, k)
        if key in seen:
            continue
        seen.add(key)
        α = loop3(entries, i, j, k)
        print(f"  products {(i, j, k)} from chains {pattern}: "
              f"non-scalar? {not scalar(α)}", flush=True)


if __name__ == '__main__':
    main(int(sys.argv[1]),
         int(sys.argv[2]) if len(sys.argv) > 2 else 2,
         int(sys.argv[3]) if len(sys.argv) > 3 else 2,
         int(sys.argv[4]) if len(sys.argv) > 4 else 100,
         int(sys.argv[5]) if len(sys.argv) > 5 else 7)
