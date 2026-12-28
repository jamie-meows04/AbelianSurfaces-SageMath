# Genus-2 SQIsign2D-West: response experiments

Three experiments on the only open step of a genus-2 port of SQIsign2D-West,
the response. Write-up:
<https://claude.ai/artifact/VYrDR7YhcYjwV7EAQQMbKw>.

A response is a matrix `σ ∈ M₂(𝒪₀)` with `σ* λ_chl σ = q λ_pk` and `q` small.
Run everything with Sage's interpreter from `/tmp`:

```
PATH=/home/claude/mamba/envs/sage/bin:$PATH \
PYTHONPATH=/mnt/project-files/scripts \
/home/claude/mamba/envs/sage/bin/python <script> <args>
```

## exp1_lattice.py — density of polarised responses

`Q(σ) = trd tr(adj(λ_pk) σ* λ_chl σ)` is positive definite on the rank-16
lattice `M₂(𝒪₀)` and equals `4q` on polarised `σ`. So reduction on `Q` is the
dimension-1 strategy transplanted to genus 2.

```
exp1_lattice.py 103 10 2          # with the column search of short2.py
exp1_lattice.py scaling 1019 1 36,64   # counts only, no column search
```

Results (p = 103, 1019, 6143):

- `det Q = p⁸` in every trial, so the lattice minimum is about `1.4 √p`,
  giving `q ≈ 0.35 √p` if a shortest vector were polarised. Measured
  `min Q / 4`: 4 at p = 103, 12.5 at 1019, 23.5 at 6143.
- The true polarised minimum is `≈ p^{3/4}/5` (7 and 8 at p = 103 here),
  so the polarisation condition costs a factor about `p^{1/4}` in degree.
- Vectors with `Q ≤ 4X` number about `3.1·10⁴ X⁸/p⁴`, measured within 5 % at
  p ≥ 1019. Against the count `720 X⁴/p³` of polarised ones, the rejection
  rate is `ρ ≈ 45 X⁴/p` (measured 2.2·10³ at p = 103, X = 8; 7.5·10⁴ at
  p = 1019, X = 36; 2.6·10⁶ at p = 6143, X = 139).
- At the smallest usable `X ≈ p^{3/4}/5` this is `ρ ≈ p²/14`, and it grows
  with `X`. Rejection sampling after lattice reduction is therefore out.

## exp2_reflections.py — responses through one hub

With `X = adj(w)v` and `X* h X = det v det w · r_v r_w(h)`, a response needs
`r_v r_w(λ_chl) = λ_pk`. Both reflections are then reflections in a difference
of principal polarisations, so the family is parametrised by one hub `z`:

```
w = λ_chl − z,  v = λ_pk − z,  q = det(λ_chl − z) det(λ_pk − z) / c²,
```

and `|det(λ − z)| = 2b(λ, z) − 2 = 2(cosh d(λ, z) − 1)`. Hubs are enumerated
through `P(z) = 2b(T, z)²/det T − det z`, `T = λ_pk + λ_chl`.

```
exp2_reflections.py 103 64 4
exp2_reflections.py 1019 64 3
```

Results:

- Every `X` found satisfies `X* λ_chl X = q λ_pk`, with the content divided
  out (contents 1 to 4 seen).
- The best degrees sit at about `2b(λ_pk, λ_chl)`, as the hyperbolic triangle
  inequality predicts: p = 103 gave `q = 174` against `2b = 223`, and
  `q = 484` against `2b = 736`; p = 1019 gave `q = 1.46·10⁶` against
  `2b = 9.1·10⁴` with only 14 hubs in range.
- `b(λ_pk, λ_chl)` is invariant under the simultaneous `GL₂(𝒪₀)`-action, so
  it is an invariant of the pair of surfaces. It came out between `p` and
  `500p` on random pairs, against a true minimum degree of `p^{3/4}/5`.
- Some of the best hubs are product polarisations (3 of 5 and 2 of 5 at
  p = 103, 0 of 5 at p = 1019), and a response through a new elliptic product
  leaks the key. The test is reduction to a diagonal, so these counts are
  lower bounds.

## exp3_cofactors.py — cofactors without Zarhin's trick

PRS (ePrint 2026/276) Lemma 5.18 makes a double path scalar with the cofactor
`[D/d_i]` on `E₀⁴`, which needs four squares. Over `𝒜₀ = E₀²` the cofactor can
instead be `θ ∈ 𝒪₀` of reduced norm `D/d_i`, which keeps the signer's path in
dimension 2 and the splitting in dimension 4.

```
exp3_cofactors.py 6143 100
```

Results (p = 6143, 100 random pairs per band):

| degrees `d_i` | both cofactors are norms |
| --- | --- |
| `p^{0.77}` | 9 % |
| `p^{1.08}` | 17 % |
| `p^{1.38}` | 88 % |
| `p^{1.69}` | 99 % |
| `p^{2.00}` | 100 % |

Below about `p^{1.4}` the cofactor is usually too small to be a reduced norm,
since `𝒪₀` needs `M ≥ p` before the `j, k` part helps. Lengthening the path by
a small factor `u` repairs it: at `d ≈ p^{0.77}` some `u ≤ 64` works in 92 % of
cases, with median 12, and at `d ≈ p^{1.38}` the median is 1.

## exp4_relative.py — how close can the two surfaces be put?

The signer may replace `λ_chl` by `u* λ_chl u` for any `u ∈ GL₂(𝒪₀)`, since
that is an isomorphism of polarised surfaces. What decides the hub degree is
therefore `B_min = min_u b(λ_pk, u* λ_chl u)`, and

```
b(λ_pk, u* λ_chl u) = Q(u)/4
```

for the same rank-16 form `Q` as exp1. So `B_min` is the shortest vector of `Q`
of degree 1, and the degree-1 condition is the completion obstruction the
October search hit.

```
exp4_relative.py 103 14 3        # exhaustive: shortest degree-1 vector
exp4_relative.py descent 103 3   # greedy reduction by elementary generators
```

Results:

- Exhaustive at p = 103: `B_min` = 12, 11 and 8.5 on three pairs, against
  `p^{3/4}/5 = 6.5`. The hub search on the reduced pair then gives
  `q = 12, 60, 15`, within a factor 2 to 8 of the brute-force minimum 7, and
  well inside `2^e ≤ p + 1 = 104`. So the one-hub family does reach a usable
  degree, once the pair is reduced.
- The cost is the obstruction. Degree-1 vectors are 1 in 1.2·10⁴ to 2.9·10⁴
  of the short vectors at p = 103, i.e. about `2p²`, matching the rejection
  rate of exp1. At p = 1019, 1.43·10⁶ short vectors with `b ≤ 56` contained
  none, consistent with the same rate.
- Greedy reduction stalls at once. With elementary generators whose entry has
  coordinates up to ±3 it stops after one step at `b ≈ 0.7p` (p = 103) and at
  `b ≈ 15p` to `45p` (p = 1019), far from `B_min`. Widening the generator set
  from ±1 to ±3 changed nothing.

So all three constructive routes reduce to the same problem: find a short
vector of `Q` carrying one extra algebraic condition, polarised in exp1 or of
degree 1 here. That condition costs about `p²` in search and `p^{1/4}` in
degree, and it is what has no dimension-1 analogue.
