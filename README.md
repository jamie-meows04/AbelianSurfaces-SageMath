# Genus-2 isogeny cryptography in SageMath

A SageMath library for polarised (2,2)-isogenies between principally polarised
abelian surfaces (genus-2 Jacobians and products of elliptic curves), and the
protocols and attacks built on top of it: the IKO correspondence and KLPT²,
KLPT² for every supersingular surface, genus-2 SQIsign prototypes, genus-2 CGL
hash functions with their attacks, and short polarised connections (SPC).

All code lives in `scripts/`, one Python package per topic:

| Package | What it is for | Main classes |
|---|---|---|
| `abelian_surface` | Surfaces, points, (2,2)-isogenies and their chains, duals, isomorphisms | `HyperellipticJacobian_g2_generic`, `EllipticProduct`, `AbelianSurfaceHom` |
| `klpt2` | Quaternion matrices for isogenies of E₀², KLPT² on the superspecial graph, and its extension to all supersingular surfaces | `IKO`, `KLPT2`, `UnifiedModel`, `KLPT2Unified` |
| `g2sqisign` | Genus-2 SQIsign prototypes | `SQIsign2`, `DirectResponseSQIsign2` |
| `g2cgl` | Genus-2 CGL hash functions and attacks on them | `G2CGLHash`, `CDSHash`, `FlynnTiAttack`, `KLPT2Collision`, `OhashiOnukiAttack` |
| `spcsign` | The short polarised connection problem, attacks, and signature prototypes | `SPC`, `SPCRing` |
| `tests` | Test scripts | `run_all.py` |

## Installation

You need SageMath 10.x (Python 3.12 or later). The packages are installed in
editable mode, so edits to the code take effect without reinstalling.

In WSL, with the Python of your Sage environment (for example after
`mamba activate sage`):

```bash
cd "/mnt/x/Year 4/MH4900/sage/git/scripts"
python -m pip install -e .
```

After this, `abelian_surface`, `klpt2`, `g2cgl`, `g2sqisign` and `spcsign`
can be imported from any directory. No file changes `sys.path`.

## Running code

Import `sage.all` before any library module, then import each class from its
module:

```python
from sage.all import *
from abelian_surface.abelian_surface import (
    HyperellipticJacobian_g2_generic, EllipticProduct)
from klpt2.iko import IKO
from klpt2.cdklpt import KLPT2
from klpt2.unified_model import UnifiedModel
from klpt2.klpt2_unified import KLPT2Unified
```

Run scripts with Sage's Python, not with the `sage` command:

```bash
python tests/run_all.py
python spcsign/ring.py 6143
```

`sage file.py` runs the file inside `sage.all`, so `__file__` and
`__name__ == "__main__"` do not behave as expected. Every runnable file
explains its usage and arguments in its docstring, and every public method has
doctested examples.

## abelian_surface: surfaces and (2,2)-isogenies

`HyperellipticJacobian_g2_generic` is the Jacobian of a genus-2 curve
y² = f(x) with deg f = 5 or 6. `EllipticProduct` is E₁ × E₂ with the product
polarisation. Both share the methods of the mixin `AbelianSurface`. Jacobian
points are Mumford pairs (u, v), with a weight for degree-6 models, and every
isogeny is evaluated directly on the Jacobian, not on the curve or the Kummer
surface.

All four kinds of (2,2)-isogeny are available, and `isogeny22` picks the right
one from the kernel:

- Richelot isogenies between Jacobians (`richelot22`, after
  `transform_to_type_1`), following Kunzweiler;
- splitting isogenies from a Jacobian to a product (`split22`);
- products of 2-isogenies (`product22`);
- gluing isogenies from a product to a Jacobian (`gluing22`).

```python
F = GF((6143, 2), 'ω', modulus=[1, 0, 1])     # F_p² = F_p(i), i² = -1
x = polygen(F)

# A Richelot isogeny, evaluated on a divisor class
J = HyperellipticJacobian_g2_generic(x**6 + 2*x**5 + 3*x + 7)
φ = J.isogeny22(J.max_iso_22_subgroup_gens()[0])
D = J.lift_xx(F(2), F(3))
assert φ(D + D) == φ(D) + φ(D)

# A gluing isogeny from a product of elliptic curves
E1 = EllipticCurve(F, [-1, 0])
E2 = EllipticCurve(F, [0, -1, 0, -4, 4])
A = EllipticProduct(E1, E2)
ψ = A.isogeny22(A.max_iso_22_subgroup_gens()[-1])
print(ψ.codomain())                           # a Jacobian
```

Other useful methods:

- `A.isogeny(kernel_gens)` computes a (2ⁿ,2ⁿ)-isogeny as a chain of
  (2,2)-steps.
- `φ.dual()` returns the dual isogeny.
- `A.torsion_basis(n)` and `A.symplectic_torsion_basis(n)` return torsion
  bases, and `A.weil_pairing(P, Q, n)` the Weil pairing.
- `A.is_isotropic(gens)` checks a kernel, and `A.division_points(P, n)`
  divides a point.
- `J.isomorphisms(other)`, `J.is_isomorphic(other)` and
  `HyperellipticJacobian_g2_generic.jacobian_from_invariants(ic)` (Mestre)
  handle isomorphism classes.
- Kernels that are not rational are computed over an extension field
  (`extended_surface`, `change_ring`). Points over the smaller field are base
  changed automatically.

## klpt2: matrices, KLPT² and the unified model

### IKO (`klpt2.iko`)

Under the Ibukiyama–Katsura–Oort correspondence, principal polarisations of
A₀ = E₀ × E₀ are 2×2 Hermitian matrices λ over the maximal order O₀, and
isogenies are matrices γ over O₀. `IKO(p)` needs p ≡ 3 mod 4.

```python
iko = IKO(6143)
λ = iko.matrix(2, 1, 1, 1)
assert iko.is_polarisation(λ)
```

- `IKO.deg(φ)` and `IKO.degrd(φ)` return the degree and reduced degree,
  `IKO.codomain(γ, λ)` the codomain polarisation, and `IKO.inverse(α)` the
  inverse.
- `iko.reduce_polarisation(λ)` and `iko.random_polarisation()` work with
  polarisations.
- `iko.matrix_to_isogeny(φ)` turns a matrix into a chain of (2,2)-isogenies on
  E₀², and `iko.isogeny_to_matrix(kernel_gens)` goes back
  (CDKLPT25, Section 4). `iko.factor_matrix22(γ)` splits a matrix into
  (2,2)-steps, and `iko.map_point` evaluates a matrix on points.

Composite isogenies are best multiplied as matrices first, then evaluated on
points.

### KLPT2 (`klpt2.cdklpt`)

`KLPT2(iko)` implements Algorithm 1 of CDKLPT25. It connects two
polarisations λ, μ by γ with γ* μ γ = 𝓁ᵉ λ. This version fixes the bugs of the
proof-of-concept code.

```python
K = KLPT2(iko)                        # 𝓁 = 2 by default
set_random_seed(1)
λ, μ = K.random_polarisation(), K.random_polarisation()
γ, N = K.connecting_matrix(λ, μ)
assert IKO.CT(γ) * μ * γ == N * λ and N.is_power_of(2)
assert IKO.codomain(γ, λ) == μ
```

The building blocks are public too: `klpt` (KLPT in dimension one),
`complete_matrix`, `reduce`, `top_left_power` and `choose_polarisation`.

### UnifiedModel and KLPT2Unified (`klpt2.unified_model`, `klpt2.klpt2_unified`)

Every supersingular abelian surface is E₀²/α_{p,t} for a level t. A vertex of
the (2,2)-graph is a pair (H, t), where H is a Hermitian matrix with entries in
jO₀ and det H = p, and an isogeny is a matrix γ with γ* H₂ γ = 𝓁ᵉ H₁ and
ρ(γ)·t₁ = t₂. The degree d of t over F_{p²} selects the kind of component:

- d = 1: superspecial, a cover of the KLPT² graph;
- d = 2: the LeGrow–Ti–Zobernig components;
- d ≥ 3: the components with endomorphism ring R₁.

```python
M = UnifiedModel(7)
H, t = M.random_vertex(3)              # a vertex with a level of degree 3
assert M.is_vertex_matrix(H) and M.degree(t) == 3
assert len(M.neighbours(H, t)) == 15

M = UnifiedModel(6143)
K = KLPT2Unified(M)                    # ell = 2 by default
H1, t1 = M.random_vertex(3)
H2, t2 = M.random_vertex(3)
while not M.same_component(t1, t2):
    H2, t2 = M.random_vertex(3)
γ, e, stats = K.connect(H1, t1, H2, t2)
assert all(K.check(γ, e, H1, t1, H2, t2))
```

`start_vertex.py` builds starting vertices, and `shape.py` contains lattice
helpers. `klpt2/research/` contains the experiments that led to the unified
model.

## g2sqisign: genus-2 SQIsign prototypes

`SQIsign2(iko, e_sk, e_com, e_chl)` covers key generation, commitment,
challenge and verification over A₀. It has no secure response yet.
`DirectResponseSQIsign2` adds a direct response that is not secure: it shows
how such a response reveals the secret key.

```python
from g2sqisign.sqisign2_toy import DirectResponseSQIsign2

set_random_seed(0)
Σ = DirectResponseSQIsign2(IKO(6143), 3, 4, 4)
pk, sk = Σ.keygen()
φ_com, com_secret = Σ.commit(sk)
φ_chl, λ_chl, A_chl = Σ.challenge(φ_com)
φ_rsp, gens, A_rsp = Σ.respond(sk, com_secret, φ_chl)
assert Σ.verify(pk, A_chl, gens)
```

## g2cgl: genus-2 CGL hashes and attacks

`cgl2_hash.py` contains `G2CGLHash` (Takashima) and `CDSHash`
(Castryck–Decru–Smith), both walks of (2,2)-isogenies driven by the digits of
the message. `cgl2_attacks.py` contains three collision attacks: the
Flynn–Ti attack on Takashima's hash (`FlynnTiAttack`), a KLPT²-based collision
(`KLPT2Collision`), and the Ohashi–Onuki attack on CDS (`OhashiOnukiAttack`).

```python
from g2cgl.cgl2_hash import CDSHash, G2CGLHash
from g2cgl.cgl2_attacks import FlynnTiAttack

H = CDSHash.castryck_decru_smith(419)
d = H(2026)                            # the digest of the message 2026

T = G2CGLHash.takashima(419)
ms = FlynnTiAttack(T).collision()      # messages with the same digest
assert len({T(m) for m in ms}) == 1
```

`ltz_bfs.py` and `ltz_collision.py` are scripts that explore the
LeGrow–Ti–Zobernig graph and find collisions in it with `KLPT2Unified`.

## spcsign: short polarised connections

`SPC(iko, n)` builds instances of the short polarised connection problem:
given μ₀ and μ, find γ with γ* μ γ = 2ⁿ μ₀ for 2ⁿ around p. KLPT² only finds
connections of much larger degree. The class provides key generation, a
connection check, and the generic exhaustive search.

```python
from spcsign.spc import SPC

set_random_seed(1)
iko = IKO(103)
spc = SPC(iko, 4, base=iko.I2)
μ, φ = spc.keygen()
assert spc.is_connection(φ, μ)
assert any(spc.is_connection(γ, μ) for γ in spc.connections(μ, 2**4))
```

The other files are scripts:

- `ring.py` (`SPCRing`): SPC-LRS, a linkable ring signature with a
  VOLE-in-the-head proof over Z. Usage: `python spcsign/ring.py p [r] [qbits]`.
- `zk_toy.py`, `zk_vole.py`, `zk_int.py`: proof-of-knowledge prototypes for
  SPC-Sign.
- `enum_attack.py`, `sidh_id_attack.py`, `gps_leak.py`,
  `centralizer_attack.py`, `ring_attacks.py`: attacks, with their runs in the
  `.log` files.

## Tests

```bash
cd "/mnt/x/Year 4/MH4900/sage/git/scripts"
python tests/run_all.py                # every test_*.py
python tests/test_klpt2.py             # a single file
```

The tests focus on 𝓁 = 2. `tests/klpt2_ltz/` holds checks of `KLPT2Unified` on
the LeGrow–Ti–Zobernig graph.

## References

- [Kun2024] S. Kunzweiler, *Efficient computation of (2ⁿ,2ⁿ)-isogenies*,
  Des. Codes Cryptogr. 92 (2024). https://ia.cr/2022/990
- [OP2022] R. Oudompheng and G. Pope, *A note on reimplementing the
  Castryck–Decru attack and lessons learned for SageMath*.
  https://ia.cr/2022/1283
- [Smi2005] B. Smith, *Explicit endomorphisms and correspondences*, PhD
  thesis, University of Sydney (2005).
- [CDKLPT2025] W. Castryck, T. Decru, P. Kutas, A. Laval, C. Petit and
  Y. B. Ti, *KLPT²: Algebraic pathfinding in dimension two and applications*.
  https://ia.cr/2025/372
- [KLPT2014] D. Kohel, K. Lauter, C. Petit and J.-P. Tignol, *On the
  quaternion ℓ-isogeny path problem*, LMS J. Comput. Math. 17 (2014).
- [LTZ2022] J. LeGrow, Y. B. Ti and L. Zobernig, *Supersingular
  non-superspecial abelian surfaces in cryptography*. https://ia.cr/2022/1218
- [CDS2020] W. Castryck, T. Decru and B. Smith, *Hash functions from
  superspecial genus-2 curves using Richelot isogenies*, J. Math. Cryptol. 14
  (2020). https://ia.cr/2019/296
- [FT2019] E. V. Flynn and Y. B. Ti, *Genus two isogeny cryptography*,
  PQCrypto 2019. https://ia.cr/2019/177
- [Tak2018] K. Takashima, *Efficient algorithms for isogeny sequences and
  their cryptographic applications* (2018).
- [OO2025] R. Ohashi and H. Onuki, *Collision attack on the
  Castryck–Decru–Smith hash function*, PQCrypto 2025. https://ia.cr/2024/1776

## License

GPL v2 or later. See `LICENSE`.
