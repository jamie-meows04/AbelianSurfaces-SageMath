# isogeny22 library: module guide

Oct 25, 2026 · @Jamie Low Jiaqi

## Overview

The `isogeny22` library computes polarised (2,2)-isogenies, their chains and their duals between principally polarised abelian surfaces over finite fields: genus-2 Jacobians and products of two elliptic curves. Jacobian points stay in Mumford form, and every isogeny is evaluated on the Jacobian, not the curve or the Kummer surface. Kernels that are not rational are handled over an extension field, with input points base changed automatically. On top of this sit the IKO correspondence, KLPT² and a genus-2 SQIsign prototype.

| File | Contents |
| --- | --- |
| `abelian_surfaces.py` | The surfaces `HyperellipticJacobian_g2_generic` and `EllipticProduct`, their shared mixin `AbelianSurface`, and the (2,2)-step formulae |
| `abelian_surface_hom.py` | The maps between surfaces: (2,2)-steps, isomorphisms, composites and duals |
| `klpt2.py` | `IKO` (isogenies and polarisations of A₀ = E₀ × E₀ as 2×2 quaternion matrices) and `KLPT2` |
| `sqisign2_no_response.py` | `SQIsign2`: genus-2 SQIsign without a response |
| `sqisign2_toy.py` | `DirectResponseSQIsign2`: `SQIsign2` with an insecure direct response |
| `tests/` | Test scripts, run together by `tests/run_all.py` |

**References**

- **\[Kun2024\]** S. Kunzweiler, [Efficient computation of (2ⁿ,2ⁿ)-isogenies](https://ia.cr/2022/990), Des. Codes Cryptogr. 92 (2024).
- **\[OP2022\]** R. Oudompheng and G. Pope, [A note on reimplementing the Castryck–Decru attack and lessons learned for SageMath](https://ia.cr/2022/1283).
- **\[Smi2005\]** B. Smith, Explicit endomorphisms and correspondences, PhD thesis, University of Sydney (2005).
- **\[CDKLPT2025\]** W. Castryck, T. Decru, P. Kutas, A. Laval, C. Petit and Y. B. Ti, [KLPT²: Algebraic pathfinding in dimension two and applications](https://ia.cr/2025/372).
- **\[KLPT2014\]** D. Kohel, K. Lauter, C. Petit and J.-P. Tignol, [On the quaternion ℓ-isogeny path problem](https://ia.cr/2014/505), LMS J. Comput. Math. 17 (2014).

## abelian\_surfaces.py

### AbelianSurface

Mixin with the model-independent methods. Each subclass supplies `isogeny22`, `isomorphism`, `weil_pairing`, `frobenius_polynomial` and `random_element`.

Main methods

- `isogeny(kernel_gens, algorithm=None, check=True)`: the isogeny with a given kernel. A (2ⁿ,2ⁿ) kernel is computed as a chain of n (2,2)-steps, each dispatched to its domain's `isogeny22`; three generators of orders (2ᵉ, 2ᵉ⁻ᶠ, 2ᶠ) give two such chains. `algorithm` forces a single step of one kind.
- `torsion_basis(n)`: a basis of the rational n-torsion, found without discrete logs in the whole group.
- `symplectic_torsion_basis(n)`: a basis (P₁, P₂, Q₁, Q₂) with eₙ(Pᵢ, Qⱼ) = ζ^δᵢⱼ, so that the matrix M of an isogeny of reduced degree d satisfies Mᵀ Ω M = dΩ.
- `is_isotropic(kernel_gens)`: whether the generators span an isotropic subgroup.
- `abelian_group()`: the rational points as a Sage abelian group, with `discrete_log`.
- `division_points(P, n)`: all Q with nQ = P.

Helpers: `cardinality()` (alias `order`), `halve(P)`, `two_power_order_exponent(P)`.

### HyperellipticJacobian\_g2\_generic

The Jacobian of a genus-2 curve y² = f(x), deg f = 5 or 6, in odd characteristic. Points are Mumford pairs (u, v), with a weight on degree-6 models that counts copies of ∞₊.

Main methods

- `isogeny22(kernel_gens)`: the (2,2)-isogeny with a given kernel. It dispatches to `split22` when the codomain is a product, and otherwise to `richelot22`, after `transform_to_type_1` if needed. Kernels defined over an extension are computed there, and points are base changed automatically.
- `richelot22()`: the Richelot isogeny of a type-1 curve with the standard kernel, to the type-2 curve of \[Kun2024\] Prop. 10. Divisors are mapped with \[Kun2024\] Thm. 15 and Table 1.
- `transform_to_type_1(kernel)`: an isomorphism to a type-1 model sending `kernel` to the standard kernel \[Kun2024\] Prop. 9. Divisors are mapped by a Möbius transformation of (u, v).
- `split22(kernel_gens)`: the splitting isogeny to E₁ × E₂, a port of `FromJacToProd` \[OP2022\], following \[Smi2005\] §8.3.
- `mobius_isomorphism(codomain, M, e)`: the isomorphism induced by (x, y) ↦ ((ax + b)/(cx + d), ey/(cx + d)³).
- `isomorphisms(other)`: all isomorphisms to `other` induced by curve isomorphisms over the base field.
- `weil_pairing(P, Q, n)`: eₙ(P, Q) by Miller's algorithm, with Sage's convention.
- `is_isomorphic(other)`: geometric isomorphism, by Igusa–Clebsch invariants.
- `support(P)`, `positive_support(P)`: the support of P, and the effective D with P = \[D − D∞\].
- `jacobian_from_invariants(igusa_clebsch)` (static): a Jacobian with given Igusa–Clebsch invariants, by Mestre's algorithm.

Helpers: `curve()`, `polynomial()`, `leading_coefficient()`, `zero()`, `base_ring()`, `change_ring(K)`, `splitting_field()`, `extended_surface()`, `extended_curve()`, `roots()`, `weierstrass_points()`, `points_of_order_2()`, `quadratic_splittings()`, `max_iso_22_subgroup_gens()`, `isomorphism(codomain, map)`, `invariants()`, `lift_x(x0, weight=1)`, `lift_xx(x1, x2)`, `sqrt_lc()`, `points_at_infinity()`, `base_change_point(P)`, `random_element()`, `frobenius_polynomial()`, `is_superspecial()`.

### EllipticProduct

E₁ × E₂ with the product polarisation. Points are pairs added componentwise.

Main methods

- `isogeny22(kernel_gens)`: the (2,2)-isogeny with a given kernel. It dispatches to `product22`, `anti_isometry22` or `gluing22`. Kernels over an extension are computed there, with automatic base change.
- `gluing22(kernel_gens)`: the gluing isogeny to a genus-2 Jacobian, mapping points with `FromProdToJac` \[OP2022\].
- `product22(kernel_gens)`: E₁/⟨P⟩ × E₂/⟨Q⟩ by Vélu's formulae.
- `anti_isometry22(kernel_gens)`: the degenerate gluing, when the kernel is the graph of an isomorphism γ: E₁ → E₂; the endomorphism (Q, R) ↦ (Q + γ⁻¹(R), γ(Q) − R).
- `torsion_basis(n, algorithm=None)`: a basis ((P₁, O), (O, P₂), (Q₁, O), (O, Q₂)) of the n-torsion.
- `isomorphisms(other)`: all isomorphisms preserving the product polarisations.
- `weil_pairing(P, Q, n)`: the product of the factors' Weil pairings.
- `is_isomorphic(other)`: compares j-invariants up to order.
- `swap()`: the isomorphism E₁ × E₂ → E₂ × E₁.

Helpers: `zero()`, `base_ring()`, `change_ring(K)`, `splitting_field()`, `extended_surface()`, `base_change_point(P)`, `frobenius_polynomial()`, `random_element()`, `symplectic_torsion_basis(n)`, `division_points(P, n)`, `is_superspecial()`, `torsion_gens(n)`, `points_of_order_2()`, `E1_points_of_order_2()`, `E2_points_of_order_2()`, `roots()`, `weierstrass_points()`, `max_iso_22_subgroup_gens()`, `isomorphism(codomain, map)`, `invariants()`, `lift_xx(x1, x2)`.

## abelian\_surface\_hom.py

The maps between surfaces, modelled on Sage's `EllipticCurveHom`. They are polarised morphisms of reduced degree d (degree d²) and compose with `*`. They are normally obtained from `isogeny`, `isogeny22` or `isomorphism`.

| Class | Role |
| --- | --- |
| `AbelianSurfaceHom` | Base class |
| `AbelianSurfaceIsogeny22` | One (2,2)-step; base of the five step types |
| `RichelotIsogeny` | Jacobian → Jacobian \[Kun2024\] |
| `SplittingIsogeny` | Jacobian → product \[OP2022, Smi2005\] |
| `GluingIsogeny` | Product → Jacobian \[OP2022\] |
| `ProductIsogeny22` | Product → product, two 2-isogenies |
| `AntiIsometryIsogeny` | Product → itself |
| `AbelianSurfaceIsomorphism` | Reduced degree 1 |
| `AbelianSurfaceHom_composite` | A chain of the above |
| `AbelianSurfaceHomset` | The homset |

Main methods

- `dual()`: the dual φ̂, with φ̂ ∘ φ = φ ∘ φ̂ = \[d\]. For a Richelot, splitting or gluing step it is the (2,2)-isogeny with the dual kernel followed by an isomorphism back to the domain. For a product step it is φ̂₁ × φ̂₂, an anti-isometry is self-dual, an isomorphism gives its inverse and a composite gives the factor duals in reverse order.
- `matrix_on_subgroup(domain_basis, codomain_basis=None, n=None)`: the 4×4 matrix over ℤ/n of the map on n-torsion bases.
- `post_compose(other, kernel_gens=None)`, `pre_compose(other, kernel_gens=None)`: composition, storing the kernel of the composite.
- `AbelianSurfaceHom_composite.from_factors(maps, kernel_gens=())`: a composite of the given maps, in order.

Helpers: `degree()`, `reduced_degree()`, `kernel_gens()`, `factors()`.

## klpt2.py

### IKO

`IKO(p)` holds the Ibukiyama–Katsura–Oort correspondence at p \[CDKLPT2025\]. The base surface is A₀ = E₀ × E₀ with E₀: y² = x³ + x over F\_{p²}, and O₀ ≅ End(E₀) is a maximal order of the quaternion algebra H\_p. Isogenies from A₀ are matrices in M₂(O₀), and principal polarisations are Hermitian matrices.

Main methods

- `isogeny_to_matrix(kernel_gens)`: the matrix γ ∈ M₂(O₀) with a given maximal isotropic kernel on A₀ (\[CDKLPT2025\] Alg. 4).
- `matrix_to_isogeny(φ, γ=None, γ_isogeny=None)`: the (2,2)-isogeny chain encoded by φ, from A₀ or from the codomain of `γ_isogeny` (\[CDKLPT2025\] Alg. 2). It needs 2ⁿ | p + 1.
- `matrix_kernel(φ)`: a basis of ker φ on A₀ for reduced degree ℓⁿ | p + 1.
- `factor_matrix22(γ, λ=None)`: γ₁, …, γₑ of reduced degree 2 with γ = γₑ ⋯ γ₁ (\[CDKLPT2025\] Alg. 5, Steps 1–6). It needs no torsion beyond A₀\[2\], so it works on KLPT² outputs.
- `reduce_polarisation(λ)`: a reduced polarisation λ′ = u\*λu, u ∈ GL₂(O₀), isomorphic to λ.
- `codomain(φ, λ)`: the codomain polarisation degrd(φ)·(φ⁻¹)\*λφ⁻¹.
- `is_polarisation(λ)`: whether λ encodes a principal polarisation.
- `matrices22`: the 35 matrices of the (2,2)-isogenies from A₀.

Helpers: `matrix(a, b, c, d)`, `map_point(α, P)`, `deg(φ)`, `degrd(φ)`, `dump()`, `ι(P)`, `π(P)`, `I2`, `CT(α)`, `inverse(α)`, `change_basis(α)`.

### KLPT2

`KLPT2(iko, ell=2, e_klpt=None)` solves the quaternion ℓ-isogeny path problem in dimension two: given principal polarisations λ, μ, `connecting_matrix` returns γ ∈ M₂(O₀) and N = ℓᵉ with γ\*μγ = Nλ (\[CDKLPT2025\] Thm. 3.1).

```
sage: iko = IKO(3 * 2^43 - 1)
sage: K = KLPT2(iko)
sage: λ, μ = K.random_polarisation(), K.random_polarisation()
sage: γ, N = K.connecting_matrix(λ, μ)
sage: IKO.codomain(γ, λ) == μ
True
```

Main methods

- `connecting_matrix(λ, μ, reduced=False)`: (γ, N) with γ\*μγ = Nλ. It reduces both inputs, brings each to the same top-left power with `choose_polarisation`, and joins them with τ (\[CDKLPT2025\] Alg. 1 Steps 8–9, Lemma 3.2).
- `choose_polarisation(λ, e_top=None, reduced=False)`: (λ′, φ) with λ′ = φ\*λφ and top-left entry ℓ^e\_top (Alg. 1 Steps 2–7).
- `reduce(λ, e=None)`: (λ′, φ) with λ′ = φ\*λφ ℓ-reduced and N(φ) = ℓᵉ (Alg. 1 Steps 2–4, Def. 3.11).
- `top_left_power(λ, e=None, tries=100000)`: a first column (a, c) giving top-left entry ℓᵉ for an ℓ-reduced λ (Thm. 3.12, Alg. 1 Step 5).
- `complete_matrix(a, c, e=None)`: φ = \[a, b; c, d\] with N(φ) = ℓᵉ (Prop. 3.7).
- `klpt(I, e=None)`: ω ∈ I with n(ω) = n(I)ℓᵉ (\[KLPT2014\]).
- `short_first_columns(λ, bound, count=50000)`: first columns (a, c) with small top-left entry (Lemma 3.5, Prop. 3.10).
- `is_reduced(λ, s_bound=None)`: whether λ satisfies Def. 3.11.
- `top_exponent(λ)`: the top-left exponent needed by `top_left_power`.

Helpers: `reduced_norm(φ)`, `adjugate(φ)`, `top_left(a, c, λ)`, `determinant(λ)`, `is_hermitian(λ)`, `matrix(a, b, c, d)`, `coordinates(x)`, `from_coordinates(v)`, `random_polarisation(bits=None)`, `represent_integer(M)`, `s_bound(det=1)`. Private helpers are documented in their docstrings.

### Upstream KLPT² bugs fixed

`KLPT2` reimplements the upstream proof of concept (github.com/KLPT2/KLPT2, commit ec47ee8). The full list, with tests, is in `notes/klpt2_bugs.md`. B1–B13 are bugs in the upstream code, and P2–P5 are gaps in the paper.

- `connecting_matrix` (upstream `ConnectMatrices`): crashed on undefined `t2` and `D.is_power()` (B1, B4), had a wrong γ formula and returned D²N(φ₁) instead of D²N(φ₁)² (B1, B2), and used a different top-left exponent per side, so Lemma 3.2 never applied (B5).
- `choose_polarisation` (upstream `ChoosePolarisationPrimePower`): used an undefined global and hard-coded ℓ = 2 in KLPT (B3).
- `complete_matrix` (upstream `Compute_bd_KLPT`, `Compute_o1o2`): returned o₁ or o₂ outside O₀ (B6), and the norm only divided 2ᵉ (B7).
- `klpt` (upstream `klpt_panny.KLPT`): inexact norm, unbounded loops, and failures on principal ideals and on classes whose short norms are all even (B7, B8). A few classes still need a larger e (P5).
- `reduce` (upstream `Compute_ac_LLL`, `FindAlpha`): accepted a = 0 or c = 0, never checked coprimality (B10, B11), and returned outputs that failed Def. 3.11 (B12).
- `short_first_columns`: upstream used an index-16 sublattice and too few combinations (B10); skewed forms need a fallback (P4).
- `_size_reduction` (upstream `FindAlpha`): returned r − αs but computed t for r + αs, and crashed on half-integral r (B9). The mod-4 condition fixes the odd-ℓ obstruction in Thm. 3.12 (P2).
- `top_left_power` (upstream `Compute_ac`): never checked gcd(n(a), n(c)) = 1 or c₁ − c₂ odd, factored a 300-bit integer in `two_squares`, and lifted too narrowly (B11, P3).
- `top_exponent`: upstream took the first exponent that worked, so the two sides disagreed (B5).
- Helpers: `adjugate` avoids division (B1); `coordinates` uses the basis of O₀, not 1, i, j, k (B6, B10); `random_polarisation` has no globals and no crashes (B12, B13); `_two_squares` never factors a hard integer (B11).

## sqisign2\_no\_response.py

`SQIsign2(iko, e_sk, e_com, e_chl)` runs every step of genus-2 SQIsign over A₀ with ℓ = 2 except the response. It needs e\_sk ≤ a and e\_com + e\_chl ≤ a, where 2ᵃ ‖ p + 1.

- `keygen()`: a random (2^e\_sk, 2^e\_sk)-isogeny from A₀, returning `(A_pk, sk)`.
- `commit(sk)`: a commitment isogeny that does not backtrack against the secret key.
- `challenge(φ_com)`: a challenge isogeny extending the commitment, and its codomain A\_chl.
- `verify(pk, A_chl, kernels, degree=None, method='standard')`: `verify_isogeny` from `pk` to `A_chl`.
- `verify_isogeny(A, B, kernels, degree=None, method='standard', primitive=True)` (static): whether the kernel blocks give a primitive isogeny A → B of the stated degree. `method='no_products'` also rejects chains through elliptic products.
- `isogeny_from_kernels(A, kernels, check=True)` (static): the composite of the kernel blocks.
- `is_primitive(ψ, strict=False)` (static): whether ψ does not factor through \[2\].

## sqisign2\_toy.py

`DirectResponseSQIsign2(iko, e_sk, e_com, e_chl)` is `SQIsign2` with the direct response φ\_rsp = φ\_chl ∘ φ\_com ∘ φ̂\_sk. It is insecure and only for testing the pipeline.

- `respond(sk, com_secret, φ_chl)`: the direct response.
- `verify(pk, A_chl, kernel_gens)`: `SQIsign2.verify` on one block.
- `recover_secret_key(φ_com, φ_chl, φ_rsp)`: recovers the secret key from one transcript, showing the leak.

## tests

The tests are scripts in `isogeny22/tests/`. Pass `quick` for a short run; `tests/run_all.py [quick]` runs them all.

| File | What it checks |
| --- | --- |
| `test_isogenies.py` | Each (2,2)-step type, on divisors of every shape |
| `test_infinity.py` | Divisors supported at infinity |
| `test_chain.py` | Isogeny chains |
| `test_dual.py` | Duals of every map type |
| `test_surface_functions.py` | Weil pairings, torsion bases, division points, isomorphisms |
| `test_support.py` | `support` and `positive_support` |
| `test_iko_conversion.py` | `isogeny_to_matrix` and `matrix_to_isogeny` |
| `test_klpt2.py` | KLPT² and its building blocks |
| `test_sqisign2.py` | The SQIsign2 protocol and verification |

`third_party/richelot_aux.py` is kept as the reference for `test_isogenies.py`.
