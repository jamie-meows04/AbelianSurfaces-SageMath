# scripts

Sage code for genus-2 isogeny cryptography.

| Package | Contents |
|---|---|
| `abelian_surface/` | `abelian_surface.py` (base class `AbelianSurface`, type aliases, helpers), `jacobian_g2.py` (class `JacobianG2`: Jacobians of genus-2 curves and their (2,2)-isogenies), `elliptic_product.py` (class `EllipticProduct`: products of elliptic curves and their (2,2)-isogenies), `elliptic_product_point_set.py` (class `EllipticProductPointSet`: their points), `abelian_surface_hom.py` (morphism classes), `third_party/richelot_aux.py` (MIT-licensed copy from Castryck-Decru-SageMath, used by the tests) |
| `klpt2/` | `iko.py` (class `IKO`: the IKO correspondence, matrices ↔ (2,2)-chains), `cdklpt.py` (class `KLPT2`: the KLPT² algorithm of CDKLPT25) |
| `spcsign/` | SPC-Sign (short polarised connections): `spc_sign.py` (class `SPC`: instances, key generation, exhaustive search; `Statement`: the integer quadratic system of a public key; `SPCSign`: key generation, signing and verification), the proof system `voleith_z.py` (class `IntSign`: VOLE-in-the-head over Z), SPC-Sign for (𝓁,𝓁)-walks `spc_ell.py` (class `SPCEll`, `StatementEll`) |
| `g2cgl/` | `cgl2_hash.py` (G2CGL, CDS), `cgl2_attacks.py` (Flynn–Ti, KLPT² collision, Ohashi–Onuki) |
| `tests/` | `test_*.py`, `run_all.py` |

## Installing

`scripts/` is installed as an editable package (`pyproject.toml`). With
Sage's Python, from `scripts/`:

```
python -m pip install -e .
```

After that, `abelian_surface`, `klpt2`, `g2cgl` and `spcsign` import from
any directory, and edits take effect without reinstalling.

## Imports

Modules are imported by package, for example

```python
from sage.all import *
from abelian_surface.jacobian_g2 import JacobianG2
from abelian_surface.elliptic_product import EllipticProduct
from klpt2.iko import IKO
from klpt2.cdklpt import KLPT2
from g2cgl.cgl2_hash import CDSHash
```

Import `sage.all` before the library modules. Test scripts import their
helpers (for example `test_isogenies`) from their own folder.

## Runnable files

Usage and arguments are in each file's docstring.

- `tests/`: `run_all.py`, `test_*.py`
- `spcsign/`: `voleith_z.py`

## Third-party code

Parts of the library are adapted from MIT-licensed code (Castryck-Decru-SageMath and the KLPT2 proof of concept). `THIRD_PARTY_NOTICES.txt` lists which files use which project, and each such file reproduces the licence notice in its header.
