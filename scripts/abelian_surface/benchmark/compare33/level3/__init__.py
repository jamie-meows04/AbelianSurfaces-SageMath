r"""
Vendored SageMath package of Decru and Kunzweiler, "Abelian surfaces in
Hesse form and explicit isogeny formulas" (arXiv 2601.05922; MIT licence,
see ``LICENSE``), from https://github.com/sabrinakunzweiler/level-3-arithmetic.

Changes: relative imports instead of ``sys.path.append(".")``;
``isogeny_chain_dim2.sage`` converted to ``isogeny_chain_dim2.py`` (``^`` to
``**``, and :func:`translate_to_Hessian` reads the curves off the basis
instead of the globals ``E1``, ``E2``).
"""
