Run `python -m unittest discover -v -s nesting/tests` from the repository root with NumPy and SciPy installed.

* test_audit.py checks exact hypergeometric tails by enumeration, sibling counts by explicit pairs, size matching and the inclusive 90% boundary.
* test_extra.py checks candidate exclusions and the shared set of held-out pairs.
* test_common.py checks shared weights for three methods and agreement with pairwise estimates.
