Verification for The magnetic Neumann disk under deformation
Daniel Duncan, 2 December 2026

This directory contains six compressed certificates and two Python scripts.
The certificates supply trial coefficients, enclosures to be checked, and
covers of parameter intervals for the curvature and ellipse comparisons.
The main verifier recomputes inequalities and checks coverage. Its fifth
step recomputes the higher Fourier mode bounds for B >= 40 directly.

Requirements: Python 3.11 or newer and python-flint (tested with CPython 3.14 and
python-flint 0.9.0). No other Python packages are required.

Set OMP_NUM_THREADS=1, then run from this directory:

  python -B -I verify_all_independent.py

The script prints an eight-section pass summary. The compact intermediate
field cover consists of 31,860 rectangles, 6,852 field endpoints and 6,851
closed field strips. The other global compact cover checks 18,891
rectangles and 2,228 field intervals.

To reproduce the first 26 crossing enclosures, the three local-bracket
samples and the first one-sided elliptic curvatures by direct hypergeometric
evaluation and norm integration, run:

  python -B -I crossing_check.py
