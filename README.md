# The magnetic Neumann disk under deformation

Daniel Duncan

The [paper](magnetic-reverse-fk.pdf) computes the second shape variation of the lowest magnetic Neumann eigenvalue of a disk and proves that the disk strictly maximizes this eigenvalue among equal-area ellipses at every positive field. The [LaTeX source](magnetic-reverse-fk.tex) includes the figures and bibliography.

The [verification files](anc/README.txt) contain the interval verifier, six compressed certificates, and a separate calculation of the disk crossings. Use Python 3.11 or later with `python-flint`. From the repository root, run

```sh
cd anc
OMP_NUM_THREADS=1 python -B -I verify_all_independent.py
python -B -I crossing_check.py
```
