# The magnetic Neumann disk under deformation

**Daniel Duncan** · Independent Researcher · ORCID [0009-0007-4983-5980](https://orcid.org/0009-0007-4983-5980) · [Research website](https://danielduncanresearch.com/)

[![Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24760329.svg)](https://doi.org/10.5281/zenodo.24760329) · [CC BY 4.0](LICENSE)

**Keywords** · Magnetic Neumann Laplacian, reverse Faber–Krahn inequality, ellipses, shape variation, spectral geometry, spectral theory, shape optimization, eigenvalue inequalities, Dirichlet-to-Neumann map, ball arithmetic

[Paper (PDF)](magnetic-reverse-fk.pdf) · [LaTeX source](magnetic-reverse-fk.tex) · [Verification files](anc/README.txt)

## Abstract

The lowest magnetic Neumann eigenvalue of a disk changes angular momentum as the field increases. I compute its second shape variation through these crossings by expressing the radial Dirichlet-to-Neumann values as a rational recursion. The second variation is strictly negative in every Fourier mode of order at least two and controls the H<sup>1/2</sup> norm once translations are removed. The disk is also the strict global maximizer among ellipses of the same area at every positive field. This comparison uses variational trial functions on the disk, in a curved boundary strip, and near the tip of the ellipse. Exact rational arithmetic and interval bounds cover the parameter ranges between these constructions.

## Main results

**Theorem 1 (Local maximality along ellipses).** For each B &gt; 0, s = 0 is a strict local maximum of Λ<sub>B</sub>(s) = λ(B, E<sub>s</sub>). Every angular branch that is active at s = 0 has negative second derivative along this family. At a disk crossing the second derivative of Λ<sub>B</sub> is the smaller of the two branch derivatives of order two.

**Theorem 2 (Coercivity across all Fourier modes).** For each B &gt; 0 there is c<sub>*</sub>(B) &gt; 0 such that, for every smooth, mean-zero, 2π-periodic h with a<sub>1</sub> = b<sub>1</sub> = 0, the eigenvalue along ρ<sub>ε</sub><sup>2</sup> = 1 + 2εh has a second derivative at zero and

(d<sup>2</sup>/dε<sup>2</sup>) λ(B, Ω<sub>ε</sub>)|<sub>ε=0</sub> ≤ −c<sub>*</sub>(B) ∑<sub>k ≥ 2</sub> k(a<sub>k</sub><sup>2</sup> + b<sub>k</sub><sup>2</sup>).

**Theorem 3 (Global maximality among ellipses).** For every B &gt; 0 and every s &gt; 0, λ(B, E<sub>s</sub>) &lt; λ(B, D<sub>1</sub>).

## Reproducing the verification

Python 3.11 or newer and `python-flint` 0.9.0. The recorded verifier used CPython 3.14.

```sh
python -m pip install python-flint==0.9.0
```

Run from the repository root.

```sh
cd anc
OMP_NUM_THREADS=1 python -B -I verify_all_independent.py
python -B -I crossing_check.py
```

In PowerShell, set `$env:OMP_NUM_THREADS = "1"` before running `python -B -I verify_all_independent.py`. The recorded packaged run ended with `All 8 verification sections passed in 500.71s.` The crossing script prints the first 26 crossing enclosures and the first one-sided elliptic curvatures.

## Repository contents

| File | Contents |
| --- | --- |
| [magnetic-reverse-fk.pdf](magnetic-reverse-fk.pdf) · [magnetic-reverse-fk.tex](magnetic-reverse-fk.tex) | Manuscript and LaTeX source |
| [anc/verify_all_independent.py](anc/verify_all_independent.py) | Recomputes the algebraic and interval bounds and checks the covers used in Theorems 1–3 |
| [anc/crossing_check.py](anc/crossing_check.py) | Direct check of disk crossings and sample elliptic curvatures |
| [anc/certificates/](anc/certificates/) | Six compressed certificates for the crossing, local, and global checks |
| [anc/README.txt](anc/README.txt) | Detailed verification instructions |

## Citation

Cite the [Zenodo version of the manuscript](https://doi.org/10.5281/zenodo.24760329). Verification code and data are also covered by [CC BY 4.0](LICENSE).

```bibtex
@misc{duncan2026magneticdisk,
  author       = {Duncan, Daniel},
  title        = {{The magnetic Neumann disk under deformation}},
  year         = {2026},
  month        = dec,
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.24760329},
  url          = {https://doi.org/10.5281/zenodo.24760329},
  keywords     = {Magnetic Neumann Laplacian, reverse Faber–Krahn inequality, ellipses, shape variation, spectral geometry, spectral theory, shape optimization, eigenvalue inequalities, Dirichlet-to-Neumann map, ball arithmetic},
  copyright    = {Creative Commons Attribution 4.0 International}
}
```

## Related work by the author

[Connected isospectral polygons with different torsional rigidity](https://github.com/Vexpatrix/isospectral-torsion)
