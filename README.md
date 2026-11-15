# iHaar — integrated-Haar wavelet collocation with fast tensor solvers

Repository: https://github.com/mossaiby/iHaar

## Citing
If you use this code, please cite the accompanying paper (reference to be added on publication) and the
software release:

> F. Mossaiby, *iHaar: integrated-Haar (quadratic-spline) collocation with fast tensor solvers*, version 1.2,
> https://github.com/mossaiby/iHaar, GitHub release v1.2.

GitHub's "Cite this repository" button uses `CITATION.cff`. The version used for the paper is the tag `v1.2`.

```
git clone https://github.com/mossaiby/iHaar.git
cd iHaar
```

Code, tests and reproduction scripts for the manuscript submitted to *Computational Mechanics*
(`paper/submission_cm/`).

## Layout
```
ihaar/core.py        three-term identity (Theorem 1): D2 = A^{-1} L, D1, boundary vectors;
                     4th-order correction; fast diagonalization (GEMM) and DCT solvers;
                     spline reconstruction for Gauss-quadrature error norms
ihaar/phasefield.py  SAV-BDF1/BDF2 Allen–Cahn and Cahn–Hilliard (2D/3D, Neumann, uniform)
ihaar/elasticity.py  plane-strain collocation on graded tensor grids (Dirichlet), Williams corner field,
                     FDM-block-preconditioned GMRES, Haar-detail indicator, Dörfler marking
ihaar/fem_q2.py      reference Q2 (biquadratic) FEM on tensor grids, for comparison
ihaar/elasticity_bc.py  mixed Dirichlet/traction edges (extended unknowns, traction rows,
                     traction-traction corners, Neumann-closure FDM preconditioner)
ihaar/composite.py   local refinement by nested composite patches (Poisson), each patch solved by FDM
tests/               unit/verification tests (identity vs classical HWCM matrices, symmetry,
                     mass, energy decay, exact-field checks, DCT == eigenbasis)
experiments/run_all.py     every table/figure: E1 verification/cost, E2 elasticity (Dirichlet),
                           E3 Allen–Cahn circle, E4/E5 Cahn–Hilliard 2D/3D, E7 traction BCs,
                           E7b traction on graded grids, E8a–E8d sharp interfaces (resolution, AC star,
                           thin-interface CH, plain vs stabilized SAV), E8fig figures,
                           E9 FD/compact/spectral comparison, E10 Q2 FEM comparison (direct and
                           CG+FDM solvers), E11 spectrum on random graded grids, E12 FDM vs Bartels-Stewart,
                           E13 Q2 with AMG (needs `pip install pyamg`), E14 3D accuracy,
                           E15 stabilization study (staged), E16 adaptivity vs oracle, E17 adversarial grids
                           and safeguard cost, E18 local refinement by composite patches,
                           env (machine/timing metadata), E6 timing
requirements.txt / requirements-gpu.txt   dependencies (GPU file adds CuPy)
experiments/make_tables.py  LaTeX tables generated from results/*.json -> paper/tables/
experiments/make_figures.py figure panels generated from results/ -> figures/panels/
paper/manuscript_cm.tex    the article (Springer Nature template sn-jnl.cls in tools/sn/), built by
                           `python paper/tools/make_cm.py` from
                           tools/cm_front.tex (front matter, method), tools/paper_body.py (results),
                           tools/cm_appendix.tex (appendices),
                           tools/cm_references.tex (references, Springer basic style)
paper/supplementary_cm.tex its Supplementary Material = Online Resource 1 (proofs: Part A; tables S1-S27: Part B),
                           built by `python paper/tools/make_supplement_cm.py`
paper/submission_cm/       self-contained submission (tables inlined, figures, cover letter, ESM_1.tex,
                           latex_source.zip with the LaTeX sources, figures and sn-jnl.cls for upload),
                           built by `python paper/tools/make_submission_cm.py`
paper/manuscript.tex, paper/manuscript_lean.tex   earlier full and lean drafts; sources of the
                           statements, proofs, body text and bibliography used by the build scripts
paper/supplementary.tex    Part A source (statements and proofs), built by `python paper/tools/make_supplement.py`
```

## Reproduce (CPU)
```
pip install -r requirements.txt
for t in tests/test_*.py; do python $t; done
python experiments/run_all.py            # ~25 min on one core (E8c alone ~8 min, needs ~3 GB RAM)
# commands are limited to a few minutes in some environments; long runs can be split:
#   E15: --only E15_init_0.004_384, E15_ref_0.004_384, E15_dt1_0.004_384, E15_dt8_0.004_384, E15_dt32_0.004_384
# --only E8c_stage0, E8c_stage1, E8c_stage2, then E8c_finalize and E8fig
python experiments/make_tables.py
python experiments/make_figures.py      # individual figure panels -> figures/panels/
python paper/tools/make_supplement.py && python paper/tools/make_cm.py && python paper/tools/make_supplement_cm.py && python paper/tools/make_submission_cm.py
cd paper/submission_cm && latexmk -pdf manuscript.tex ESM_1.tex    # sn-jnl.cls is copied into the folder
```
`cleanup.ps1` removes LaTeX build files and Python caches.

## GPU runs
On a machine with an NVIDIA GPU (check with `nvidia-smi`):
```
cd iHaar
pip install -r requirements-gpu.txt          # CUDA 13.x; edit to cupy-cuda12x / cupy-cuda11x for older toolkits
python tests/test_gpu.py                     # CPU vs GPU agreement; must print "ALL OK"
python experiments/run_all.py --only E6 --gpu   # writes results/E6_gpu.json (fp64 + fp32, GPU name, CUDA, CuPy)
python experiments/make_tables.py            # fills the GPU columns of Table "perf" and replaces the TODO sentence
```
then rebuild the paper as above.
`make_tables.py` writes `paper/tables/gpu_note.tex`. While `results/E6_gpu.json` is missing it contains
the red TODO; once the file exists it is a sentence naming the GPU model and the CUDA and CuPy versions.

## AMG baseline for the FEM comparison
```
pip install -r requirements.txt   # includes pyamg
python experiments/run_all.py --only E13
python experiments/make_tables.py      # replaces the AMG TODO sentence in the paper
```
