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

Code, tests and reproduction scripts for the manuscript submitted to *Engineering with Computers*
(`paper/main.tex`).

## Layout
```
ihaar/core.py        three-term identity (Theorem 1): D2 = A^{-1} L, D1, boundary vectors;
                     4th-order correction; fast diagonalization (GEMM) and DCT solvers;
                     spline reconstruction for Gauss-quadrature error norms
ihaar/bdf2.py        the time scheme of the paper for Allen–Cahn and Cahn–Hilliard (linearly implicit
                     variable-step BDF2, exact Jacobian, preconditioned GMRES), uniform and graded grids
ihaar/degenerate.py  the same scheme for degenerate mobility and logarithmic energy (LinJacLogCH), and two
                     earlier integrators kept for comparison (generalized-alpha, stabilized linear BDF2)
ihaar/gpu_dct.py     cosine transform on the GPU, built on the real FFT

not used in the current paper (earlier drafts):
ihaar/phasefield.py  SAV-BDF1/BDF2 Allen–Cahn and Cahn–Hilliard (2D/3D, Neumann, uniform)
ihaar/elasticity.py  plane-strain collocation on graded tensor grids (Dirichlet), Williams corner field,
                     FDM-block-preconditioned GMRES, Haar-detail indicator, Dörfler marking
ihaar/fem_q2.py      reference Q2 (biquadratic) FEM on tensor grids, for comparison
ihaar/elasticity_bc.py  mixed Dirichlet/traction edges (extended unknowns, traction rows,
                     traction-traction corners, Neumann-closure FDM preconditioner)
ihaar/composite.py   local refinement by nested composite patches (Poisson), each patch solved by FDM
tests/               unit/verification tests (identity vs classical HWCM matrices, symmetry,
                     mass, energy decay, exact-field checks, DCT == eigenbasis)
experiments/paper_runs.py   phase-field examples 2 to 7 of the paper -> results/P_*.json, results/E19_P_*.json
experiments/degenerate_ch.py  the 4096^2 run of Example 6 and the runs of the two earlier integrators
experiments/paper_figs.py   their CSV data, field images and tables -> paper/Figures/, paper/tables/p_*.tex
experiments/run_all.py     Example 1 (E1, E11, E12, E14, E17) and the examples of earlier drafts: E1 verification/cost, E2 elasticity (Dirichlet),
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
experiments/make_figures.py figure panels generated from results/ -> figures/panels/;
                           (earlier drafts)
experiments/export_plot_data.py  CSV data of the spectrum and Example 1 -> paper/Figures/data/
paper/main.tex, main.bib    the article (Springer Nature template sn-jnl.cls, sn-mathphys-num.bst)
paper/main_supplement.tex   its Supplementary Material = Online Resource 1 (proofs: Part A; Tables S1-S13:
                           Part B)
paper/notes.md, notation.md  argument sheet and notation of the article
paper/Figures/             the article's figures: gnuplot scripts (*.plt, common.gp, run
                           `gnuplot -e "fmt='pdf'" X.plt` there), TikZ schematics (*.tex, pdflatex),
                           and the PDFs
paper/tools/make_submission_ewc.py  builds paper/submission_main/ from main.tex and main_supplement.tex:
                           self-contained, tables inlined, with figures, cover letter and zip files
                           (earlier versions of the article, with elastostatics, are in the git history,
                           last in commit 6816399)
```

## Reproduce (CPU)
```
pip install -r requirements.txt
for t in tests/test_*.py; do python $t; done
python experiments/run_all.py            # ~25 min on one core (E8c alone ~8 min, needs ~3 GB RAM)
# phase-field examples of the paper (CPU; the 256^2 and 512^2 drop runs take 5 to 70 min each)
python experiments/paper_runs.py time
for m in AC CH dCH; do python experiments/paper_runs.py space --model $m; done
python experiments/paper_runs.py interface; python experiments/paper_runs.py circle
for N in 64 128 256; do python experiments/paper_runs.py drops --eps e018 --N $N; done
for N in 128 256 512; do python experiments/paper_runs.py drops --eps e010 --N $N; done
python experiments/paper_runs.py seed --N 100
# commands are limited to a few minutes in some environments; long runs can be split:
#   E15: --only E15_init_0.004_384, E15_ref_0.004_384, E15_dt1_0.004_384, E15_dt8_0.004_384, E15_dt32_0.004_384
# --only E8c_stage0, E8c_stage1, E8c_stage2, then E8c_finalize and E8fig
python experiments/make_tables.py
python experiments/make_figures.py      # individual figure panels -> figures/panels/
python experiments/export_plot_data.py && python experiments/paper_figs.py
cd paper/Figures && for f in *.plt; do gnuplot -e "fmt='pdf'" $f; done && cd ../..
cd paper && latexmk -pdf main.tex main_supplement.tex && cd ..
```
`cleanup.ps1` removes LaTeX build files and Python caches.

## GPU runs
On a machine with an NVIDIA GPU (check with `nvidia-smi`):
```
cd iHaar
pip install -r requirements-gpu.txt          # CUDA 13.x; edit to cupy-cuda12x / cupy-cuda11x for older toolkits
python experiments/paper_runs.py seed --N 2048 --gpu                          # Example 7
python experiments/degenerate_ch.py --case lj_eps001 --N 4096 --noise-N 2048 --gpu  # Example 6, about 4 days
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
