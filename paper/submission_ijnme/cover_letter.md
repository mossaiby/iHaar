[Date]

The Editors
*International Journal for Numerical Methods in Engineering*

Dear Editors,

Please consider the enclosed manuscript, **"Fast solvers on arbitrary grids for Haar wavelet collocation:
sharp-interface phase-field computations and adaptive elastostatics"**, for publication in the
*International Journal for Numerical Methods in Engineering* as a Research Article. It is submitted in Free
Format.

The Haar wavelet collocation method (HWCM) is widely used in engineering, for beams, plates, shells and
functionally graded structures, because it is simple to derive and to program. In two and three dimensions,
however, it is usually solved as one dense system, which limits it to about 64 × 64 cells, graded grids must
be designed by hand, and the accuracy is limited to second order. The manuscript removes these limitations
with new numerical methodology, rather than a new application of an existing method:

- **Reformulation.** Written in nodal values, HWCM is midpoint quadratic-spline collocation. An exact
  three-term identity replaces the dense HWCM integration matrices by two tridiagonal matrices.
- **Analysis.** We prove that the resulting second-derivative operator has real, simple and nonpositive
  eigenvalues on *every* strictly increasing grid. Fast diagonalization, which reduces tensor-grid problems
  to a few dense matrix products that run efficiently on CPUs and GPUs, is therefore always well defined,
  including on graded and adaptively refined grids. Its floating-point behaviour is tested separately on
  random and adversarial grids, with an inexpensive safeguard. On uniform grids, a correction at no extra
  cost gives fourth-order accuracy for zero-flux conditions.
- **Adaptive elastostatics.** Refinement driven by the Haar detail coefficients recovers the optimal
  convergence rate at corner singularities in plane elastostatics of compressible materials with traction
  boundaries. Truly local refinement is shown to be compatible with the fast solver through nested
  composite patches.
- **Phase-field computations.** Mass-conserving Allen–Cahn and Cahn–Hilliard schemes that satisfy a
  modified-energy law and resolve interfaces with about four nodes across the transition layer, in two and
  three dimensions.
- **Comparison with finite elements.** On identical grids, the method needed about a quarter of the unknowns
  of biquadratic finite elements, compared against a sparse direct solver, conjugate gradients with a
  fast-diagonalization preconditioner, and conjugate gradients with algebraic multigrid.

The manuscript states the limits of the method plainly: rectangular domains and compressible materials.

All results are reproducible. The implementation, the tests and the scripts that produce every table and
figure are openly available at https://github.com/mossaiby/iHaar (release v1.2). Proofs and detailed tables
are in the Supplementary Material, uploaded as Supporting Information.

The manuscript is original, has not been published, and is not under consideration elsewhere. I am the sole
author and declare no conflict of interest.

[Suggested reviewers, if requested by the submission system: name, affiliation, e-mail, expertise.]

Sincerely,

Farshid Mossaiby
Department of Civil Engineering, University of Isfahan, Isfahan 81744-73441, Iran
mossaiby@eng.ui.ac.ir
