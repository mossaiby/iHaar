[Date]

The Editors
*Computational Mechanics*

Dear Editors,

Please consider the enclosed manuscript, **"Fast solvers on arbitrary grids for Haar wavelet collocation:
sharp-interface phase-field computations and adaptive elastostatics"**, for publication in *Computational
Mechanics* as an Original Paper.

The Haar wavelet collocation method (HWCM) is widely used in computational mechanics, for beams, plates,
shells and functionally graded structures, because it is simple to derive and to program. In two and three
dimensions, however, it is usually solved as one dense system, which limits it to about 64 × 64 cells, graded
grids must be designed by hand, and the accuracy is limited to second order. The manuscript removes these
limitations with new numerical methodology, and applies it to solid mechanics and to phase-field models of
materials:

- **Reformulation.** Written in nodal values, HWCM is midpoint quadratic-spline collocation. An exact
  three-term identity replaces the dense HWCM integration matrices by two tridiagonal matrices.
- **Analysis and fast solvers.** We prove that the resulting second-derivative operator has real, simple and
  nonpositive eigenvalues on *every* strictly increasing grid. Fast diagonalization, which reduces
  tensor-grid problems to a few dense matrix products that run efficiently on CPUs and GPUs, is therefore
  always well defined, including on graded and adaptively refined grids. Its floating-point behaviour is
  tested separately on random and adversarial grids, with an inexpensive safeguard. On uniform grids, a
  correction at no extra cost gives fourth-order accuracy for zero-flux conditions.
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
are in the Supplementary Material, uploaded as Online Resource 1 (ESM_1.pdf). The manuscript is prepared
with the Springer Nature LaTeX template; its sources, figures and the template files are in
latex_source.zip.

The manuscript is original, has not been published, and is not under consideration elsewhere. It contains no
previously published material that requires permission. I am the sole author and declare no competing
interests.

[Suggested reviewers, if requested by the submission system: name, institutional e-mail, affiliation,
expertise. Springer asks for independent reviewers from different countries and institutions.]

Sincerely,

Farshid Mossaiby
Department of Civil Engineering, University of Isfahan, Isfahan 81744-73441, Iran
mossaiby@eng.ui.ac.ir
