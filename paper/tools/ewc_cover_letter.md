[Date]

The Editor
*Engineering with Computers*

Dear Editor,

Please consider the enclosed manuscript, **"A fast Haar wavelet collocation method for Allen–Cahn and
Cahn–Hilliard equations on uniform and graded grids"**, for publication in *Engineering with Computers* as an
Original Article.

The Haar wavelet collocation method (HWCM) is widely used in computational mechanics because it is simple to
derive and to program. In two dimensions, however, it is usually solved as one dense system, which limits it to
about 64 × 64 cells. This rules out phase-field computations, where thin interfaces need fine grids and stiff
operators have to be solved in every time step. The manuscript removes this limitation:

- **Analysis and fast solver.** Written in nodal values, HWCM is midpoint quadratic-spline collocation. We prove
  that its second-derivative operator has real, distinct and nonpositive eigenvalues on *every* strictly
  increasing grid. Fast diagonalization is therefore available on arbitrary graded tensor grids.
- **One time scheme for three models.** A linearly implicit, adaptive, second-order scheme with the exact
  Jacobian advances the Allen–Cahn equation, the Cahn–Hilliard equation, and the Cahn–Hilliard equation with
  degenerate mobility and logarithmic free energy. The fast solver serves as its preconditioner.
- **Thin interfaces.** The scheme follows the coarsening of drops with an interface parameter of 0.001 on 4096 ×
  4096 cells over many orders of magnitude in time.
- **A practical warning.** On coarse grids, drops turn into squares although mass is conserved and the energy
  decays. We determine the grid that is needed.

The manuscript states the limits of the method plainly: rectangular domains, and no proof of energy decay.

The implementation, the tests and the scripts that produce every table and figure are openly available at
https://github.com/mossaiby/iHaar. Proofs and detailed tables are in the Supplementary Material, uploaded as
Online Resource 1 (ESM_1.pdf). The manuscript is prepared with the Springer Nature LaTeX template; its sources,
bibliography, figures and the template files are in latex_source.zip.

The manuscript is original, has not been published, and is not under consideration elsewhere. It contains no
previously published material that requires permission. Both authors, Farshid
Mossaiby and Saeed Bahramifar, have approved the submission and declare no competing interests.

[Suggested reviewers, if requested by the submission system: name, institutional e-mail, affiliation,
expertise. Springer asks for independent reviewers from different countries and institutions.]

Sincerely,

Farshid Mossaiby (corresponding author, on behalf of both authors)
Department of Civil Engineering, University of Isfahan, Isfahan 81744-73441, Iran
mossaiby@eng.ui.ac.ir
