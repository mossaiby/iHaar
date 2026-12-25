# Argument sheet for main.tex (2026-12-25)

**Problem.** Phase-field equations need grids that resolve an interface of width ~ eps, and an implicit
treatment of a stiff second- or fourth-order operator at every time step.

**Gap.** The Haar wavelet collocation method (HWCM) is simple, but in 2D it is solved as one dense
N^2 x N^2 system. Fast diagonalization would remove that cost, but it needs a real spectrum, which was not
known for this operator on graded grids. Large phase-field runs with HWCM do not exist.

**Contribution.**
1. Nodal form of HWCM; real, distinct, nonpositive eigenvalues on every grid. So every constant-coefficient
   implicit operator of a phase-field step is positive and inverted by two transforms.
2. One time scheme for all models: linearly implicit variable-step BDF2 with the exact Jacobian, solved by GMRES
   preconditioned with (1). Allen-Cahn, Cahn-Hilliard, and Cahn-Hilliard with degenerate mobility and
   logarithmic potential (log-free flux). Exact discrete mass.
3. Runs down to eps = 0.001 on 4096^2 (16.8 million unknowns).
4. What the grid must resolve: eps/h of about 4. On coarser grids drops become square (they still
   merge at eps/h = 1.3; checked to tau = 1e8), on very coarse grids (eps/h = 0.1) the pattern freezes, and
   the energy does not reveal it.

**Main message.** One operator, one spectrum, one time scheme: enough to take phase-field computations
to thin interfaces, provided eps/h is about 4.

| example | question | kind | reference |
|---|---|---|---|
| 1 Poisson-type | order and cost of the solver, uniform and graded | verification | manufactured |
| 2 smooth phase fields | order of the scheme in time and space, three models | verification | fine solution |
| 3 planar interface | what each operator and grid grading buys | verification | tanh profile |
| 4 shrinking circle | does the scheme move interfaces correctly | verification | sharp-interface law |
| 5 drops, eps = 0.0183 and 0.01 | published case; which eps/h is enough | verification | Gomez et al. 2008; finer grids |
| 6 drops, eps = 0.001 | does it scale to thin interfaces | demonstration | scaling with t/eps^2 |
| 7 seeded separation | does a frozen pattern in the literature come from the grid | verification | resolved run |

**Limitations.** Rectangles only. Energy decay observed, not proved. Mass exact for degenerate mobility on
uniform grids only. GMRES iterations grow in late coarsening. The 4096^2 run has no finer grid as a check.

**Removed on 2026-12-25** (kept in git, last in commit 6816399): elastostatics (Examples 2, Q2 and AMG
comparison, adaptivity, composite patches), because it shares only the 1D operator with the rest, has no time
stepping, and needs its own model, solver and reference solutions; SAV-BDF2, replaced by the one scheme; the
Allen-Cahn star, the surfaces, CH with eps = 0.0015 and the 3D slices, which repeat what Examples 3 to 6 show.

**Comparison of time schemes** (Example 5): the stored runs of generalized-alpha and of the stabilized linear
BDF2 scheme are compared with the adopted scheme at eps = 0.01 (cost only; different tolerances and random
numbers). They were not repeated. The 4096^2 case is run with the adopted scheme only.
