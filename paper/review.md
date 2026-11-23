# Review of the Computational Mechanics manuscript (manuscript_cm.tex), 2026-11-23

Whole-manuscript review following the paper-draft skill (story, order, logic, relevance,
consistency, honesty), then the house-format gaps. Line numbers refer to `manuscript_cm.tex`.

## 1. Story and fit to the journal

- The paper makes four contributions: the spectral theorem, phase-field solvers, adaptive
  elastostatics and composite patches. The theorem is the core. The two applications compete
  for space, and composite patches (Section 6.3) is a Laplace-only demonstration that the paper
  itself calls "remains to be done". For a mechanics journal, the elastostatics part should
  carry the story. Phase field (Allen-Cahn, Cahn-Hilliard) is not mechanics as presented: no
  phase-field fracture, no elasticity coupling, and no mechanics references.
- The introduction states the gap (no spectral guarantee for nodal HWCM on graded grids), but
  it does not say why a mechanics reader needs fast solvers on graded grids. Corner
  singularities, boundary layers and thin interfaces are the motivation, and they appear only
  in Section 6.
- Literature gaps for this audience:
  - adaptive wavelet methods: Cohen-Dahmen-DeVore; Vasilyev's adaptive wavelet collocation
  - adaptive IGA collocation: THB-splines, LR-splines
  - phase-field fracture, the mechanics use of phase field
  - classical FDM/MDA on non-uniform grids beyond Lynch et al.

  The comparison table claims "to the best of our knowledge" without these.

## 2. Order and definitions (symbols used before or without definition)

- `d` has two meanings: the distance to the interface (l.211) and the dimension in
  `O(N^d log N)` (l.201, l.518). `d_k` is a third symbol (Appendix A).
- `r` has two meanings: the SAV variable (Appendix B) and the radius in `u = r^{2/3} sin(2θ/3)`.
- `θ` has two meanings: the Dörfler parameter (Algorithm 3) and the polar angle (l.390).
- `L` has two meanings: the difference matrix (eq. 1) and the number of patch levels (l.381).
- `b` and `b̄` stand for the boundary vector and the scaled nonlinearity.
- `u` is the scalar unknown and also the x-displacement ("u and v are coupled", l.229).
- `U` is a vector in 1D and a matrix in 2D.
- Not defined in the main text:
  - `h` in (4), meaning the uniform cell width
  - `e`, the boundary vector
  - `N`, which is used before the grid is introduced
  - `E`
  - `ξ` and `E_{1,h}` (Table 2; the appendix writes `E_1`)
  - `C`
  - `S`, the stabilization: first used at l.220 and only defined in Appendix B
  - `[[·]]` (jump)
  - `DOF`
- Elastostatics has no governing equations. The Navier equations, the plane-strain
  constitutive law, `E`, `ν` and the traction operator `σn = t` are never written. The
  phase-field equations are given only inline (l.209). For a mechanics journal, the model
  should be displayed and numbered, separate from the discretization and the solver.
- The algorithms are numbered by hand in the order 1, 3, 2. Algorithm 2 sits in Appendix B,
  but Algorithm 3 appears earlier in the main text.

## 3. Logic and consistency with the tables

- l.220: "with S=0 … |u| around 30 to 70". Table S25 (`t_sav_stab`) gives max|u_h| = 77.3 and
  122.6. The text contradicts the table.
- Three different bounds are given for the same run: "|u| ≤ 1.04" (l.221), "below 1.03"
  (l.461) and "at most 2.8 %" (l.483). They are probably different runs, but the text should
  say which run each number belongs to.
- The Q2 comparison (l.356-363) reports a 3.6× time gain with assembly and 1.1× without. So
  the time gain mostly measures the Q2 assembly code. Either drop the time claim or state that
  assembly is unoptimized Python. The abstract's "a quarter of the unknowns" comes from one
  benchmark and should say so.
- "For nonlinear time-dependent problems no stability results are available" (l.61) has no
  citation.
- "Widely used in engineering" (abstract, l.53) is vague.
- The theorem says "distinct"; the abstract and conclusions say "simple". Pick one.
- The method has five names: HWCM, nodal HWCM, IHWC (Fig. 9, Table 2), "the method" and
  "collocation". Use one name for the method.

## 4. Relevance and repetition

- The same list of contributions appears in the abstract, at the end of the introduction and
  in the conclusions, almost word for word.
- "The theorem says the solver is defined, not accurate" is stated three times (l.158, l.292,
  conclusions).
- Sections 7 (guidelines) and 8 (limitations) partly repeat Section 6.6 ("when not to use").
- The Results paragraphs are crowded with numbers. The checker flagged 11 sentences with 3 to
  11 numbers each, which belong in tables and figures.
- 28 sentences are over 30 words; the abstract has one of 64 words.

## 5. Honesty

- Proven results and observations are kept apart well in Section 8. Two exceptions:
  - "backward stable" in the abstract and conclusions is an observation, and the wording
    should say so ("was backward stable in all our tests").
  - "the indicator … followed the true error closely" needs a pointer to Table S16.
- All examples are verification: manufactured, exact or reference solutions. None is
  validated against experiments. This is fine, but say so.

## 6. Format (house style vs. current file)

| Item | Now | House rule |
|---|---|---|
| fonts | `stix` + `amsfonts` | `stix2[lcgreekalpha]` + `zi4`, no amsfonts |
| bibliography | hand-written `\bibitem` (cm_references.tex) | `.bib` + `sn-mathphys-num` |
| theorem env | Theorem 1, Result (Supplement) | prose + numbered equations, unless allowed |
| figures | 35 matplotlib panels, Type 3 fonts | gnuplot `.plt` (graphs), STIX font |
| floats | `[t]` | no placement option, in paragraph flow |
| spelling | mixed (neighbouring, colour, analysed / -ize) | American |
| line numbers | none | `lineno`, `\modulolinenumbers[5]` |
| blank lines | 0 before sections | 2 before `\section`, 1 before `\subsection` |
| labels | `tab:`, `thm:` | `table:`, CamelCase |
| units | `0.7~s` | `$0.7\unit{s}$` |
| inline math | many relations inline | display and number them |
| source | generated by make_cm.py from manuscript_lean.tex + string patches | one hand-edited main file |
