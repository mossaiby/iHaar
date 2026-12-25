# Cahn–Hilliard with IHWC: degenerate mobility and logarithmic potential, and cost comparisons with Paper 1 and Paper 2

- **Paper 1:** H. Gómez, V.M. Calo, Y. Bazilevs, T.J.R. Hughes, *Isogeometric analysis of the Cahn–Hilliard phase-field model*, CMAME 197 (2008) 4333–4352.
- **Paper 2:** S. Zhang, M. Wang, *A nonconforming finite element method for the Cahn–Hilliard equation*, JCP 229 (2010) 7361–7372.
- **Code:**
  - Solver: `ihaar/degenerate.py`.
  - Drivers: `experiments/degenerate_ch.py` and `experiments/degenerate_figs.py`.
  - Drop-shape measure: `experiments/ch_anisotropy.py`.
  - Data: `results/E19_*`.
  - Test: `tests/test_degenerate.py`.
- **Hardware:** Ryzen 7 5800U laptop CPU (NumPy) and an RTX 3050 Ti Laptop GPU, 4 GB (CuPy). The two longest runs (ε = 0.001 to t = 10⁻⁴ on 2048² and 4096²) used an RTX 3090 shared with other jobs.
- **LaTeX version:** `reports/latex/report.pdf` covers the same results in more detail.

## 1. Task 1: degenerate mobility and logarithmic potential

### 1.1 Model and its link to Paper 1

We solve the following problem on (0,1)² with homogeneous Neumann conditions:

    u_t = ∇·( M(u) ∇μ ),   μ = F'(u) − ε² Δu,
    M(u) = u(1 − u),
    F(u) = u ln u + (1 − u) ln(1 − u) + 2θ u(1 − u),   θ = 3/2.

**Link to Paper 1.** Paper 1, eq. (10), is c_t = ∇·( c(1−c) ∇( μ* − Δc ) ), with μ* = 3α[ (1/2θ) ln(c/(1−c)) + 1 − 2c ].

- Multiplying our chemical potential by 3α/(2θ) and rescaling time gives exactly their equation, with θ/(3α) = ε²/2 (as stated in the task) and t_Paper1 = ε² t_ours.
- For θ = 3/2 this means α = 1/ε², so:

| our ε | Paper 1 α |
|---|---|
| 0.01 | 10⁴ |
| 0.001 | 10⁶ |
| 0.0183 | 3000 (Paper 1's main example) |

- All times below are in Paper 1's units (t_G), so they can be read directly against Paper 1's figures.
- The free energy is reported as Paper 1 defines it: ∫ F(u) + ½ ε² |∇u|². It matches their Fig. 5 values (E(0) ≈ 0.04 at c̄ = 0.63).

**Differences from Paper 1's set-up.**

- **Boundary conditions:** Paper 1 uses periodic boundary conditions; we use Neumann conditions, which is what the IHWC discretization provides. In the coarsening stage this changes where the drops sit (they may sit on walls), not the statistics.
- **Initial data:** both start from c̄ = 0.63 plus a uniformly distributed perturbation of ±0.05. Paper 1 perturbs the NURBS control variables, while we perturb the nodal values of the grid. The realizations therefore differ, and with them the late-time coarsening pattern.

### 1.2 How the log is handled: the log-free flux

**Why the logarithm is a problem.** In the explicit or linearized schemes used throughout this project, the logarithm causes two difficulties:

1. F'' is singular at u = 0 and u = 1.
2. Any overshoot outside (0,1) makes F' undefined.

**The identity that removes it.** For the mobility M = u(1−u) of this task:

    M(u) F''(u) = u(1−u) [1/u + 1/(1−u) − 4θ] = 1 − 4θ u(1−u).

So the flux M ∇F'(u) = M F'' ∇u = ∇u − 4θ ∇G(u), with G(u) = u²/2 − u³/3, contains no logarithm. The equation becomes:

    u_t = Δu − 4θ ΔG(u) − ε² ∇·( M ∇Δu ).

This is the same PDE, not a regularization. The logarithm appears only in the energy, which is a diagnostic. (This is the classical observation behind the Elliott–Garcke degenerate model.)

**Discretization.**

- **Space:** the fourth-order corrected IHWC Laplacian Δ_h with Neumann conditions (DCT-II eigenvectors).
- **Variable-mobility term:** written with Laplacians only, through the identity

      ∇·( M ∇w ) = ½ [ Δ(Mw) + M Δw − w ΔM ].

  With the symmetric Δ_h, this conserves h² Σ u to round-off: the measured drift is of order 10⁻¹⁴ in the shorter runs and at most 4.2×10⁻¹³ in the longest ones (about 10⁻¹¹ for gen-α, set by its Newton tolerance).
- **Time:** linear, stabilized, semi-implicit, variable-step BDF2. With m = −Δ_h:
  - the linear diffusion Δu is implicit and exact;
  - the constant-coefficient operator S m + A ε² m² (A = max M = 1/4, S = 1.5) is subtracted on the left and added back explicitly;
  - the nonlinear terms are explicit (extrapolated).
- **Cost per trial step:** the implicit operator is diagonal in the DCT basis, so a trial step costs 8 DCTs and pointwise work. There is no Newton iteration, no assembly and no Krylov solver.

**Adaptive steps.** Step-size control follows Paper 1's Algorithm 1:

- A BDF1 solution computed from the same right-hand side gives the error estimate e = ‖u_BDF2 − u_BDF1‖/‖u_BDF2‖.
- A step is rejected if e > tol, and the new step is dt ← 0.9 (tol/e)^{1/2} dt.
- The difference from Paper 1 is tol = 2×10⁻⁵ instead of their 10⁻³. With 10⁻³ this linear scheme lets u overshoot to about −0.1 and 1.1 during spinodal decomposition. Paper 1's fully implicit scheme does not overshoot at tol = 10⁻³.
- As a safeguard, a step that leaves [−b, 1+b] is rejected and the step size is halved. b = 0 in all runs except those at ε = 0.001, where b = 0.05 (Section 1.4).

This linear scheme is one of three time integrators in this report. The others are Paper 1's generalized-α scheme (Section 2.5) and a linearly implicit scheme with the full Jacobian (Section 2.6).

### 1.3 Validation: Paper 1's own case (α = 3000, c̄ = 0.63)

Before running the requested ε values, we reproduced Paper 1's main example (their Figs. 5, 6 and 16) on 64², 128² and 256² grids.

**Free energy against Paper 1's Fig. 5:**

| t | Paper 1 Fig. 5 (read off) | ours 64² | ours 128² | ours 256² |
|---|---|---|---|---|
| 10⁻⁵ | ≈ 0.00 | 0.0058 | 0.0097 | 0.0122 |
| 10⁻⁴ | ≈ −0.02 | −0.0162 | −0.0168 | −0.0187 |
| 10⁻³ | ≈ −0.03 | −0.0369 | −0.0335 | −0.0362 |
| 5×10⁻³ (Paper 1 steady state) | ≈ −0.045 | −0.0411 | −0.0429 | −0.0472 |
| 1.5×10⁻² | — | −0.0494 | −0.0450 | −0.0475 |

**What matches.**

- The decomposition and coarsening sequence of Paper 1's Fig. 6 is reproduced: separation at t ≈ 2–8×10⁻⁶, drops coarsening through 10⁻⁴, and a few large drops by 3×10⁻⁴.
- Snapshots: `reports/figures/dlc_snap_A3000.png`.
- The energy levels agree to within the spread caused by the different random realizations.

**Where the energies differ.**

- Our separation is slightly later than Paper 1's. We attribute this to the different noise: they perturb control variables, we perturb nodal values.
- The late-time energy depends on how many drops survive in a given realization, so the 64²/128²/256² differences after 10⁻³ are realization effects, not discretization error.
- The 64² grid (ε/h = 1.2) is under-resolved: it shows bound-rejections and an overshoot to u = 0.011–0.999. From 128² on, u stays in [0.06, 0.94], close to the binodal values of the logarithmic potential.

**Bounds and mass.** u stayed inside (0,1) at every accepted step, and the mass drift was below 3×10⁻¹⁴ in every run.

### 1.4 Requested cases: ε = 0.01 and ε = 0.001

Both cases start from c̄ = 0.63 ± 0.05, like Section 1.3. Times are in Paper 1's units (t_G = ε² t), so ε = 0.01 is Paper 1's equation with α = 10⁴ and ε = 0.001 is α = 10⁶. In these units the dynamics scale like ε⁴ (like ε² in the task's own time t, since the fastest spinodal mode grows at a rate ∝ 1/ε²): everything at ε = 0.001 happens about 10⁴ times earlier in t_G than at ε = 0.01, and ε = 0.01 is about 11 times earlier than α = 3000. The runs confirm this: E first reaches −0.0187 at t_G = 1.26×10⁻⁴ (α = 3000), 1.17×10⁻⁵ (ε = 0.01) and 1.16×10⁻⁹ (ε = 0.001).

**ε = 0.01 (α = 10⁴).** Resolution needs ε/h ≳ 2.5, so N ≥ 256 (Section 1.5 gives the reason for this limit).

| run | ε/h | t reached | steps | rejected | wall | E(10⁻⁵) | E(10⁻⁴) | E(10⁻³) | E(5×10⁻³) | E(10⁻²) |
|---|---|---|---|---|---|---|---|---|---|---|
| linear, 128², CPU | 1.3 | 4×10⁻² | 243,678 | 163,792 | 881 s | −0.0196 | −0.0363 | −0.0471 | −0.0529 | −0.0529 |
| linear, 256², CPU | 2.6 | 10⁻² | 86,149 | 1,194 | 618 s | −0.0184 | −0.0370 | −0.0478 | −0.0522 | −0.0524 |
| linear, 512², GPU | 5.1 | 10⁻² | 92,338 | 1,022 | 984 s | −0.0187 | −0.0345 | −0.0450 | −0.0495 | −0.0518 |
| gen-α, 128², CPU | 1.3 | 5.2 (stationary) | 1,494 | 597 | 1,337 s | −0.0193 | −0.0367 | −0.0473 | −0.0520 | −0.0520 |
| gen-α, 256², CPU | 2.6 | 7.6×10⁻³ | 1,286 | 526 | 3,600 s | −0.0187 | −0.0374 | −0.0475 | −0.0514 | — |
| gen-α, 512², GPU | 5.1 | 2.4×10⁻⁴ | 816 | 330 | 2,400 s | −0.0183 | −0.0376 | — | — | — |

- Spinodal decomposition happens at t_G ≈ 10⁻⁶–10⁻⁵, about ten times earlier than at α = 3000, and coarsening follows the same sequence (`reports/figures/dlc_snap_eps01.png`).
- The energies of the three grids agree to within 0.003 up to 10⁻²; the remaining spread is the realization effect of Section 1.3.
- u stays in (0,1) at every step: [0.023, 0.999] on 256² and [0.002, 0.99995] on 512². Mass drift is below 2×10⁻¹⁴ for the linear scheme and 2×10⁻¹¹ for gen-α (Newton tolerance).
- The linear scheme's Δt plateaus at about 10⁻⁷ after t ≈ 10⁻³ (`reports/figures/dlc_dt_eps.png`), ten times smaller than at α = 3000. That matches the ε⁴ speed-up of the dynamics, so the number of steps per stage of coarsening is about the same, while the grid needed grows like 1/ε². The 128² run, which is under-resolved, also rejects 40% of its trial steps (bound safeguard and error control).
- The gen-α run (Paper 1's time marching, Section 2.5) gives the same energies as the linear scheme on the same grid (−0.0473 against −0.0471 at 10⁻³) and becomes stationary: it runs to t = 5.2 in 1,494 steps, with Δt growing to 4.
- That stationary state is not the physical one. It still holds three squarish drops of unequal size, with E = −0.0520 from t ≈ 0.03 on, while the linear scheme on the same grid coarsens to a single drop with E = −0.0551 at t = 4×10⁻². We read it as grid pinning at ε/h = 1.3 (Section 1.5).

**ε = 0.001 (α = 10⁶).** This needs N = 1024 even for ε/h = 1. We ran it on 1024², 2048² (4.2 million unknowns) and 4096² (16.8 million unknowns). The 4096² run is the main result; the other two serve as grid checks and for comparing the integrators. All runs are on the GPU.

| run | ε/h | t reached | steps | rejected | wall | E(10⁻⁹) | E(10⁻⁸) | E(10⁻⁷) | E(8.2×10⁻⁷) | E(3.9×10⁻⁶) | E(10⁻⁴) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| linear, 1024², b = 0 | 1.0 | 3.4×10⁻⁶ | 27,534 | 20,788 | 1,800 s | −0.0184 | −0.0363 | −0.0473 | −0.0526 | — | — |
| linear, 1024², b = 0.05 | 1.0 | 1.0×10⁻⁴ | 74,486 | 50,065 | 4,484 s | −0.0184 | −0.0363 | −0.0473 | −0.0526 | −0.0549 | −0.0571 |
| gen-α, 1024² | 1.0 | 3.0×10⁻⁸ | 1,875 | 861 | 23,887 s | −0.0184 | — | — | — | — | — |
| linear, 2048², b = 0.05 | 2.0 | 8.2×10⁻⁷ | 72,263 | 237 | 18,687 s | −0.0188 | −0.0351 | −0.0462 | −0.0517 | — | — |
| Jacobian, 2048², from 8.2×10⁻⁷ | 2.0 | 3.9×10⁻⁶ | 5,715 | 1,139 | 10,822 s | — | — | — | −0.0517 | −0.0545 | — |
| Jacobian, 2048², from 3.9×10⁻⁶ | 2.0 | 1.0×10⁻⁴ | 20,346 | 5,401 | 84,298 s † | — | — | — | — | −0.0545 | −0.0571 |
| Jacobian, 4096², from t = 0 | 4.1 | 1.0×10⁻⁴ | 56,782 | 14,396 | 360,772 s † | −0.0189 | −0.0352 | −0.0461 | −0.0518 | −0.0544 | −0.0568 |

(† RTX 3090, shared with other jobs. Each Jacobian run on 2048² continues the 2048² run in the row above it, and its counts are its own. Wall times exclude periods when the laptop slept or the run was paused.)

![Snapshots for ε = 0.001 on 4096²](figures/dlc_snap_lj_eps001.png)

- **4096².** u stays in [0.059, 0.936] at every accepted step, and the mass drift is 3.2×10⁻¹³. About 4,600 drops form by t = 10⁻⁹ and then coarsen steadily: 461 are left at 10⁻⁷, 119 at 10⁻⁶, 31 at 10⁻⁵ and 10 at 10⁻⁴.
- **t = 10⁻⁴ is not steady state.** Ten drops remain and the energy is still decreasing. In units of ε the domain is ten times wider than at ε = 0.01, so the ε⁴ scaling, which maps the stages of local coarsening, does not carry over the time at which only one drop is left.
- **1024² is under-resolved.** With b = 0, almost all rejections (20,786 of 20,788) come from the bound safeguard. With b = 0.05 the run reaches 10⁻⁴ in 75 minutes, but u reaches −0.050 and 1.049, two thirds of the trial steps are rejected, and the energy lies below that of the finer grids for most of the run.
- **2048² with the linear scheme.** Δt levels off at 1.1×10⁻¹¹ from t ≈ 2×10⁻⁷ on, whatever the tolerance: this is a stability limit. Reaching 10⁻⁴ would take about 15 days on the laptop, which is why we wrote the Jacobian scheme (Section 2.6).
- **gen-α does not help here.** Its steps are only 3–5 times the linear scheme's during spinodal decomposition, at 110 times the cost per trial step, and from t ≈ 3×10⁻⁹ on Algorithm 1 rejects nearly half of them.

### 1.5 Grid effect on the drop shape

On 1024² and 2048² the late drops are not round: at t = 10⁻⁴ they are rectangles aligned with the grid on 1024², squares with rounded corners on 2048², and circles on 4096². The model is isotropic, so this is a discretization error.

![ε = 0.001 on 1024², 2048² and 4096² at t = 10⁻⁵ and 10⁻⁴](figures/dlc_grid_eps001.png)

We measure it with a₄, the average of cos 4φ weighted by |∇u|², where φ is the direction of ∇u. It is 0 for a circle and 0.98 for a square aligned with the grid. (It should be read only while there are drops, since a straight interface along a grid line also gives 1.)

| ε | grid | ε/h | t | a₄ | drops |
|---|---|---|---|---|---|
| 0.0183 | 64² | 1.2 | 10⁻² | 0.44 | 2 |
| 0.0183 | 128² | 2.3 | 10⁻² | 0.06 | 2 |
| 0.0183 | 256² | 4.7 | 10⁻² | 0.00 | 2 |
| 0.01 | 128² | 1.3 | 10⁻² | 0.70 | 2 |
| 0.01 | 256² | 2.6 | 10⁻² | 0.07 | 3 |
| 0.01 | 512² | 5.1 | 10⁻² | 0.01 | 2 |
| 0.001 | 1024² | 1.0 | 10⁻⁴ | 0.95 | 1 |
| 0.001 | 2048² | 2.0 | 10⁻⁴ | 0.57 | 6 |
| 0.001 | 4096² | 4.1 | 10⁻⁴ | 0.06 | 10 |

![Energy, step size and a₄ on the three grids](figures/dlc_lj_eps001.png)

- **It depends mainly on ε/h.** The likely cause is that the error of the discrete Laplacian depends on direction. When the interface (about 1.8ε wide: 3.7 cells on 2048², 7.3 on 4096²) spans only a few cells, its energy per unit length depends on its orientation, and the drops relax towards the shape that is cheapest on the grid.
- **It grows with time.** On 2048², a₄ rises from 0.15 at 8.2×10⁻⁷ to 0.57 at 10⁻⁴; on 4096² it stays below 0.06.
- **The energy hardly shows it.** The energies on 2048² and 4096² differ by at most 0.7% from 10⁻⁹ to 10⁻⁴ wherever both were recorded, so agreement of the energy alone does not prove that the grid is fine enough.
- **Coarsening differs at late times.** The characteristic length agrees within about 1% up to 5×10⁻⁶, but is larger on 2048² by 6% at 10⁻⁵, 11% at 2×10⁻⁵ and 34% at 10⁻⁴. With 6 and 10 drops left, part of the last difference is chance.
- **Grid needed.** ε/h ≈ 2.5 is the least that keeps the drops round to the eye at the two larger ε, and ε/h ≈ 4 is safe in all our runs. At ε = 0.001, 2048² is good enough for the energy and early coarsening, but the late drop shapes need 4096².

## 2. Computational cost against Paper 1

### 2.1 What Paper 1 spends

Paper 1 reports no wall-clock times. Its cost can be rebuilt from the algorithm and Fig. 16.

**Discretization.** C¹-quadratic NURBS, 64² (α = 3000) or 128² (α = 6000) periodic elements, with about one control variable per element.

**Per time step:** generalized-α (ρ∞ = 0.5) with Newton–Raphson.

- 2–4 Newton iterations per step (their remark).
- Each iteration:
  - assembles the residual and the consistent tangent (3×3 Gauss points per element, 9×9 element matrices);
  - solves with GMRES and a diagonal preconditioner, 30–40 iterations to a relative tolerance of 10⁻⁴;
  - each GMRES iteration costs a sparse mat-vec with 25 non-zeros per row plus the Krylov orthogonalization.
- Rough total: about 3 × [assembly ≈ 2×10³ flops/DOF + 35 GMRES iterations × (50 + ≈ 2·35) flops/DOF] ≈ **1–2×10⁴ flops per DOF per step**.

**Number of steps.**

- Integrating 1/Δt along the step-size curve of their Fig. 16 (lower envelope, read off) gives about:

| t_G | Paper 1 steps |
|---|---|
| 10⁻³ | 330 |
| 5×10⁻³ | 540 |
| 1.5×10⁻² | 590 |

- After the drops have formed, their step size grows to 5×10⁻³ near steady state, and they continue to t = 10¹⁰⁰.

### 2.2 What we spend (α = 3000)

| grid | ε/h | steps to 10⁻³ | steps to 5×10⁻³ | steps to 1.5×10⁻² | rejected (to 4×10⁻²) | ms per trial step (CPU) | wall to 1.5×10⁻² |
|---|---|---|---|---|---|---|---|
| 64² | 1.2 | 1,982 | 2,878 | 5,047 | 4,049 | 0.44 | 2.9 s |
| 128² | 2.3 | 1,847 | 4,114 | 9,822 | 744 | 2.0 | 19.8 s |
| 256² | 4.7 | 2,024 | 4,388 | 12,776 | 1,703 | 10.2 | 163 s |
| Paper 1 (64²) | — | ≈ 330 | ≈ 540 | ≈ 590 | < 10% | not reported | not reported |

### 2.3 Reading the comparison

**Per step: we are one to two orders of magnitude cheaper.**

- One trial step costs 8 DCTs (≈ 40 flops per DOF each at 256²) plus about 60 flops of pointwise work: **≈ 400 flops per DOF**.
- Paper 1 spends ≈ 10⁴ flops per DOF.
- The scheme has no linear solver, so its cost does not depend on conditioning, on ε, or on the Newton convergence. It is a few dense transforms that map directly onto a GPU (Section 2.4).

**Step count during separation and early coarsening (t ≲ 5×10⁻³): ours is 6–8 times larger.**

- Our step sizes follow Paper 1's Fig. 16 closely from 10⁻⁵ to 5×10⁻³ (`reports/figures/dlc_dt_A3000.png`).
- The extra steps come from:
  - the stricter tolerance that the linear scheme needs;
  - the many rejections produced by the stability limit of the explicit degenerate term.
- Net result for the same physical time: roughly **comparable to 3 times cheaper** in total work, from 3×10³ trials × 400 flops against 540 steps × 1–2×10⁴ flops per DOF.

**Late coarsening and steady state: Paper 1 wins clearly.**

- Once the pattern is coarse, Paper 1's step size grows to 5×10⁻³ and keeps growing, and they integrate to t = 10¹⁰⁰.
- Our step size plateaus at about 10⁻⁶. That is a stability limit of the semi-implicit treatment of the degenerate fourth-order term, not an accuracy limit.
- With the linear scheme, the cost to reach steady state is therefore unbounded, while Paper 1 gets there in a few hundred more steps. Section 2.5 removes this limit by running Paper 1's own time marching on the IHWC discretization.

**Wall time.**

- On a laptop CPU, the 128² run reaches Paper 1's steady-state time 5×10⁻³ in 8 s, and 1.5×10⁻² in 20 s.
- No timing is available for Paper 1 (a 2008 code on a 2008 machine), so we compare the work model, not seconds.

### 2.4 GPU

The same code runs on the GPU through CuPy (`--gpu`). Times per trial step at ε = 0.01 (1024² to 4096²: ε = 0.001):

| integrator | grid | device | unknowns | ms per trial step | ns per unknown per trial step |
|---|---|---|---|---|---|
| linear | 256² | CPU | 6.6×10⁴ | 7.1 | 108 |
| linear | 512² | GPU | 2.6×10⁵ | 10.5 | 40 |
| linear | 1024² | GPU | 1.0×10⁶ | 37 | 35 |
| gen-α | 128² | CPU | 1.6×10⁴ | 640 | 39,000 |
| gen-α | 256² | CPU | 6.6×10⁴ | 1,990 | 30,000 |
| gen-α | 512² | GPU | 2.6×10⁵ | 2,100 | 8,000 |
| gen-α | 1024² | GPU | 1.0×10⁶ | 3,936 | 3,750 |
| linear | 2048² | GPU | 4.2×10⁶ | 147 | 35 |
| Jacobian, 20 GMRES iterations | 2048² | GPU | 4.2×10⁶ | 1,580 | 377 |
| Jacobian, 95 GMRES iterations | 2048² | RTX 3090 | 4.2×10⁶ | 3,270 | 781 |
| Jacobian, 59 GMRES iterations | 4096² | RTX 3090 | 1.7×10⁷ | 5,070 | 302 |

(GPU: RTX 3050 Ti. The RTX 3090 was shared with other jobs, so its times are upper bounds. The GMRES iterations are averages per trial step.)

- For the linear scheme the GPU is about three times cheaper per unknown, and it handles four times the unknowns of the CPU at 1.5 times the time per step. Below about 10⁵ unknowns the GPU is limited by kernel-launch latency and is no faster than the CPU (Section 3.3).
- For gen-α the gain is four to eight times per unknown (the 1024² run at ε = 0.001 also needs fewer GMRES iterations per Newton iteration, 13 against 30 on 128² at ε = 0.01). The Krylov orthogonalization (dot products and vector updates over up to 60 basis vectors) keeps the GPU less busy than the DCTs alone would.
- The GPU has 4 GB of memory. The linear scheme fits 4.2×10⁶ unknowns (Section 3.4); gen-α stores 60 Krylov vectors and fits about 1–2×10⁶.

### 2.5 Paper 1's time marching on the IHWC discretization

To separate the effect of the time integrator from that of the spatial discretization, we implemented Paper 1's time marching on the same IHWC operators (`GenAlphaLogCH` in `ihaar/degenerate.py`).

**What is the same as Paper 1.**

- Generalized-α, eqs. (20)–(23), with ρ∞ = 0.5: α_m = ½(3 − ρ∞)/(1 + ρ∞), α_f = 1/(1 + ρ∞), γ = ½ + α_m − α_f.
- Predictor (24): C = C_n, Ċ = (γ − 1)/γ Ċ_n. Multicorrector (25)–(27): Newton on the residual at the intermediate stage, K ΔĊ = −R, Ċ += ΔĊ, C += γ Δt ΔĊ.
- Newton stops when the residual drops by 10⁻⁴. Each Newton system is solved with right-preconditioned, restarted GMRES to a relative tolerance of 10⁻⁴.
- Algorithm 1 with Paper 1's parameters: a backward-Euler solution (α_m = α_f = γ = 1) and a generalized-α solution from the same state, e = ‖C^BE − C^α‖/‖C^α‖, rejection if e > tol, Δt ← ρ (tol/e)^{1/2} Δt, with tol = 10⁻³ and ρ = 0.9.

**What differs.**

- The residual is the log-free form of Section 1.2, so a Newton iterate that leaves (0,1) does not break the residual. The bound safeguard of the linear scheme is switched off: Paper 1's tolerance of 10⁻³ is used as is.
- The Jacobian is applied matrix-free: a product costs 7 DCTs and is checked against finite differences (error ≈ 10⁻⁹, `tests/test_degenerate.py`).
- The preconditioner is diagonal in the DCT basis, α_m + α_f γ Δt (m + ε² M̄ m²) with M̄ the mean mobility, instead of Paper 1's diagonal (Jacobi) preconditioner of the assembled matrix. This is what a diagonal preconditioner means for a spectral basis, and it captures the stiff fourth-order part.
- A Newton failure (no convergence in 10 iterations) halves Δt. This happened in 7 of 1,223 trial steps on 64² and 29 of 1,113 on 128².

**Results, α = 3000.**

| | Paper 1 (64² NURBS) | gen-α 64² | gen-α 128² | linear 64² | linear 128² |
|---|---|---|---|---|---|
| steps to 10⁻³ | ≈ 330 | 486 | 503 | 1,984 | 1,963 |
| steps to 5×10⁻³ | ≈ 540 | 613 | 674 | 2,973 | 4,122 |
| steps to 1.5×10⁻² | ≈ 590 | 733 | 748 | 5,116 | 10,629 |
| steps to 4×10⁻² | — | 915 | 812 | 10,500 | 28,030 |
| steps to t = 1 (steady state) | few hundred more | 917 | 827 | unreachable | unreachable |
| rejected (whole run) | < 10% | 306 (25%) | 286 (26%) | 4,049 | 744 |
| Newton iterations per solve | 2–4 | 3.2 | 3.4 | — | — |
| GMRES iterations per Newton | 30–40 | 22 | 29 | — | — |
| largest Δt | ≈ 5×10⁻³ (Fig. 16) | 1.07 | 0.10 | ≈ 10⁻⁶ | ≈ 10⁻⁶ |
| wall to 1.5×10⁻² (CPU) | not reported | 106 s | 419 s | 2.9 s | 21 s |
| wall to t = 1 (CPU) | not reported | 155 s | 624 s | — | — |
| E at 4×10⁻² | — | −0.0498 | −0.0474 | −0.0495 | −0.0474 |

(Newton per solve = Newton iterations / (2 × trial steps), since each trial step does a BE and a gen-α solve.)

**Reading.**

- **Step count.** The step size follows Paper 1's Fig. 16 over the whole range (`reports/figures/dlc_ga_A3000.png`). The number of steps is within 1.2–1.5 times Paper 1's, and it grows only by a few hundred from 10⁻³ to steady state, as in Paper 1. The remaining difference is consistent with the different initial noise and boundary conditions, which change the coarsening history. The rejection rate is higher than Paper 1's < 10%, mostly during spinodal decomposition.
- **Same solution.** At 4×10⁻² the gen-α and linear runs give the same energy on the same grid (−0.0474 on 128²), so the two integrators converge to the same coarsening path; they differ only in cost.
- **Linear solves.** The DCT-diagonal preconditioner needs 22–29 GMRES iterations per Newton iteration, slightly fewer than Paper 1's 30–40 with Jacobi. Newton converges in about 3 iterations, as in Paper 1.
- **Cost per step.** A trial step costs two nonlinear solves of about 3 Newton iterations and 25 GMRES iterations each, so about 2 × 3 × 25 × 7 ≈ 1,000 DCTs plus the Krylov orthogonalization. That is about 130 times the 8 DCTs of a linear step, and the measured time per trial step (127 ms against 0.44 ms on 64²) is about 290 times, because the orthogonalization over up to 60 Krylov vectors adds work that does not appear in the DCT count.
- **Which integrator to use at α = 3000.**
  - Up to t ≈ 10⁻², the linear scheme is 20–35 times cheaper in wall time, despite needing 5–15 times as many steps.
  - Beyond that, only the implicit scheme gets anywhere: its Δt grows to 0.1–1, and steady state (t = 1) costs 155 s on 64² and 624 s on 128², whereas the linear scheme stays at Δt ≈ 10⁻⁶ and would need about 10⁶ steps per unit of t_G.
  - The natural hybrid is the linear scheme through spinodal decomposition and early coarsening, then a switch to gen-α once the linear Δt stops growing.
- **Against Paper 1 itself.** Our implicit integrator needs about as many steps and Newton iterations as Paper 1, and slightly fewer Krylov iterations, so the work per step is set by the cost of a Jacobian product: 7 DCTs (≈ 7 × 2.5 log₂ N² flops per DOF, about 250 on 128²) against a sparse mat-vec with 25 non-zeros per row (≈ 50 flops per DOF) plus element-level assembly in Paper 1. Paper 1's mat-vec is cheaper, but they assemble the tangent at every Newton iteration and we never assemble. Overall the two implicit codes cost the same order per DOF per step, about 10⁴ flops.

**Results, ε = 0.01 and ε = 0.001.** Accepted steps (and wall time) to reach a given time; ε = 0.001 times are scaled by 10⁴ (the ε⁴ scaling of Section 1.4) so that the columns are the same stage of the dynamics:

| run | 10⁻⁵ | 10⁻⁴ | 10⁻³ | 10⁻² | end of run (actual time) |
|---|---|---|---|---|---|
| gen-α, 128², CPU | 257 (47 s) | 712 (241 s) | 1,147 (559 s) | 1,442 (995 s) | 1,494 (1,337 s) at t = 5, pinned |
| gen-α, 256², CPU | 258 (264 s) | 705 (1,063 s) | 1,110 (2,533 s) | — | — |
| gen-α, 512², GPU | 255 (287 s) | 695 (1,699 s) | — | — | — |
| gen-α, 1024², GPU, ε = 0.001 | 257 (772 s) | ≈ 960 (≈ 7,100 s) | — | — | stopped at 3.0×10⁻⁸ |
| linear, 128², CPU | 1,216 (3.6 s) | 2,451 (7.7 s) | 3,911 (12 s) | 17,413 (48 s) | unreachable |
| linear, 256², CPU | 1,160 (8.8 s) | 2,420 (23 s) | 9,816 (83 s) | 86,149 (618 s) | unreachable |
| linear, 512², GPU | 1,173 (16 s) | 2,370 (34 s) | 10,000 (123 s) | 92,338 (984 s) | unreachable |
| linear, 1024², GPU, ε = 0.001, b = 0.05 | 1,241 (44 s) | 2,803 (104 s) | 5,797 (269 s) | 13,965 (763 s) | 74,486 (4,484 s) at 10⁻⁴ |
| linear, 2048², GPU, ε = 0.001, b = 0.05 | 1,222 (180 s) | 2,714 (415 s) | 10,844 (1,741 s) | — | ≈ 9×10⁶ at 10⁻⁴ (estimate) |
| — then Jacobian from 8.2×10⁻⁷ | — | — | — | 73,133 (19,809 s) | 98,324 (113,807 s †) at 10⁻⁴ |
| Jacobian, 4096², GPU, ε = 0.001 | 651 (460 s †) | 2,978 (2,973 s †) | 11,297 (16,366 s †) | 20,612 (34,529 s †) | 56,782 (360,772 s †) at 10⁻⁴ |

(† RTX 3090, shared with other jobs; for the 2048² run, from 3.9×10⁻⁶ on. Figures: `reports/figures/dlc_ga_eps01.png`, `reports/figures/dlc_ga_eps001.png`.)

- **At ε = 0.01 the gen-α step count does not depend on the grid.** About 260 steps reach the end of spinodal decomposition and about 700 reach the first coarsening stage on 128²–512². The step size is set by accuracy alone, as in Paper 1.
- **The linear step count is 4–5 times gen-α's up to 10⁻⁴, then runs away.** From 10⁻³ on, the step-size plateau of the explicit degenerate term takes over: 86,000–92,000 steps to 10⁻² on the resolved grids (256², 512²), against about 1,450 for gen-α. The under-resolved 128² run needs fewer (17,413), because its interfaces are smeared over a cell.
- **Cost to a given time.** Up to t = 10⁻², the linear scheme is still cheaper in wall time: 20 times on 128² (48 s against 995 s), and at least 6 times on 256² (618 s, while gen-α was at 7.6×10⁻³ when its hour ran out). Its trial steps are 300 times cheaper, which outweighs 60 times more steps.
- **Stationary state.** Only gen-α reaches one at ε = 0.01: 1,494 steps and 22 minutes on 128² on a laptop CPU, although that state is pinned by the coarse grid (Section 1.4). On 256² at 2 s per trial step, the same ≈ 2,100 trial steps would take about 70 minutes.
- **ε = 0.001.** gen-α again needs about 260 steps to the end of spinodal decomposition, but then about four times as many to 10⁻⁸ as to the same stage at ε = 0.01, because Algorithm 1 rejects nearly half of its trial steps. It took 6.6 hours to reach 3.0×10⁻⁸ on 1024², where the linear scheme needs under 3 minutes.

### 2.6 Linearly implicit BDF2 with the full Jacobian

At ε = 0.001 the linear scheme is held at Δt ≈ 10⁻¹¹ by stability on 2048², and gen-α is too expensive. A third integrator (`LinJacLogCH` in `ihaar/degenerate.py`) takes one Newton step with the full Jacobian per time step, from the extrapolated state. It stays second order, needs no stabilization constants, and removes the stability limit.

- **Linear solve.** One GMRES solve per step (restart 40), with a preconditioner that is diagonal in the DCT basis and uses the largest mobility. The Krylov work is in single precision; the residual and the state stay in double precision. The error is estimated with Milne's device, so no companion solve is needed.
- **Gain on the laptop, 2048².** In 3 hours it advanced from 8.2×10⁻⁷ to 3.9×10⁻⁶, 3.7 times as far as the linear scheme would have. Between drop disappearances its steps are 50–500 times the linear ones, and the gain grows as the drops coarsen (`reports/figures/dlc_linjac_eps001.png`).
- **To t = 10⁻⁴.** On the shared RTX 3090, 2048² took another 23.4 hours, and 4096² took 100 hours from t = 0. The median step on 4096² grows from 7×10⁻¹² at 10⁻⁸–10⁻⁷ to 3.2×10⁻⁹ at 3×10⁻⁵–10⁻⁴.
- **What limits it now.** The linear systems become harder as the step grows. The 4096² run averages 59 GMRES iterations per trial step, but about 100 beyond t = 5×10⁻⁵, and 8,488 of its 14,396 rejections are solves that did not converge within 400 iterations. A better preconditioner is the clearest way to make it faster.

## 3. Task 2: quartic potential and unit mobility against Paper 2

### 3.1 Set-up

**Paper 2.**

- Equation: u_t = Δ(γ W'(u) − ε² Δu), with W = ¼(u² − 1)², on (0,1)² with Neumann conditions.
- Mesh: modified Zienkiewicz (nonconforming) triangles, h = 0.01 (100×100×2 triangles, 3 DOFs per vertex, about 30.6k unknowns).
- Time: linear, stabilized, first-order semi-implicit scheme (κ = 1 or 2), Δt = 10⁻³. One sparse solve per step. No timings reported.
- Examples:

| example | ε² | γ | final time |
|---|---|---|---|
| I | 10⁻⁴ | 1 | 40 |
| II | 4×10⁻⁴ | 1 | 5 |
| III | 10⁻⁶ | 1 | 5 |
| IV | 10⁻⁶ | 0.1 | 10 |

**Ours.**

- Same grid spacing: N = 100, giving 10⁴ unknowns, about one third of Paper 2's DOF count.
- Same Δt = 10⁻³ and the same initial data, the sin³ bumps of their Section 4.2. For Example I we placed the negative patch on (½,1)×(0,½) so that the pattern matches their Fig. 1; the formula printed in the paper puts it elsewhere.
- Solver: the project's IHWC SAV-BDF2 solver (`ihaar/phasefield.py`): second order in time, stabilization S = 2, one diagonal solve in the DCT basis per step.
- Paper 2's energy carries γ: E = γ(E_ours − ¼).

### 3.2 Results and cost (CPU, 10⁴ unknowns)

| example | ε/h | steps | wall | ms/step | E(0.095) | E(0.5) | E(end) |
|---|---|---|---|---|---|---|---|
| I | 1.0 | 40,000 | 48.9 s | 1.22 | −0.139 | −0.174 | −0.222 |
| II | 2.0 | 5,000 | 6.1 s | 1.22 | −0.114 | −0.175 | −0.226 |
| III | 0.1 | 5,000 | 5.9 s | 1.18 | −0.244 | −0.244 | −0.244 |
| IV | 0.1 | 10,000 | 12.6 s | 1.26 | −0.012 | −0.014 | −0.014 |

**Accuracy against Paper 2.**

- Example I: Paper 2's Fig. 2 gives E ≈ −0.15 at t = 0.095 and ≈ −0.165 at t = 0.5. Ours gives −0.139 and −0.174, so the curves agree to the precision that can be read off their plot.
- Refining Δt fourfold and sixteenfold changes our E(0.5) by about 1%. The remaining difference comes from the spatial resolution at ε/h = 1, which affects both codes.
- Examples III and IV are under-resolved at h = 0.01: the interface width ε = 10⁻³ is a tenth of a grid cell. Both codes freeze at t ≈ 0.1 with a fine-grained pattern. Paper 2 describes this as "the phase transition stopped before coarsening". With ε/h = 0.1, this is grid pinning, not physics (Section 3.4).

**Cost against Paper 2.**

- Ours is 1.2 ms per step on a laptop CPU, so Example I to t = 40 takes 49 s.
- Paper 2 reports no timings. Their system matrix is constant (the scheme is linear with constant coefficients), so the best they could do is factor it once and then do two triangular solves per step.
  - For a 30.6k-unknown matrix from a fourth-order nonconforming element (about 21 couplings per DOF row), fill-in under nested dissection gives roughly 50–100 non-zeros per row in the factors. That is ≈ 2–4 million flops per step, about **100–200 flops per unknown**.
  - Without a factorization, an iterative solve would cost much more.
- Ours costs four DCTs per step: ≈ 4 × 2.5 log₂(10⁴) ≈ 130 flops per unknown, plus pointwise work.
- On a single CPU at this size the per-unknown cost is therefore comparable.
- **Our advantages come from elsewhere:**
  1. A third of the unknowns for the same h.
  2. Second order in time against their first order, so equal accuracy at a larger Δt (our ∆t-refinement changes E by about 1%).
  3. No factorization memory. A sparse factor grows as O(N² log N) in memory and O(N³) in flops in 2D, while our scheme stays at O(N² log N) flops and O(N²) memory. That is what makes the resolved run of Section 3.4 possible.
  4. The scheme runs unchanged on a GPU.

### 3.3 GPU

The same four runs on the GPU (`results/E19_paper2_gpu.json`) give the same energies to all printed digits:

| example | steps | wall, CPU | wall, GPU | ms/step, CPU | ms/step, GPU |
|---|---|---|---|---|---|
| I | 40,000 | 48.9 s | 60.0 s | 1.22 | 1.50 |
| II | 5,000 | 6.1 s | 8.0 s | 1.22 | 1.61 |
| III | 5,000 | 5.9 s | 8.1 s | 1.18 | 1.61 |
| IV | 10,000 | 12.6 s | 15.3 s | 1.26 | 1.53 |

- At 10⁴ unknowns the GPU is about 25% slower than the CPU. The step is a handful of kernel launches of 10⁴ entries each, so it is bound by launch latency (≈ 1.5 ms per step whatever the size), not by arithmetic.
- The GPU pays off only for large grids: at 4.2×10⁶ unknowns (Section 3.4) it takes 50 ms per step, 420 times the unknowns for 33 times the time of the 10⁴ run.
- At Paper 2's resolution, then, the whole of Paper 2's Section 4 (four examples, 60,000 steps) runs in 74 s on a laptop CPU.

### 3.4 Resolved Example III

To check whether the frozen pattern of Example III is physics or grid pinning, we reran it with the interface resolved: N = 2048 (ε/h = 2, 4.2 million unknowns) on the GPU, with a seed of the same amplitude and staged step sizes (2,000 steps each at Δt = 10⁻⁷, 10⁻⁶, 10⁻⁵ and 10⁻⁴), up to t = 0.22.

| run | ε/h | unknowns | steps | wall | ms/step | E at freeze / end |
|---|---|---|---|---|---|---|
| h = 0.01 (Paper 2's mesh), CPU | 0.1 | 10⁴ | 5,000 | 5.9 s | 1.2 | −0.244 (frozen from t ≈ 0.1) |
| h = 1/2048, GPU | 2.0 | 4.2×10⁶ | 8,000 | 398 s | 50 | −0.238 at t = 0.22, still decreasing |

(`reports/figures/paper2_res_III.png`.)

- **Correction (2026-12-25).** In this run the seed was scaled with the grid: it covered 8 cells, (0, 0.004)² instead of (0, 0.08)², so the initial data were not those of the N = 100 run. Repeated with the correct seed and the Jacobian scheme (`experiments/paper_runs.py seed`), the energies are −0.186 at 2×10⁻³, −0.221 at 2×10⁻² and −0.237 at 0.2, close to the values below. The run does not freeze either, so the conclusions stand. Away from the seed, rounding errors trigger the separation in both runs.
- **The resolved run does not freeze.** The whole domain decomposes at t ≈ 10⁻⁴ into a pattern of wavelength ≈ 2π√2 ε ≈ 0.009, smaller than Paper 2's h. It then coarsens steadily: E = −0.189 at 2×10⁻³, −0.223 at 2×10⁻², −0.238 at 0.22. (The panel at 2×10⁻⁴ is aliased: the pattern is finer than the 512² image used for plotting.)
- **On Paper 2's mesh the dynamics are wrong, not just inaccurate.** The most unstable wavelength cannot be represented, so the grid only develops the rings seeded by the initial data, and then pins them. The pinned state has a lower energy (−0.244) than the resolved state at t = 0.22 because an interface thinner than a cell is charged far too little gradient energy. Paper 2's remark that "the phase transition stopped before coarsening" describes this artefact; Examples III and IV need ε/h ≳ 1, i.e. about 10⁶ unknowns, to be meaningful.
- **Cost.** 50 ms per step for 4.2 million unknowns is about 12 ns per unknown per step, against 120 ns per unknown per step for the CPU at 10⁴ unknowns. Paper 2's nonconforming element would need about 12.6 million unknowns for the same h. A sparse direct factorization of that size (fill-in of order 10⁹ non-zeros, i.e. tens of gigabytes) does not fit in a laptop's memory, and an iterative solver would need a multigrid preconditioner for a fourth-order nonconforming element. Neither is trivial; for the IHWC scheme the resolved run is the same code with a larger N.

## 4. Summary

**Task 1 (degenerate mobility, logarithmic potential, against Paper 1).**

- The IHWC discretization solves the problem with u inside (0,1) at every accepted step (except at ε = 0.001 on 1024², and briefly on 2048² with the linear scheme) and mass conserved to 10⁻¹⁴–10⁻¹¹. It reproduces Paper 1's α = 3000 example (energy, step-size history, coarsening sequence) and runs ε = 0.01 (α = 10⁴) and ε = 0.001 (α = 10⁶).
- In Paper 1's time units the dynamics scale like ε⁴ and the required grid like 1/ε per direction: at least 256² for ε = 0.01, and 4096² for the late stages at ε = 0.001.
- On coarser grids the drops turn into squares aligned with the grid. At ε = 0.001 and t = 10⁻⁴, a₄ is 0.95 on 1024², 0.57 on 2048² and 0.06 on 4096². The energies on the two finer grids agree to 0.7%, so the energy does not reveal the problem; the drop shapes should be checked as well.
- Three time integrators were compared on the same discretization:
  - **Linear, stabilized, variable-step BDF2:** about 400 flops per DOF per step, 25–50 times cheaper per step than Paper 1's Newton–GMRES. It is the cheapest way through spinodal decomposition and early coarsening: α = 3000 to Paper 1's 1.5×10⁻² in 3–20 s on a laptop CPU, and ε = 0.01 to 10⁻² in 48 s (128²) or 10 minutes (256²). Its step size stops growing once coarsening starts (≈ 10⁻⁶ at α = 3000, 10⁻⁷ at ε = 0.01 and 10⁻¹¹ at ε = 0.001 on 2048²), so it cannot reach steady state.
  - **Paper 1's generalized-α with Algorithm 1 adaptivity:** about as many steps as Paper 1 (1.2–1.5 times, the same 3 Newton iterations, 22–29 GMRES iterations against 30–40). It reaches a stationary state: α = 3000 in 917 steps (2.6 minutes, 64²) and ε = 0.01 in 1,494 steps (22 minutes, 128²), although the latter is pinned by the coarse grid with three drops left. At ε = 0.001 it is too slow to be useful. Its cost per DOF per step is of the same order as Paper 1's, ≈ 10⁴ flops.
  - **Linearly implicit BDF2 with the full Jacobian:** one GMRES solve per step. It removes the stability limit of the linear scheme at ε = 0.001 and is the only one of the three that brought the 2048² and 4096² runs to t = 10⁻⁴, in days rather than weeks.
- The best strategy is a hybrid: the linear scheme through spinodal decomposition and early coarsening, then an implicit integrator: gen-α for moderate ε, and the Jacobian scheme for small ε on fine grids.

**Task 2 (quartic potential, unit mobility, against Paper 2).**

- At Paper 2's grid spacing we use a third of its unknowns, a second-order scheme against their first-order one, and four DCTs per step, against a sparse factorization and two triangular solves for Paper 2 at best. The per-unknown cost per step is comparable (≈ 130 against 100–200 flops); all four of Paper 2's examples run in 74 s on a laptop CPU.
- Example I agrees with Paper 2's energy curve to plotting accuracy.
- Examples III and IV are under-resolved on Paper 2's mesh (ε/h = 0.1). The frozen pattern Paper 2 reports is grid pinning: the resolved run (2048², 4.2 million unknowns, 6.6 minutes on a 4 GB laptop GPU) decomposes at the true spinodal wavelength and keeps coarsening. The same resolution with Paper 2's element would need 12.6 million unknowns and a sparse factor of tens of gigabytes.

**Caveats.**

- Paper 1 and Paper 2 give no wall times, so the comparison with them is by step counts and flop models, not by seconds.
- We use Neumann conditions, while Paper 1 uses periodic ones, and different random initial data, so the late coarsening differs in detail.
- Not every run reaches a steady state. The gen-α runs on 256² and 512² at ε = 0.01 stopped at their time budgets, we stopped the one on 1024² at ε = 0.001, and the ε = 0.001 runs on 2048² and 4096² end at t = 10⁻⁴ with 6 and 10 drops left.
- The 4096² run has no finer grid to check it against; its small a₄ and its energy agreement with 2048² are the evidence that it is resolved.
