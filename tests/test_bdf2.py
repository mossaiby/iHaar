"""LinJacPhaseField and LinJacLogCH: Jacobian, second order in time, exact mass, energy decay, graded grids."""
import numpy as np, sys
sys.path.insert(0, '.')
from ihaar.core import Grid1D
from ihaar.bdf2 import LinJacPhaseField, run_fixed, run_to, graded_grid
from ihaar.degenerate import LinJacLogCH


def ic(x, y):
    return 0.1 + 0.25 * np.cos(2 * np.pi * x) * np.cos(np.pi * y) + 0.15 * np.cos(3 * np.pi * y) * np.cos(np.pi * x)


N = 48; x = (np.arange(N) + .5) / N; X, Y = np.meshgrid(x, x, indexing="ij"); u0 = ic(X, Y)
mk = dict(AC=lambda **k: LinJacPhaseField(N, 0.05, "AC", **k), CH=lambda **k: LinJacPhaseField(N, 0.05, "CH", **k),
          dCH=lambda **k: LinJacLogCH(N, 0.05, bound=np.inf, **k))
T = dict(AC=2.0, CH=0.004, dCH=0.01)
for m, f in mk.items():
    v0 = 0.5 + 0.5 * u0 if m == "dCH" else u0
    s = f(); s.initialize(v0)
    st = s._linearize(s.uhat); vh = s.fdm.to_hat(1e-3 * np.random.default_rng(0).standard_normal((N, N)))
    fd = (s._L_hat(s.uhat + 1e-2 * vh) - s._L_hat(s.uhat - 1e-2 * vh)) / 2e-2
    jerr = np.abs(fd - s._Jv(vh, st)).max() / np.abs(fd).max()
    sol = {}
    for n in (40, 80, 160, 1280):
        s = f(gmres_tol=1e-12); s.initialize(v0); m0 = s.mass(); run_fixed(s, T[m], n); sol[n] = s.u
    e = [np.abs(sol[n] - sol[1280]).max() for n in (40, 80, 160)]
    r = np.log2(e[0] / e[1]), np.log2(e[1] / e[2])
    print(f"{m}: Jacobian {jerr:.1e}, errors {e}, orders {r[0]:.2f} {r[1]:.2f}, mass drift {abs(s.mass() - m0):.1e}")
    assert jerr < 1e-6 and r[1] > 1.8
    assert m == "AC" or abs(s.mass() - m0) < 1e-13

g = graded_grid(64, width=0.1); XX, YY = np.meshgrid(g.x, g.x, indexing="ij")
s = LinJacPhaseField(64, 0.05, "CH", grids=(g, g), tol=1e-4, dt0=1e-6); s.initialize(ic(XX, YY))
m0, E = s.mass(), [s.energy()]
while s.t < 0.05:
    s.step(); E.append(s.energy())
print(f"graded CH: steps {s.nsteps}, mass drift {abs(s.mass() - m0):.1e}, E {E[0]:.4f} -> {E[-1]:.4f}, max increase {np.diff(E).max():.1e}")
assert abs(s.mass() - m0) < 1e-12 and np.diff(E).max() < 1e-8
print("ok")
