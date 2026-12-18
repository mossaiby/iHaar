"""DegenerateLogCH and GenAlphaLogCH (Paper 1 time marching): mass conservation, bounds, energy decay, and the log-free flux identity."""
import numpy as np, sys
sys.path.insert(0, '.')
from ihaar.degenerate import DegenerateLogCH, GenAlphaLogCH

# M F''(u) = 1 - 4 theta M for M = u(1-u): the log drops out of the flux
u = np.linspace(0.01, 0.99, 99); th = 1.5
Fpp = 1.0 / u + 1.0 / (1 - u) - 4 * th
assert np.allclose(u * (1 - u) * Fpp, 1 - 4 * th * u * (1 - u))

alpha = 3000.0
s = DegenerateLogCH(64, alpha ** -0.5, dt0=1e-3 / alpha)
s.initialize(0.63 + np.random.default_rng(0).uniform(-0.05, 0.05, (64, 64)))
m0, E = s.mass(), [s.energy()]
while s.t / alpha < 1e-4:
    s.step(); E.append(s.energy())
drift = abs(s.mass() - m0) / m0
print(f"steps {s.nsteps} rejected {s.nreject} mass drift {drift:.1e} u in [{s.umin:.3f}, {s.umax:.3f}] "
      f"E {E[0]:.4f} -> {E[-1]:.4f}, max increase {np.diff(E).max():.1e}")
assert drift < 1e-12
assert 0.0 <= s.umin and s.umax <= 1.0
assert E[-1] < E[0] - 0.02 and np.diff(E).max() < 1e-6

# generalized-alpha / Newton-Krylov: Jacobian against finite differences, then a short run
g = GenAlphaLogCH(64, alpha ** -0.5, dt0=1e-3 / alpha)
rng = np.random.default_rng(1)
g.initialize(0.63 + rng.uniform(-0.05, 0.05, (64, 64)))
st = g._linearize(g.uhat)
vh = g.fdm.to_hat(1e-3 * rng.standard_normal((64, 64)))
fd = (g._L_hat(g.uhat + 1e-2 * vh) - g._L_hat(g.uhat - 1e-2 * vh)) / 2e-2
jerr = np.abs(fd - g._Jv(vh, st)).max() / np.abs(fd).max()
m0, E = g.mass(), [g.energy()]
while g.t / alpha < 3e-5:
    g.step(); E.append(g.energy())
drift = abs(g.mass() - m0) / m0
print(f"gen-alpha: Jacobian error {jerr:.1e}, steps {g.nsteps} rejected {g.nreject} newton {g.nnewton} "
      f"gmres {g.ngmres} mass drift {drift:.1e} u in [{g.umin:.3f}, {g.umax:.3f}] E {E[0]:.4f} -> {E[-1]:.4f}")
assert jerr < 1e-7 and drift < 1e-12
assert 0.0 <= g.umin and g.umax <= 1.0
assert E[-1] < E[0] - 0.02 and np.diff(E).max() < 1e-6
print("ok")
