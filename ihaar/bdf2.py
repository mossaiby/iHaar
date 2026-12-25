"""
Linearly implicit variable-step BDF2 for phase-field equations u_t = L(u): one time
scheme for the three models of the paper.

    (a0 - dt J(ubar)) (u - ubar) = a1 u^n - a2 u^{n-1} - a0 ubar + dt L(ubar),
    ubar = (1 + w) u^n - w u^{n-1},   w = dt_n / dt_{n-1},   J = L'(ubar).

    "AC"   L(u) = eps^2 Lap u - f(u),               f(u) = u^3 - u
    "CH"   L(u) = Lap( f(u) - eps^2 Lap u )
    "dCH"  degenerate mobility and logarithmic potential: ihaar.degenerate.LinJacLogCH

The step equation is solved by GMRES, right-preconditioned by the constant-coefficient
operator, which is diagonal in the eigenvector basis of the Haar Laplacian (DCT-II on
uniform grids, V_x (x) V_y on graded tensor grids).  The step size follows Milne's
estimate of the local BDF2 error.  All of this is inherited from LinJacLogCH, the class
used for the runs with degenerate mobility; only L, J, the preconditioner and the
energy change here.
"""
import numpy as np
from .core import Grid1D, Eig1D, TensorFDM, NeumannDCT
from .degenerate import LinJacLogCH


class LinJacPhaseField(LinJacLogCH):
    """Allen-Cahn ("AC") or Cahn-Hilliard ("CH") with F = (u^2 - 1)^2 / 4.

    grids: optional pair of Grid1D (bc "N"); then the tensor operator D2 is used through
    fast diagonalization.  Otherwise a uniform N x N grid with the cosine transform and
    the operator `scheme` (see core.laplacian_symbol; default D2^(4))."""

    def __init__(self, N, eps, model="CH", grids=None, scheme="ihwc4", **kw):
        kw.setdefault("bound", np.inf)
        super().__init__(N, eps, **kw)
        self.model = model
        if grids is not None:
            gx, gy = grids
            self.fdm = TensorFDM([Eig1D(gx.D2), Eig1D(gy.D2)], xp=self.xp)
            self.w = self.xp.asarray(np.outer(gx.h, gy.h))
        else:
            self.fdm = NeumannDCT(N, self.dim, self.h, xp=self.xp, scheme=scheme)
        self.lam = self.xp.minimum(self.fdm.lam_sum, 0.0)
        self.m = -self.lam

    # -- model ----------------------------------------------------------
    def F(self, u):
        return 0.25 * (u * u - 1.0) ** 2

    def _L_hat(self, uh):
        u = self._b(uh)
        fh = self._f(u * u * u - u)
        r = self.eps ** 2 * self.lam * uh - fh              # -mu
        return r if self.model == "AC" else self.m * r

    def _linearize(self, uh):
        u = self._b(uh)
        return dict(df=3 * u * u - 1.0)

    def _Jv(self, vh, s):
        lam = s.get("lam", self.lam)
        r = self.eps ** 2 * lam * vh - self._f(s["df"] * self._b(vh))
        return r if self.model == "AC" else -lam * r

    def _pinv(self, c0, dt, st):
        b = max(float(st["df"].mean()), 0.0)
        r = self.eps ** 2 * self.m + b
        return 1.0 / (c0 + dt * (r if self.model == "AC" else self.m * r))

    # -- diagnostics (cell-weighted sums, valid on graded grids too) -----
    def energy(self, u=None, uhat=None):
        u = self.u if u is None else u
        uhat = self.uhat if uhat is None else uhat
        lap = self.fdm.from_hat(self.lam * uhat)
        return float((self.w * (self.F(u) - 0.5 * self.eps ** 2 * u * lap)).sum())

    def mass(self, u=None):
        return float((self.w * (self.u if u is None else u)).sum())


def run_to(s, T):
    """March to exactly t = T (adaptive steps, last one shortened)."""
    while s.t < T * (1 - 1e-12):
        s.dt = min(s.dt, T - s.t)
        s.step()
    return s


def run_fixed(s, T, n):
    """n equal steps to t = T, without error control."""
    s.adaptive, s.dt = False, T / n
    for _ in range(n):
        s.step()
    return s


def graded_grid(N, x0=0.5, width=0.02, L=1.0):
    """Knots of [0, L] clustered around x0 by a sinh map; `width` is the length over which
    the cells stay nearly uniform."""
    a, b = np.arcsinh(-x0 / width), np.arcsinh((L - x0) / width)
    t = x0 + width * np.sinh(np.linspace(a, b, N + 1))
    t[0], t[-1] = 0.0, L
    return Grid1D(t, "N")
