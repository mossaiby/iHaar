"""
Cahn-Hilliard with degenerate mobility and logarithmic (Flory-Huggins) free energy,
integrated-Haar collocation on uniform grids with homogeneous Neumann conditions.

    u_t = div( M(u) grad mu ),   mu = F'(u) - eps^2 Lap u,
    M(u) = u (1 - u),
    F(u) = u ln u + (1-u) ln(1-u) + 2 theta u (1-u).

With theta/(3 alpha) = eps^2/2 this is the dimensionless model of Gomez et al.
(CMAME 197, 2008) with their time t_G = eps^2 t; for theta = 3/2, alpha = 1/eps^2.

With M = u(1-u) the logarithm drops out of the flux exactly, because
M F''(u) = 1 - 4 theta u (1-u):
    u_t = Lap u - 4 theta Lap G(u) - eps^2 div( M grad Lap u ),   G(u) = u^2/2 - u^3/3.
The log enters only the (diagnostic) energy, so the scheme never evaluates it.

Space: the IHWC Laplacian Delta_h (fourth-order corrected symbol, DCT-II
eigenvectors).  The variable-mobility term is written through Laplacians only,
    div(M grad w) = 1/2 [ Lap(M w) + M Lap(w) - w Lap(M) ],   w = Lap u,
an identity for smooth fields; with the symmetric Delta_h the discrete operator
conserves h^d sum u exactly (up to round-off).

Time: linear, stabilized semi-implicit variable-step BDF2.  With m = -Delta_h,
the implicit operator is P = m (1 + S) + A eps^2 m^2 (the linear diffusion m is
exact, the rest is a constant-coefficient stand-in that is added back explicitly):
    (a0 u^{n+1} - a1 u^n + a2 u^{n-1}) / dt = -P u^{n+1} + (P - m) ubar + R(ubar),
    R(u) = -4 theta Lap G(u) - eps^2 div(M grad Lap u),
    ubar = (1 + w) u^n - w u^{n-1},  w = dt_n / dt_{n-1}.
P is diagonal in the DCT basis, so a step costs 8 DCTs and no linear or
nonlinear solver.  A = max M = 1/4 and S >= 4 theta max M / 2 (S = 1.5 for
theta = 3/2) are the stabilization constants.

Adaptive steps follow the controller of Gomez et al. (Algorithm 1): a first-order
(BDF1) solution from the same right-hand side gives
    e = ||u_BDF2 - u_BDF1|| / ||u_BDF2||,
the step is rejected if e > tol, and dt <- rho (tol/e)^{1/2} dt (rho = 0.9).
Gomez et al. use tol = 1e-3 with their generalized-alpha/backward-Euler pair; for
this linear scheme tol = 2e-5 is needed to keep u inside the binodal range
during spinodal decomposition (tol = 1e-3 lets u reach -0.1 and 1.1).  As a
safeguard, a step that takes u outside [-bound, 1 + bound] is rejected and
retried with half the step.
"""
import numpy as np
from .core import NeumannDCT

TINY = 1e-14


class DegenerateLogCH:
    def __init__(self, N, eps, theta=1.5, dim=2, L=1.0, A=0.25, S=1.5, xp=np, dtype=None,
                 tol=2e-5, rho=0.9, dt0=1e-8, dt_max=np.inf, w_max=2.0, adaptive=True, bound=0.0):
        self.xp, self.N, self.dim, self.eps, self.theta = xp, N, dim, eps, theta
        self.h = L / N
        self.fdm = NeumannDCT(N, dim, self.h, order=4, xp=xp, dtype=dtype)
        self.lam = self.fdm.lam_sum                    # symbol of Delta_h (<= 0)
        m = -self.lam
        self.m = m
        self.P = (1 + S) * m + A * eps ** 2 * m * m    # implicit operator
        self.Pex = self.P - m                          # its explicitly re-added part
        self.A, self.S = A, S
        self.w = self.h ** dim
        self.tol, self.rho, self.dt, self.dt_max, self.w_max = tol, rho, dt0, dt_max, w_max
        self.adaptive, self.bound = adaptive, bound
        self.nbound = 0                                # rejections by the bound check
        self.t = 0.0
        self.nsteps = self.nreject = self.ntransforms = 0
        self.umin, self.umax = np.inf, -np.inf

    # -- model ------------------------------------------------------------
    def F(self, u):
        xp, th = self.xp, self.theta
        v = xp.clip(u, TINY, 1 - TINY)
        return v * xp.log(v) + (1 - v) * xp.log(1 - v) + 2 * th * u * (1 - u)

    def dF(self, u):
        xp, th = self.xp, self.theta
        v = xp.clip(u, TINY, 1 - TINY)
        return xp.log(v / (1 - v)) + 2 * th * (1 - 2 * u)

    def M(self, u):
        return self.xp.clip(u * (1 - u), 0.0, None)

    # -- transforms (counted) ---------------------------------------------
    def _f(self, a):
        self.ntransforms += 1
        return self.fdm.to_hat(a)

    def _b(self, a):
        self.ntransforms += 1
        return self.fdm.from_hat(a)

    # -- diagnostics ------------------------------------------------------
    def energy(self, u=None, uhat=None):
        u = self.u if u is None else u
        uhat = self.uhat if uhat is None else uhat
        grad = 0.5 * self.eps ** 2 * float((-self.lam * uhat * uhat).sum())
        return self.w * (float(self.F(u).sum()) + grad)

    def mass(self, u=None):
        return self.w * float((self.u if u is None else u).sum())

    def moment(self, k, cbar, u=None):
        u = self.u if u is None else u
        return self.w * float(((u - cbar) ** k).sum())

    # -- time stepping ----------------------------------------------------
    def initialize(self, u0):
        self.u = self.xp.asarray(u0)
        self.uhat = self.fdm.to_hat(self.u)
        self.uhat_old = None
        self.dt_old = None

    def _rhs_hat(self, ubhat):
        """R(ubar) in coefficient space; 7 transforms."""
        lam, eps = self.lam, self.eps
        ub = self._b(ubhat)
        w = self._b(lam * ubhat)                       # Lap u
        lw = self._b(lam * lam * ubhat)                # Lap Lap u
        Mu = self.M(ub)
        lM = self._b(lam * self._f(Mu))
        G = ub * ub * (0.5 - ub / 3.0)
        return (lam * self._f(-0.5 * eps ** 2 * Mu * w - 4 * self.theta * G)
                - 0.5 * eps ** 2 * self._f(Mu * lw - w * lM))

    def _trial(self, dt):
        P = self.P
        if self.uhat_old is None:               # BDF1 start
            ubh = self.uhat
            Rh = self._rhs_hat(ubh)
            u2 = (self.uhat + dt * (self.Pex * ubh + Rh)) / (1 + dt * P)
            return u2, None
        w = dt / self.dt_old
        a0, a1, a2 = (1 + 2 * w) / (1 + w), 1 + w, w * w / (1 + w)
        ubh = (1 + w) * self.uhat - w * self.uhat_old
        Rh = self._rhs_hat(ubh)
        rhs = dt * (self.Pex * ubh + Rh)
        u2 = (a1 * self.uhat - a2 * self.uhat_old + rhs) / (a0 + dt * P)
        u1 = (self.uhat + rhs) / (1 + dt * P)
        nrm = float(self.xp.sqrt((u2 * u2).sum()))
        e = float(self.xp.sqrt(((u2 - u1) ** 2).sum())) / nrm   # orthonormal DCT: Parseval
        return u2, e

    def step(self):
        """One accepted step; returns the step size used.

        A trial is rejected if the error estimate exceeds tol, or if u leaves
        [-bound, 1 + bound]; in the second case dt is halved."""
        while True:
            dt = self.dt
            if self.dt_old is not None:
                dt = min(dt, self.w_max * self.dt_old)
            uh, e = self._trial(dt)
            u = self._b(uh)
            umin, umax = float(u.min()), float(u.max())
            if self.adaptive and (umin < -self.bound or umax > 1 + self.bound):
                self.nreject += 1; self.nbound += 1
                self.dt = 0.5 * dt
                continue
            if e is None or not self.adaptive or e <= self.tol:
                break
            self.nreject += 1
            self.dt = max(self.rho * np.sqrt(self.tol / e), 0.1) * dt
        self.uhat_old, self.uhat, self.dt_old = self.uhat, uh, dt
        self.u = u
        self.t += dt
        self.nsteps += 1
        self.umin, self.umax = min(self.umin, umin), max(self.umax, umax)
        if self.adaptive and e is not None:
            self.dt = min(self.rho * np.sqrt(self.tol / max(e, 1e-300)) * dt, self.dt_max)
        return dt


class GenAlphaLogCH(DegenerateLogCH):
    """The same IHWC discretization, marched in time with the algorithm of
    Gomez et al. (CMAME 197, 2008, Sec. 3.3): generalized-alpha (eqs. 20-23,
    rho_inf = 0.5), Newton predictor-multicorrector (eqs. 24-27) with the
    consistent tangent, GMRES for each Newton correction, and the adaptive
    step of their Algorithm 1 (backward-Euler companion solve, e = ||C_BE -
    C_alpha|| / ||C_alpha||, dt <- rho (tol/e)^{1/2} dt, rho = 0.9, tol = 1e-3).

    The unknowns are the DCT coefficients of u (an orthonormal basis, so all
    norms are the grid l2 norms).  Residual:
        R(udot, u) = udot - L(u),
        L(u) = Lap u - 4 theta Lap G(u) - eps^2 div(M grad Lap u),
    i.e. the log-free form of the flux; its Jacobian-vector product costs 7
    DCTs.  Gomez et al. precondition GMRES with the diagonal of their tangent
    matrix; here the natural choice is the constant-coefficient part of the
    tangent, which is diagonal in the DCT basis:
        alpha_m + alpha_f gamma dt (m + eps^2 Mbar m^2),   Mbar = mean M(u).
    Tolerances follow the paper: Newton until ||R|| <= 1e-4 ||R_0||, GMRES to
    a relative residual of 1e-4.
    """

    def __init__(self, N, eps, rho_inf=0.5, tol=1e-3, newton_tol=1e-4, gmres_tol=1e-4,
                 newton_max=10, restart=60, gmres_max=300, **kw):
        kw.setdefault("bound", np.inf)          # the paper has no bound check
        super().__init__(N, eps, tol=tol, **kw)
        self.am = 0.5 * (3 - rho_inf) / (1 + rho_inf)
        self.af = 1.0 / (1 + rho_inf)
        self.gam = 0.5 + self.am - self.af
        self.newton_tol, self.gmres_tol = newton_tol, gmres_tol
        self.newton_max, self.restart, self.gmres_max = newton_max, restart, gmres_max
        self.nnewton = self.ngmres = self.nfail = 0

    # -- operator, residual, Jacobian ------------------------------------
    def _L_hat(self, uh):
        return self.lam * uh + self._rhs_hat(uh)

    def initialize(self, u0):
        super().initialize(u0)
        self.udot_hat = self._L_hat(self.uhat)   # consistent initial rate

    def _linearize(self, uh):
        """Fields of the state u needed by the Jacobian-vector product."""
        lam, xp = self.lam, self.xp
        u = self._b(uh)
        Mraw = u * (1 - u)
        pos = Mraw > 0
        M = xp.where(pos, Mraw, 0.0)
        return dict(u=u, Mraw=Mraw, M=M, dM=xp.where(pos, 1 - 2 * u, 0.0),
                    Lu=self._b(lam * uh), LLu=self._b(lam * lam * uh),
                    LM=self._b(lam * self._f(M)), Mbar=float(M.mean()))

    def _Jv(self, vh, s):
        """Jacobian of L at the linearization state s, applied to v (7 DCTs)."""
        lam, e2 = self.lam, self.eps ** 2
        v = self._b(vh)
        Lv = self._b(lam * vh)
        LLv = self._b(lam * lam * vh)
        Mp = s["dM"] * v                                   # M'(u) v
        LMp = self._b(lam * self._f(Mp))
        a = -4 * self.theta * s["Mraw"] * v - 0.5 * e2 * (s["M"] * Lv + Mp * s["Lu"])
        b = s["M"] * LLv - Lv * s["LM"] + Mp * s["LLu"] - s["Lu"] * LMp
        return lam * vh + lam * self._f(a) - 0.5 * e2 * self._f(b)

    # -- GMRES (right-preconditioned, restarted; works with numpy and cupy) ----
    def _gmres(self, A, b, Pinv, tol):
        xp = self.xp
        x = xp.zeros_like(b)
        bnorm = float(xp.sqrt((b * b).sum()))
        if bnorm == 0.0:
            return x, 0
        its, r = 0, b.copy()
        while True:
            beta = float(xp.sqrt((r * r).sum()))
            if beta <= tol * bnorm or its >= self.gmres_max:
                return x, its
            m = self.restart
            V = [r / beta]
            Z = []
            H = np.zeros((m + 1, m))
            cs, sn = np.zeros(m), np.zeros(m)
            g = np.zeros(m + 1); g[0] = beta
            k = 0
            for k in range(m):
                z = Pinv * V[k]
                Z.append(z)
                w = A(z)
                for i in range(k + 1):                     # modified Gram-Schmidt
                    H[i, k] = float((w * V[i]).sum())
                    w = w - H[i, k] * V[i]
                H[k + 1, k] = float(xp.sqrt((w * w).sum()))
                V.append(w / H[k + 1, k] if H[k + 1, k] > 0 else w)
                for i in range(k):                         # apply old rotations
                    t = cs[i] * H[i, k] + sn[i] * H[i + 1, k]
                    H[i + 1, k] = -sn[i] * H[i, k] + cs[i] * H[i + 1, k]
                    H[i, k] = t
                d = np.hypot(H[k, k], H[k + 1, k])
                cs[k], sn[k] = H[k, k] / d, H[k + 1, k] / d
                H[k, k], H[k + 1, k] = d, 0.0
                g[k + 1] = -sn[k] * g[k]; g[k] = cs[k] * g[k]
                its += 1
                if abs(g[k + 1]) <= tol * bnorm or its >= self.gmres_max:
                    break
            n = k + 1
            y = np.linalg.solve(np.triu(H[:n, :n]), g[:n])
            for i in range(n):
                x = x + y[i] * Z[i]
            r = b - A(x)

    # -- one nonlinear solve (generalized-alpha, or backward Euler) -------
    def _solve(self, dt, am, af, gam):
        """Predictor-multicorrector of Gomez et al. (24)-(27).  Returns
        (C_{n+1}, Cdot_{n+1}) in coefficient space, or None if Newton fails."""
        C0, D0 = self.uhat, self.udot_hat
        D = (gam - 1) / gam * D0                           # (24.2)
        C = C0.copy()                                      # (24.1)
        r0 = None
        for it in range(self.newton_max + 1):
            Dam = D0 + am * (D - D0)                       # (25.1)
            Caf = C0 + af * (C - C0)                       # (25.2)
            R = Dam - self._L_hat(Caf)
            rn = float(self.xp.sqrt((R * R).sum()))
            if not np.isfinite(rn):
                return None
            if r0 is None:
                r0 = rn
            if rn <= self.newton_tol * r0 or rn == 0.0:
                return C, D
            if it == self.newton_max:
                return None
            s = self._linearize(Caf)
            c = af * gam * dt
            K = lambda v: am * v - c * self._Jv(v, s)     # dR/dCdot_{n+1}
            Pinv = 1.0 / (am + c * (self.m + self.eps ** 2 * s["Mbar"] * self.m ** 2))
            dD, its = self._gmres(K, -R, Pinv, self.gmres_tol)   # (26)
            self.nnewton += 1; self.ngmres += its
            D = D + dD                                     # (27.1)
            C = C + gam * dt * dD                          # (27.2)
        return None

    def step(self):
        """One accepted step of Algorithm 1; returns the step size used."""
        xp = self.xp
        while True:
            dt = min(self.dt, self.dt_max)
            be = self._solve(dt, 1.0, 1.0, 1.0)            # 1: backward Euler
            ga = self._solve(dt, self.am, self.af, self.gam) if be is not None else None   # 2
            if ga is None:                                 # Newton failure: halve
                self.nreject += 1; self.nfail += 1
                self.dt = 0.5 * dt
                continue
            C, D = ga
            e = float(xp.sqrt(((be[0] - C) ** 2).sum()) / xp.sqrt((C * C).sum()))   # 3
            if self.adaptive and e > self.tol:             # 4-6
                self.nreject += 1
                self.dt = self.rho * np.sqrt(self.tol / e) * dt
                continue
            break
        self.uhat, self.udot_hat = C, D
        self.u = self._b(C)
        umin, umax = float(self.u.min()), float(self.u.max())
        self.umin, self.umax = min(self.umin, umin), max(self.umax, umax)
        self.t += dt
        self.nsteps += 1
        if self.adaptive:                                  # 8
            self.dt = self.rho * np.sqrt(self.tol / max(e, 1e-300)) * dt
        return dt
