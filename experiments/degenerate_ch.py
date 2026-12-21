"""Cahn-Hilliard with degenerate mobility M = u(1-u) and logarithmic free energy
(theta = 3/2), compared with Gomez, Calo, Bazilevs & Hughes, CMAME 197 (2008)
4333-4352 ("Paper 1"), and quartic-potential timings for the examples of Zhang &
Wang, JCP 229 (2010) 7361-7372 ("Paper 2").

    python experiments/degenerate_ch.py --case A3000 [--gpu]
    python experiments/degenerate_ch.py --case eps01 [--gpu]
    python experiments/degenerate_ch.py --case eps001 --gpu
    python experiments/degenerate_ch.py --case paper2 [--gpu]

Times are reported in Paper 1's units, t_G = eps^2 t (alpha = 1/eps^2).
Results -> results/E19_<case>_N<N>.json (+ .npz with snapshots).
"""
import json, os, pickle, sys, time, argparse
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ihaar.degenerate import DegenerateLogCH, GenAlphaLogCH, LinJacLogCH
from ihaar.phasefield import SAVPhaseField

ROOT = os.path.join(os.path.dirname(__file__), "..")
RES = os.path.join(ROOT, "results")
os.makedirs(RES, exist_ok=True)

CBAR, NOISE = 0.63, 0.05
SLEEP_GAP = 300.0   # [s] a single step longer than this is taken as the machine sleeping


def to_np(a):
    return a.get() if hasattr(a, "get") else np.asarray(a)


def coarse(u, nmax=512):
    u = to_np(u)
    k = max(1, u.shape[0] // nmax)
    return u[::k, ::k].astype(np.float32)


def run_log(N, alpha, T, xp=np, wall_max=np.inf, snaps=(), seed=0, tag="", cls=None,
            resume=False, ckpt_every=600.0, noise_N=None, init=None, **kw):
    """Integrate to t_G = T (Paper 1 units), until wall_max seconds, or until the
    file results/<name>.stop appears (then the results are written as usual).
    The state is saved to results/<name>.ckpt.pkl every ckpt_every seconds and
    at the end; resume=True continues from it.
    noise_N: draw the random initial data on a noise_N^2 grid and repeat each value
    on (N/noise_N)^2 points, so that runs on refined grids start from the same data.
    init: pickle with a solver state (key "state") to start from instead."""
    eps = alpha ** -0.5
    name = f"E19_{tag}_N{N}"
    ckpt = os.path.join(RES, name + ".ckpt.pkl")
    stopfile = os.path.join(RES, name + ".stop")
    s = (cls or DegenerateLogCH)(N, eps, xp=xp, dt0=1e-3 / alpha ** 2 * alpha, **kw)  # dt0_G = 1e-3/alpha^2
    rng = np.random.default_rng(seed)
    n0 = noise_N or N
    u0 = CBAR + rng.uniform(-NOISE, NOISE, (n0, n0))
    if n0 != N:
        u0 = np.kron(u0, np.ones((N // n0, N // n0)))
    s.initialize(xp.asarray(u0))
    if init and not resume:
        with open(init, "rb") as fh:
            s.set_state(pickle.load(fh)["state"])
        print(f"  {tag} N={N}: started from {os.path.basename(init)} at t_G={s.t / alpha:.3e}", flush=True)
    m0 = s.mass()
    rec = dict(t=[], E=[], M2=[], M3=[], M10=[], umin=[], umax=[], steps=[], wall=[],
               rej=[], rej_bound=[], rej_err=[], rej_newton=[], newton=[], gmres=[])
    dts = dict(t=[], dt=[])
    snap_t, snap_u = [], []
    snaps = list(snaps)
    nxt, wall0 = 1e-10, 0.0
    if resume and os.path.exists(ckpt):
        with open(ckpt, "rb") as fh:
            c = pickle.load(fh)
        s.set_state(c["state"])
        m0, rec, dts, snap_t, snap_u, snaps, nxt, wall0 = (c[k] for k in
            ("m0", "rec", "dts", "snap_t", "snap_u", "snaps", "nxt", "wall"))
        for k in ("rej", "rej_bound", "rej_err", "rej_newton", "newton", "gmres"):
            rec.setdefault(k, [None] * len(rec["t"]))
        print(f"  {tag} N={N}: resumed at t_G={s.t / alpha:.3e} steps={s.nsteps} wall={wall0:.0f}s", flush=True)

    paused = [0.0]                       # time the machine slept (perf_counter keeps counting)

    def elapsed():
        return wall0 + time.perf_counter() - t0 - paused[0]

    def record():
        rec["t"].append(s.t / alpha); rec["E"].append(s.energy())
        for k in (2, 3, 10):
            rec[f"M{k}"].append(s.moment(k, CBAR))
        rec["umin"].append(float(s.u.min())); rec["umax"].append(float(s.u.max()))
        rec["steps"].append(s.nsteps); rec["wall"].append(elapsed())
        rec["rej"].append(s.nreject); rec["rej_bound"].append(s.nbound); rec["rej_err"].append(s.nerr)
        rec["rej_newton"].append(getattr(s, "nfail", 0))
        rec["newton"].append(getattr(s, "nnewton", 0)); rec["gmres"].append(getattr(s, "ngmres", 0))

    def save_ckpt():
        c = dict(state=s.get_state(), m0=m0, rec=rec, dts=dts, snap_t=snap_t, snap_u=snap_u,
                 snaps=snaps, nxt=nxt, wall=elapsed())
        with open(ckpt + ".tmp", "wb") as fh:
            pickle.dump(c, fh, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(ckpt + ".tmp", ckpt)

    if xp is not np:
        xp.cuda.Device().synchronize()
    t0 = time.perf_counter()
    if not rec["t"]:
        record()
    last_ckpt = last_check = time.perf_counter()
    stopped = None
    try:
        while s.t / alpha < T and elapsed() < wall_max:
            ts = time.perf_counter()
            dt = s.step()
            gap = time.perf_counter() - ts
            if gap > SLEEP_GAP:          # no step takes this long: the machine was asleep
                paused[0] += gap
                print(f"  {tag} N={N}: {gap:.0f}s step excluded from wall time (sleep)", flush=True)
            tg = s.t / alpha
            if s.nsteps % (10 if cls is None else 1) == 0:
                dts["t"].append(tg); dts["dt"].append(dt / alpha)
            if tg >= nxt:
                record(); nxt = tg * 10 ** 0.05
                if len(rec["t"]) % 10 == 0:
                    print(f"  {tag} N={N}: t_G={tg:.3e} steps={s.nsteps} rej={s.nreject} "
                          f"(bound {s.nbound}, error {s.nerr}, newton {getattr(s, 'nfail', 0)}) "
                          f"wall={rec['wall'][-1]:.0f}s E={rec['E'][-1]:.5f}"
                          + (f" newton={s.nnewton} gmres={s.ngmres}" if hasattr(s, "nnewton") else ""), flush=True)
            while snaps and tg >= snaps[0]:
                snap_t.append(tg); snap_u.append(coarse(s.u)); snaps.pop(0)
            now = time.perf_counter()
            if now - last_check > 30.0:
                last_check = now
                if os.path.exists(stopfile):
                    os.remove(stopfile); stopped = "stop file"
                    break
            if now - last_ckpt > ckpt_every:
                last_ckpt = now
                save_ckpt()
    except KeyboardInterrupt:
        stopped = "interrupt"
    if xp is not np:
        xp.cuda.Device().synchronize()
    wall = elapsed()
    save_ckpt()
    record()
    snap_t.append(s.t / alpha); snap_u.append(coarse(s.u))
    out = dict(N=N, alpha=alpha, eps=eps, theta=s.theta, A=s.A, S=s.S, tol=s.tol, bound=s.bound, T_target=T,
               t_end=s.t / alpha, steps=s.nsteps, rejected=s.nreject, rejected_bound=s.nbound,
               rejected_error=s.nerr, stopped=stopped,
               transforms=s.ntransforms, wall=wall, wall_per_trial=wall / (s.nsteps + s.nreject),
               dofs=N * N, mass_drift=abs(s.mass() - m0) / m0, umin_hist=s.umin, umax_hist=s.umax,
               device="gpu" if xp is not np else "cpu", rec=rec, dts=dts, snap_t=snap_t,
               scheme=type(s).__name__, newton=getattr(s, "nnewton", None), gmres=getattr(s, "ngmres", None),
               newton_fail=getattr(s, "nfail", None))
    with open(os.path.join(RES, name + ".json"), "w") as fh:
        json.dump(out, fh, indent=1)
    np.savez_compressed(os.path.join(RES, name + ".npz"), t=np.array(snap_t), u=np.array(snap_u))
    print(f"{name}: t_G={s.t / alpha:.3e} steps={s.nsteps} rej={s.nreject} ({s.nbound} bound) "
          f"wall={wall:.1f}s ({1e3 * out['wall_per_trial']:.2f} ms/trial) E={rec['E'][-1]:.5f} "
          f"u in [{s.umin:.3f}, {s.umax:.3f}] mass drift {out['mass_drift']:.1e}"
          + (f" newton={s.nnewton} gmres={s.ngmres} fail={s.nfail}" if hasattr(s, "nnewton") else ""), flush=True)
    return out


# ---------------------------------------------------------------------------
# Paper 2: quartic potential, unit mobility, u_t = Lap(W'(u) - eps^2 Lap u),
# W = gamma/4 (u^2-1)^2, h = 0.01 (N = 100), Dt = 0.001, Neumann.
# Our SAVPhaseField solves u_t = Lap(f(u) - eps^2 Lap u), f = u^3 - u; gamma
# is absorbed by the scaling u_t = gamma Lap(f(u) - (eps^2/gamma) Lap u):
# t_ours = gamma t, eps_ours^2 = eps^2/gamma.
# ---------------------------------------------------------------------------
PAPER2 = [  # name, eps^2, gamma, T, S (stabilization, ours)
    ("I", 1e-4, 1.0, 40.0),
    ("II", 4e-4, 1.0, 5.0),
    ("III", 1e-6, 1.0, 5.0),
    ("IV", 1e-6, 0.1, 10.0),
]


def paper2_initial(name, N):
    """Initial data of Zhang & Wang, Sec. 4.2, on our cell-centred nodes (h = 1/N).

    g0(x; x0, T) = sin^3(2 pi (x - x0) / T) on 0 <= x - x0 <= T, G = g0(x) g0(y).
    Example I: 1e-3 sin^3(pi x / 8h) sin^3(pi y / 8h) on (0, 8h)^2, plus a broad
    negative patch.  The paper prints it as -1e-3 sin^3(pi x / 2) sin^3(pi (1-y) / 2)
    on (0,1/2) x (1/2,1), which does not match its Fig. 1 (a patch growing toward
    a corner); we place it on (1/2,1) x (0,1/2), darkest at the corner (1, 0)."""
    h = 1.0 / N
    x = (np.arange(N) + 0.5) * h
    X, Y = np.meshgrid(x, x, indexing="ij")
    T = 8 * h

    def g0(z, z0):
        r = z - z0
        return np.where((r >= 0) & (r <= T), np.sin(2 * np.pi * r / T) ** 3, 0.0)

    if name == "I":
        u = np.where((X < T) & (Y < T), 1e-3 * np.sin(np.pi * X / T) ** 3 * np.sin(np.pi * Y / T) ** 3, 0.0)
        u += np.where((X > 0.5) & (Y < 0.5), -1e-3 * np.sin(np.pi * X / 2) ** 3 * np.sin(np.pi * (1 - Y) / 2) ** 3, 0.0)
        return u
    x0 = 0.5 if name == "II" else 0.0
    return 1e-3 * g0(X, x0) * g0(Y, x0)


def run_paper2(xp=np, N=100, dt_paper=1e-3, S=2.0, seed=0, nrep=1):
    rows = []
    for name, eps2, gam, T in PAPER2:
        eps = np.sqrt(eps2 / gam)
        dt = gam * dt_paper
        nsteps = int(round(T / dt_paper))
        u0 = paper2_initial(name, N)
        s = SAVPhaseField(N, 2, eps=eps, dt=dt, model="CH", order=4, xp=xp, S=S)
        s.initialize(xp.asarray(u0))
        m0 = s.mass(s.u)
        # Paper 2 plots W = gamma/4 (u^4 - 2u^2), i.e. our energy minus |Omega|/4, times gamma
        Ep = lambda: gam * (s.energy(s.u, s.uhat) - 0.25)
        hist = dict(t=[0.0], E=[Ep()])
        rec_every = max(1, nsteps // 400)
        wall = 0.0
        for n in range(nsteps):
            if xp is not np:
                xp.cuda.Device().synchronize()
            t0 = time.perf_counter()
            s.step()
            if xp is not np:
                xp.cuda.Device().synchronize()
            wall += time.perf_counter() - t0
            if (n + 1) % rec_every == 0:
                hist["t"].append((n + 1) * dt_paper); hist["E"].append(Ep())
        u = to_np(s.u)
        row = dict(example=name, eps2=eps2, gamma=gam, T=T, N=N, dofs=N * N, dt=dt_paper, steps=nsteps, S=S,
                   wall=wall, ms_per_step=1e3 * wall / nsteps, E0=hist["E"][0], E_end=hist["E"][-1],
                   mass_drift=abs(s.mass(s.u) - m0), umin=float(u.min()), umax=float(u.max()),
                   eps_over_h=float(np.sqrt(eps2) * N), device="gpu" if xp is not np else "cpu")
        print(row, flush=True)
        row["hist"] = hist
        rows.append(row)
        np.savez_compressed(os.path.join(RES, f"E19_paper2_{name}.npz"), u=u.astype(np.float32))
    with open(os.path.join(RES, "E19_paper2_" + ("gpu" if xp is not np else "cpu") + ".json"), "w") as fh:
        json.dump(rows, fh, indent=1)
    return rows


def run_paper2_resolved(xp=np, N=2048, name="III", S=2.0,
                        stages=((1e-7, 2000), (1e-6, 2000), (1e-5, 2000), (1e-4, 2000))):
    """Example III of Paper 2 with the interface resolved (eps/h = 2 at N = 2048),
    staged step sizes; compare with the h = 0.01 run (eps/h = 0.1)."""
    eps2, gam = dict((r[0], (r[1], r[2])) for r in PAPER2)[name]
    eps = np.sqrt(eps2 / gam)
    s = SAVPhaseField(N, 2, eps=eps, dt=stages[0][0] * gam, model="CH", order=4, xp=xp, S=S, transform="dct")
    s.initialize(xp.asarray(paper2_initial(name, N)))
    t, wall, snaps, hist = 0.0, 0.0, [], dict(t=[0.0], E=[gam * (s.energy(s.u, s.uhat) - 0.25)])
    for dt, n in stages:
        _set_dt(s, dt * gam)
        for k in range(n):
            if xp is not np:
                xp.cuda.Device().synchronize()
            t0 = time.perf_counter(); s.step()
            if xp is not np:
                xp.cuda.Device().synchronize()
            wall += time.perf_counter() - t0
            t += dt
            if (k + 1) % 100 == 0:
                hist["t"].append(t); hist["E"].append(gam * (s.energy(s.u, s.uhat) - 0.25))
        snaps.append((t, coarse(s.u)))
        print(f"resolved Ex {name}: t={t:.3e} E={hist['E'][-1]:.5f} wall={wall:.1f}s", flush=True)
    out = dict(example=name, N=N, eps_over_h=float(eps * np.sqrt(gam) * N), stages=stages, steps=sum(n for _, n in stages),
               wall=wall, ms_per_step=1e3 * wall / sum(n for _, n in stages), hist=hist, snap_t=[a for a, _ in snaps],
               device="gpu" if xp is not np else "cpu")
    with open(os.path.join(RES, f"E19_paper2res_{name}.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    np.savez_compressed(os.path.join(RES, f"E19_paper2res_{name}.npz"), t=np.array([a for a, _ in snaps]),
                        u=np.array([b for _, b in snaps]))
    return out


def _set_dt(s, dt):
    """Change the step of a SAVPhaseField and restart BDF2 with a BDF1 step."""
    s.dt = dt
    s.S1 = 1.0 + dt * s.G * (s.eps ** 2 * s.mlap + s.S)
    s.S2 = 3.0 + 2.0 * dt * s.G * (s.eps ** 2 * s.mlap + s.S)
    s.u_old = None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--N", type=int, nargs="*")
    ap.add_argument("--T", type=float)
    ap.add_argument("--wall", type=float, default=np.inf)
    ap.add_argument("--bound", type=float, help="allowed overshoot of u outside [0, 1] (linear scheme)")
    ap.add_argument("--tol", type=float, help="time-error tolerance")
    ap.add_argument("--suffix", default="", help="appended to the result name, e.g. _b05")
    ap.add_argument("--resume", action="store_true", help="continue from results/<name>.ckpt.pkl")
    ap.add_argument("--ckpt", type=float, default=600.0, help="checkpoint interval [s]")
    ap.add_argument("--noise-N", dest="noise_N", type=int, help="grid of the random initial data (lj_eps001)")
    ap.add_argument("--init", help="pickle with a solver state to start from (lj_eps001)")
    a = ap.parse_args()
    extra = dict(resume=a.resume, ckpt_every=a.ckpt)
    if a.bound is not None:
        extra["bound"] = a.bound
    if a.tol is not None:
        extra["tol"] = a.tol
    if a.gpu:
        import cupy as xp
    else:
        xp = np
    fig6 = [2.011e-6, 4.243e-6, 8.327e-6, 1.605e-5, 3.118e-5, 6.098e-5, 1.324e-4, 2.656e-4]  # Paper 1, Fig. 6
    decades = [10.0 ** k for k in range(-11, 0)]
    snaps = sorted(fig6 + decades)
    if a.case == "A3000":
        for N in a.N or [64, 128, 256]:
            run_log(N, 3000.0, a.T or 4e-2, xp, a.wall, snaps, tag="A3000" + a.suffix, **extra)
    elif a.case == "A6000":
        for N in a.N or [128, 256]:
            run_log(N, 6000.0, a.T or 4e-2, xp, a.wall, snaps, tag="A6000" + a.suffix, **extra)
    elif a.case == "eps01":
        for N in a.N or [128, 256, 512]:
            run_log(N, 1e4, a.T or 4e-2, xp, a.wall, snaps, tag="eps01" + a.suffix, **extra)
    elif a.case == "eps001":
        # separation time scales like 1/alpha^2 (Paper 1 Fig. 6 times x (3000/1e6)^2)
        sep = [t * (3000 / 1e6) ** 2 for t in fig6[:4]]
        for N in a.N or [1024, 2048]:
            run_log(N, 1e6, a.T or 4e-2, xp, a.wall, sorted(sep + decades), tag="eps001" + a.suffix, **extra)
    elif a.case.startswith("ga_"):          # Paper 1's time marching: ga_A3000, ga_eps01, ga_eps001
        alpha = dict(A3000=3000.0, A6000=6000.0, eps01=1e4, eps001=1e6)[a.case[3:]]
        sn = snaps if alpha < 1e5 else sorted([t * (3000 / alpha) ** 2 for t in fig6[:4]] + decades)
        for N in a.N or [64]:
            run_log(N, alpha, a.T or 1.0, xp, a.wall, sn + [0.3, 1.0], tag=a.case + a.suffix,
                    cls=GenAlphaLogCH, **extra)
    elif a.case == "lj_eps001":            # linearly implicit Jacobian BDF2 (GMRES in float32)
        sep = [t * (3000 / 1e6) ** 2 for t in fig6[:4]]
        lj = dict(tol=a.tol or 2e-5, gmres_tol=5e-6, mbar="max", guess=True, single=True,
                  noise_N=a.noise_N, init=a.init, resume=a.resume, ckpt_every=a.ckpt)
        for N in a.N or [4096]:
            run_log(N, 1e6, a.T or 1e-4, xp, a.wall, sorted(sep + decades + [2e-6, 5e-6, 2e-5, 5e-5]),
                    tag="lj_eps001" + a.suffix, cls=LinJacLogCH, **lj)
    elif a.case == "paper2":
        run_paper2(xp)
    elif a.case == "paper2res":
        run_paper2_resolved(xp, N=(a.N or [2048])[0])
