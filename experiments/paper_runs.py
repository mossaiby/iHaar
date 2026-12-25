"""Phase-field computations of the paper, all with the linearly implicit Jacobian BDF2 scheme
(ihaar/bdf2.py and ihaar.degenerate.LinJacLogCH).

    python experiments/paper_runs.py time | space --model M | interface | circle
    python experiments/paper_runs.py drops --eps e018|e010 --N N [--gpu]
    python experiments/paper_runs.py seed --N N [--gpu]        Example III of Zhang & Wang (2010)

Results -> results/P_*.json (+ .npz fields).  The eps = 0.001 run on 4096^2 is
    python experiments/degenerate_ch.py --case lj_eps001 --N 4096 --noise-N 2048 --gpu
"""
import argparse, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from ihaar.core import Grid1D
from ihaar.bdf2 import LinJacPhaseField, run_to, run_fixed, graded_grid
from ihaar.degenerate import LinJacLogCH

RES = os.path.join(os.path.dirname(__file__), "..", "results")
EPS_V = 0.05                                        # smooth verification problem
T_V = dict(AC=2.0, CH=0.004, dCH=0.01)


def save(name, obj):
    with open(os.path.join(RES, name + ".json"), "w") as fh:
        json.dump(obj, fh, indent=1)


def to_np(a):
    return a.get() if hasattr(a, "get") else np.asarray(a)


def smooth_ic(N, model):
    x = (np.arange(N) + .5) / N
    X, Y = np.meshgrid(x, x, indexing="ij")
    u = 0.1 + 0.25 * np.cos(2 * np.pi * X) * np.cos(np.pi * Y) + 0.15 * np.cos(3 * np.pi * Y) * np.cos(np.pi * X)
    return 0.5 + 0.5 * u if model == "dCH" else u


def verif(N, model, n, scheme="ihwc4"):
    if model == "dCH":
        s = LinJacLogCH(N, EPS_V, bound=np.inf, gmres_tol=1e-12)
    else:
        s = LinJacPhaseField(N, EPS_V, model, scheme=scheme, gmres_tol=1e-12)
    s.initialize(smooth_ic(N, model))
    return run_fixed(s, T_V[model], n).u


def case_time():
    out = {}
    for m in T_V:
        ref = verif(64, m, 5120)
        ns = [20, 40, 80, 160, 320, 640]
        out[m] = dict(steps=ns, T=T_V[m], err=[float(np.abs(verif(64, m, n) - ref).max()) for n in ns])
        print(m, out[m], flush=True)
    save("P_time", out)


def case_space(model):
    Ns, Nf, n = [18, 54, 162], 486, 100
    out = {}
    for sc in (("ihwc4",) if model == "dCH" else ("ihwc2", "ihwc4")):
        ref = verif(Nf, model, n, sc); e = []
        for N in Ns:
            k = Nf // N
            e.append(float(np.abs(verif(N, model, n, sc) - ref[k // 2::k, k // 2::k]).max()))
        out[sc] = e
        print(model, sc, e, flush=True)
    save("P_space_" + model, dict(N=Ns, Nref=Nf, steps=n, T=T_V[model], **out))


def steady(s, u0):
    """March until the solution no longer changes."""
    s.initialize(u0)
    for _ in range(400):
        old = s.u.copy(); s.step()
        if s.t > 20 and np.abs(s.u - old).max() < 1e-13 * max(1.0, s.dt_old):
            break
    return s


def case_interface():
    """Steady planar interface of AC, eps = 0.01: five operators on uniform grids, D2 on graded grids."""
    eps = 0.01; ex = lambda x: np.tanh((x - 0.5) / (np.sqrt(2) * eps)); rows = []; gr = []
    kw = dict(tol=1e-4, gmres_tol=1e-13, dt0=1e-2, dt_max=50.0)
    for N in (32, 48, 64, 96, 128, 192, 256, 384):
        x = (np.arange(N) + .5) / N; row = dict(N=N, nodes_per_width=float(np.sqrt(2) * eps * N))
        for sc in ("fd2", "ihwc2", "ihwc4", "pade4", "spectral"):
            u0 = np.outer(ex(x), np.ones(N)); s = steady(LinJacPhaseField(N, eps, "AC", scheme=sc, **kw), u0)
            row[sc] = float(np.abs(s.u - u0).max()); row[sc + "_steps"] = s.nsteps
        rows.append(row); print(row, flush=True)
    gy = Grid1D.uniform(4, bc="N")
    for N in (16, 24, 32, 48, 64, 96, 128, 192):
        g = graded_grid(N, width=0.02); u0 = np.outer(ex(g.x), np.ones(4))
        s = steady(LinJacPhaseField(4, eps, "AC", grids=(g, gy), **kw), u0)
        gr.append(dict(N=N, err=float(np.abs(s.u - u0).max()), hmin=float(g.h.min()), hmax=float(g.h.max()), steps=s.nsteps))
        print(gr[-1], flush=True)
    save("P_interface", dict(eps=eps, uniform=rows, graded=gr))


def case_circle():
    eps, R0, T = 0.02, 0.3, 40.0; runs = []
    for N in (32, 64, 128, 256):
        for sc in ("ihwc2", "ihwc4"):
            s = LinJacPhaseField(N, eps, "AC", scheme=sc, tol=1e-5, gmres_tol=1e-8, dt0=1e-3)
            x = (np.arange(N) + .5) / N; X, Y = np.meshgrid(x, x, indexing="ij")
            s.initialize(np.tanh((R0 - np.hypot(X - .5, Y - .5)) / (np.sqrt(2) * eps)))
            R2 = lambda: float(s.w * ((1 + s.u) / 2).sum() / np.pi)
            t, r2, E = [0.0], [R2()], [s.energy()]
            while s.t < T:
                s.step(); t.append(s.t); r2.append(R2()); E.append(s.energy())
            k = np.array(t) > T / 4
            sl = float(np.polyfit(np.array(t)[k], np.array(r2)[k], 1)[0])
            runs.append(dict(N=N, scheme=sc, t=t, R2=r2, E=E, slope=sl, dev=sl / (-2 * eps ** 2) - 1,
                             dEmax=float(np.diff(E).max()), steps=s.nsteps, rejected=s.nreject, gmres=s.ngmres))
            print(N, sc, sl, runs[-1]["dev"], runs[-1]["dEmax"], s.nsteps, s.nreject, s.ngmres, flush=True)
    save("P_circle", dict(eps=eps, R0=R0, runs=runs))


LJ = dict(tol=2e-5, gmres_tol=5e-6, mbar="max", guess=True, single=True)   # as in the 4096^2 run


def case_drops(which, N, xp, tau_end):
    import degenerate_ch as d
    alpha, n0 = dict(e018=(3000.0, 64), e010=(1e4, 128))[which]
    taus = [10.0 ** k for k in np.arange(2, 8.01, 0.5)]
    d.run_log(N, alpha, tau_end / alpha ** 2, xp, snaps=[t / alpha ** 2 for t in taus], tag="P_" + which,
              cls=LinJacLogCH, noise_N=n0, resume=True, ckpt_every=120.0, **LJ)


def case_seed(N, xp, T=0.2):
    """Example III of Zhang & Wang, JCP 229 (2010): eps^2 = 1e-6, seed of amplitude 1e-3 on (0, 0.08)^2."""
    eps, W = 1e-3, 0.08
    x = (np.arange(N) + .5) / N
    g = np.where(x <= W, np.sin(2 * np.pi * x / W) ** 3, 0.0)
    s = LinJacPhaseField(N, eps, "CH", xp=xp, dt0=1e-8, **LJ)
    s.initialize(xp.asarray(1e-3 * np.outer(g, g)))
    m0 = s.mass(); rec = dict(t=[], E=[], steps=[], wall=[], gmres=[]); snaps = [1e-4, 3e-4, 1e-3, 1e-2, 0.1, T]
    st, su = [], []; nxt = 1e-7; t0 = time.perf_counter()
    while s.t < T:
        s.step()
        if s.t >= nxt or s.t >= T:
            nxt = s.t * 10 ** 0.05
            rec["t"].append(s.t); rec["E"].append(s.energy()); rec["steps"].append(s.nsteps)
            rec["wall"].append(time.perf_counter() - t0); rec["gmres"].append(s.ngmres)
            if len(rec["t"]) % 10 == 0:
                print(f"seed N={N} t={s.t:.2e} steps={s.nsteps} rej={s.nreject} gmres={s.ngmres} E={rec['E'][-1]:.5f} "
                      f"wall={rec['wall'][-1]:.0f}", flush=True)
        while snaps and s.t >= snaps[0]:
            st.append(s.t); su.append(to_np(s.u).astype(np.float32)); snaps.pop(0)
    out = dict(N=N, eps=eps, T=s.t, steps=s.nsteps, rejected=s.nreject, gmres=s.ngmres, wall=time.perf_counter() - t0,
               mass0=m0, mass_drift=abs(s.mass() - m0), umin=float(s.u.min()), umax=float(s.u.max()),
               device="gpu" if xp is not np else "cpu", rec=rec, snap_t=st)
    save(f"P_seed_N{N}", out)
    np.savez_compressed(os.path.join(RES, f"P_seed_N{N}.npz"), t=np.array(st), u=np.array(su))
    print({k: v for k, v in out.items() if k != "rec"}, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("case"); ap.add_argument("--model"); ap.add_argument("--eps"); ap.add_argument("--N", type=int)
    ap.add_argument("--tau", type=float); ap.add_argument("--workers", type=int, default=1, help="threads per cosine transform (CPU)"); ap.add_argument("--gpu", action="store_true")
    a = ap.parse_args()
    xp = np
    if a.gpu:
        import cupy as xp
    import scipy.fft
    scipy.fft.set_workers(a.workers).__enter__()
    if a.case == "drops":
        case_drops(a.eps, a.N, xp, a.tau or dict(e018=1e6, e010=1e6)[a.eps])
    elif a.case == "seed":
        case_seed(a.N, xp)
    elif a.case == "space":
        case_space(a.model)
    else:
        globals()["case_" + a.case]()
