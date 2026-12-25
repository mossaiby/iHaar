"""Figures and tables for reports/cahn_hilliard_comparison.md (results of degenerate_ch.py)."""
import json, os, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(__file__), "..")
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "reports", "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 9, "figure.dpi": 150})

# Paper 1, Fig. 16 (alpha = 3000, 64^2 and 128^2): step size read off the plot,
# lower envelope without the rejection dips.  (t, dt) pairs, Paper 1 time units.
P1_DT = np.array([(5e-7, 1.5e-7), (2e-6, 8e-8), (1e-5, 3e-7), (1e-4, 2e-6), (1e-3, 1e-5),
                  (5e-3, 3e-5), (8e-3, 2e-4), (1.5e-2, 5e-3)])


def paper1_steps(t_end):
    """Number of steps implied by the step-size curve of Paper 1, Fig. 16."""
    lt, ld = np.log(P1_DT[:, 0]), np.log(P1_DT[:, 1])
    t = np.logspace(np.log10(P1_DT[0, 0]), np.log10(t_end), 4000)
    dt = np.exp(np.interp(np.log(t), lt, ld))
    return float(np.trapezoid(1.0 / dt, t)) + P1_DT[0, 0] / P1_DT[0, 1]


def load(tag):
    out = {}
    for f in sorted(glob.glob(os.path.join(RES, f"E19_{tag}_N*.json"))):
        d = json.load(open(f))
        out[d["N"]] = d
    return dict(sorted(out.items()))


def steps_at(d, t):
    r = d["rec"]
    return int(np.interp(t, r["t"], r["steps"])), float(np.interp(t, r["t"], r["wall"]))


def fig_energy(cases):
    fig, axs = plt.subplots(1, len(cases), figsize=(3.3 * len(cases), 2.8), sharey=True)
    for ax, (title, runs) in zip(np.atleast_1d(axs), cases):
        for N, d in runs.items():
            r = d["rec"]
            ax.semilogx(r["t"], r["E"], label=f"$N={N}$")
        ax.set_title(title); ax.set_xlabel("$t$ (Paper 1 units)"); ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    np.atleast_1d(axs)[0].set_ylabel("free energy $E$")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "dlc_energy.png")); plt.close(fig)


def fig_dt(runs):
    fig, ax = plt.subplots(figsize=(4.2, 3))
    for N, d in runs.items():
        ax.loglog(d["dts"]["t"], d["dts"]["dt"], lw=0.6, label=f"ours, $N={N}$")
    ax.loglog(P1_DT[:, 0], P1_DT[:, 1], "k--o", ms=3, label="Paper 1, Fig. 16 (read off)")
    ax.set_xlabel("$t$"); ax.set_ylabel(r"$\Delta t$"); ax.grid(alpha=0.3); ax.legend(fontsize=7)
    ax.set_title(r"$\alpha=3000$ ($\varepsilon=0.0183$), $\bar c=0.63$")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "dlc_dt_A3000.png")); plt.close(fig)


def fig_dt_eps(E1, E3):
    fig, ax = plt.subplots(figsize=(4.2, 3))
    for lab, runs in ((r"$\varepsilon=0.01$", E1), (r"$\varepsilon=0.001$", E3)):
        for N, d in runs.items():
            ax.loglog(d["dts"]["t"], d["dts"]["dt"], lw=0.6, label=f"{lab}, $N={N}$")
    ax.loglog(P1_DT[:, 0], P1_DT[:, 1], "k--o", ms=3, label=r"Paper 1, $\alpha=3000$")
    ax.set_xlabel("$t$"); ax.set_ylabel(r"$\Delta t$"); ax.grid(alpha=0.3); ax.legend(fontsize=6)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "dlc_dt_eps.png")); plt.close(fig)


def fig_ga(tag, lin, ga, title, name):
    """Paper 1 time marching (generalized-alpha + Newton-GMRES) against the linear scheme."""
    fig, axs = plt.subplots(1, 3, figsize=(10, 2.9))
    for N, d in lin.items():
        axs[0].loglog(d["dts"]["t"], d["dts"]["dt"], lw=0.5, alpha=0.7, label=f"linear BDF2, $N={N}$")
        axs[1].loglog(d["rec"]["t"][1:], d["rec"]["steps"][1:], label=f"linear BDF2, $N={N}$")
        axs[2].loglog(d["rec"]["t"][1:], d["rec"]["wall"][1:], label=f"linear BDF2, $N={N}$")
    for N, d in ga.items():
        axs[0].loglog(d["dts"]["t"], d["dts"]["dt"], lw=1.2, label=rf"gen.-$\alpha$ Newton, $N={N}$")
        axs[1].loglog(d["rec"]["t"][1:], d["rec"]["steps"][1:], lw=1.8, label=rf"gen.-$\alpha$ Newton, $N={N}$")
        axs[2].loglog(d["rec"]["t"][1:], d["rec"]["wall"][1:], lw=1.8, label=rf"gen.-$\alpha$ Newton, $N={N}$")
    if tag == "A3000":
        axs[0].loglog(P1_DT[:, 0], P1_DT[:, 1], "k--o", ms=3, label="Paper 1, Fig. 16")
        tt = np.logspace(-6, np.log10(1.5e-2), 30)
        axs[1].loglog(tt, [paper1_steps(t) for t in tt], "k--", label="Paper 1 (from Fig. 16)")
    axs[0].set_ylabel(r"$\Delta t$"); axs[1].set_ylabel("accepted steps"); axs[2].set_ylabel("wall time [s]")
    for ax in axs:
        ax.set_xlabel("$t$"); ax.grid(alpha=0.3)
    axs[1].legend(fontsize=6)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, name)); plt.close(fig)


def fig_snaps(tag, N, name, nmax=8):
    z = np.load(os.path.join(RES, f"E19_{tag}_N{N}.npz"))
    t, u = z["t"], z["u"]
    idx = np.unique(np.linspace(0, len(t) - 1, min(nmax, len(t))).round().astype(int))
    fig, axs = plt.subplots(1, len(idx), figsize=(1.45 * len(idx), 1.75))
    for ax, i in zip(np.atleast_1d(axs), idx):
        ax.imshow(u[i].T, origin="lower", cmap="jet", vmin=0.0, vmax=1.0, extent=(0, 1, 0, 1))
        ax.set_title(f"$t={t[i]:.2e}$", fontsize=6); ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(pad=0.3); fig.savefig(os.path.join(FIG, name)); plt.close(fig)


def fig_linjac(lin, name="dlc_linjac_eps001.png"):
    """eps = 0.001, 2048^2: linear scheme from t = 0, then the Jacobian scheme (LinJacLogCH)
    from the linear run's last checkpoint; progress, step size and the final state."""
    f = os.path.join(RES, "E19_linjac_eps001_N2048.json")
    if not os.path.exists(f) or 2048 not in lin:
        return
    j = json.load(open(f)); L = j["log"]; d = lin[2048]; r = d["rec"]
    w0 = d["wall"]
    fig, axs = plt.subplots(1, 3, figsize=(10, 2.9), gridspec_kw=dict(width_ratios=[1, 1, 0.75]))
    axs[0].plot(np.array(r["wall"]) / 3600, np.array(r["t"]) * 1e6, label="linear BDF2")
    tw = np.r_[0.0, L["wall"]]; tt = np.r_[j["start"]["t"], L["t"]]
    axs[0].plot((w0 + tw) / 3600, tt * 1e6, lw=1.8, label="Jacobian BDF2 (GMRES)")
    rate = (r["t"][-1] - np.interp(r["wall"][-1] - 3600, r["wall"], r["t"])) / 3600
    axs[0].plot((w0 + tw) / 3600, (j["start"]["t"] + rate * tw) * 1e6, "k--", lw=0.8, label="linear, extrapolated")
    axs[0].set_xlabel("wall time [h]"); axs[0].set_ylabel(r"$t$ [$10^{-6}$]"); axs[0].legend(fontsize=6)
    axs[1].loglog(d["dts"]["t"], d["dts"]["dt"], lw=0.5, label="linear BDF2")
    axs[1].fill_between(L["t"], L["dt_min"], L["dt_max"], step="pre", alpha=0.3, color="C1",
                        label="Jacobian BDF2, range per 100 steps")
    axs[1].set_xlim(1e-7, 5e-6); axs[1].set_ylim(1e-13, 2e-8); axs[1].set_xlabel("$t$"); axs[1].set_ylabel(r"$\Delta t$"); axs[1].legend(fontsize=6)
    for ax in axs[:2]:
        ax.grid(alpha=0.3)
    u = np.load(os.path.join(RES, "E19_linjac_eps001_N2048.npz"))["u_end"]
    axs[2].imshow(u.T, origin="lower", cmap="jet", vmin=0.0, vmax=1.0, extent=(0, 1, 0, 1))
    axs[2].set_title(rf"$t={j['t_end'] * 1e6:.2f} \times 10^{{-6}}$", fontsize=8); axs[2].set_xticks([]); axs[2].set_yticks([])
    fig.suptitle(r"$\varepsilon=0.001$ ($\alpha=10^6$), $N=2048$, GPU", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, name)); plt.close(fig)


def fig_eps001_grids():
    """eps = 0.001 to t = 1e-4: the 4096^2 Jacobian run against the 2048^2 and 1024^2 runs."""
    from ch_anisotropy import a4_grad
    names = {1024: ["E19_eps001_b05_N1024"], 2048: ["E19_eps001_b05_N2048", "E19_lj_eps001_cont_N2048"],
             4096: ["E19_lj_eps001_N4096"]}
    if not all(os.path.exists(os.path.join(RES, f + e)) for v in names.values() for f in v for e in (".json", ".npz")):
        return
    D, snap = {}, {}
    for N, fs in names.items():
        D[N] = [json.load(open(os.path.join(RES, f + ".json"))) for f in fs]
        snap[N] = []
        for f in fs:
            z = np.load(os.path.join(RES, f + ".npz"))
            snap[N] += list(zip(z["t"], z["u"]))

    def at(N, t):
        ti, u = min(snap[N], key=lambda x: abs(np.log(x[0] / t)))
        assert abs(ti / t - 1) < 0.02, (N, t, ti)
        return u

    def show(ax, u, title):
        ax.imshow(u.T, origin="lower", cmap="jet", vmin=0.0, vmax=1.0, extent=(0, 1, 0, 1), interpolation="nearest")
        ax.set_title(title, fontsize=8); ax.set_xticks([]); ax.set_yticks([])

    def lab(t):
        e = int(np.floor(np.log10(t) + 1e-9)); m = round(t / 10.0 ** e)
        return rf"$t=10^{{{e}}}$" if m == 1 else rf"$t={m}\times10^{{{e}}}$"

    fig, axs = plt.subplots(2, 4, figsize=(9, 4.8))
    for ax, t in zip(axs.flat, (1e-8, 1e-7, 1e-6, 5e-6, 1e-5, 2e-5, 5e-5, 1e-4)):
        show(ax, at(4096, t), lab(t))
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.93, wspace=0.05, hspace=0.16); fig.savefig(os.path.join(FIG, "dlc_snap_lj_eps001.png")); plt.close(fig)

    fig, axs = plt.subplots(2, 3, figsize=(7.2, 5.0))
    for row, t in zip(axs, (1e-5, 1e-4)):
        for ax, N in zip(row, names):
            show(ax, at(N, t), rf"$N={N}$, {lab(t)}")
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.94, wspace=0.05, hspace=0.12); fig.savefig(os.path.join(FIG, "dlc_grid_eps001.png")); plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(10, 2.9))
    for c, N in zip(("C0", "C1", "C2"), names):
        for i, d in enumerate(D[N]):
            r = d["rec"]; l = rf"$N={N}$" if i == 0 else None
            axs[0].semilogx(r["t"][1:], r["E"][1:], c, label=l)
            t, dt = np.array(d["dts"]["t"]), np.array(d["dts"]["dt"])
            e = np.logspace(-10, -4, 61); k = np.digitize(t, e)      # median step per bin of log t
            b = [j for j in range(1, len(e)) if (k == j).sum() >= 5]
            axs[1].loglog([np.sqrt(e[j - 1] * e[j]) for j in b], [np.median(dt[k == j]) for j in b], c, label=l)
        q = [(t, a4_grad(np.asarray(u, float))[0]) for t, u in snap[N] if t > 5e-7]
        axs[2].semilogx(*zip(*q), c + "o-", ms=3, label=rf"$N={N}$")
    axs[0].set_xlim(1e-7, 1.2e-4); axs[0].set_ylim(-0.0575, -0.045); axs[0].set_ylabel("free energy $E$")
    axs[1].set_ylabel(r"median $\Delta t$"); axs[2].set_ylabel(r"grid anisotropy $a_4$"); axs[2].set_ylim(-0.05, 1.0)
    for ax in axs:
        ax.set_xlabel("$t$"); ax.grid(alpha=0.3); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "dlc_lj_eps001.png")); plt.close(fig)


def fig_paper2():
    d = json.load(open(os.path.join(RES, "E19_paper2_cpu.json")))
    fig, axs = plt.subplots(1, len(d) + 1, figsize=(2.0 * (len(d) + 1), 2.1))
    for r in d:
        axs[0].plot(r["hist"]["t"], r["hist"]["E"], label=f"Ex. {r['example']}")
    axs[0].set_xlim(0, 0.5); axs[0].set_xlabel("$t$"); axs[0].set_ylabel("$E$"); axs[0].legend(fontsize=6)
    axs[0].grid(alpha=0.3)
    for ax, r in zip(axs[1:], d):
        u = np.load(os.path.join(RES, f"E19_paper2_{r['example']}.npz"))["u"]
        ax.imshow(u.T, origin="lower", cmap="gray", vmin=-1, vmax=1, extent=(0, 1, 0, 1))
        ax.set_title(f"Ex. {r['example']}, $t={r['T']:g}$", fontsize=7); ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(pad=0.3); fig.subplots_adjust(top=0.86)
    fig.savefig(os.path.join(FIG, "paper2_examples.png")); plt.close(fig)


def fig_paper2res(name="III"):
    """Paper 2's Example III at h = 0.01 (eps/h = 0.1) against the resolved run (eps/h = 2)."""
    f = os.path.join(RES, f"E19_paper2res_{name}.json")
    if not os.path.exists(f):
        return
    d = json.load(open(f)); z = np.load(os.path.join(RES, f"E19_paper2res_{name}.npz"))
    coarse = next(r for r in json.load(open(os.path.join(RES, "E19_paper2_cpu.json"))) if r["example"] == name)
    u0 = np.load(os.path.join(RES, f"E19_paper2_{name}.npz"))["u"]
    fig, axs = plt.subplots(1, 6, figsize=(12, 2.5))
    t, E = np.array(d["hist"]["t"]), np.array(d["hist"]["E"])
    axs[0].semilogx(t[1:], E[1:], label=f"$N={d['N']}$, $\\varepsilon/h={d['eps_over_h']:.1f}$")
    tc, Ec = np.array(coarse["hist"]["t"]), np.array(coarse["hist"]["E"])
    axs[0].semilogx(tc[1:], Ec[1:], "--", label="$N=100$, $\\varepsilon/h=0.1$")
    axs[0].set_xlim(1e-5, 5); axs[0].set_xlabel("$t$"); axs[0].set_ylabel("$E$"); axs[0].legend(fontsize=6)
    axs[0].grid(alpha=0.3)
    axs[1].imshow(u0.T, origin="lower", cmap="gray", vmin=-1, vmax=1, extent=(0, 1, 0, 1))
    axs[1].set_title(f"$N=100$, $t={coarse['T']:g}$", fontsize=7)
    for ax, ti, ui in zip(axs[2:], z["t"], z["u"]):
        ax.imshow(ui.T, origin="lower", cmap="gray", vmin=-1, vmax=1, extent=(0, 1, 0, 1))
        ax.set_title(f"$N={d['N']}$, $t={ti:.1e}$", fontsize=7)
    for ax in axs[1:]:
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(pad=0.6); fig.subplots_adjust(top=0.86)
    fig.savefig(os.path.join(FIG, f"paper2_res_{name}.png")); plt.close(fig)


def table_runs(runs, t_cmp):
    rows = []
    for tag, rr in runs:
        for N, d in rr.items():
            s_cmp, w_cmp = steps_at(d, t_cmp) if d["t_end"] >= t_cmp else (None, None)
            rows.append(dict(case=tag, N=N, dofs=d["dofs"], device=d["device"], t_end=d["t_end"], steps=d["steps"],
                             rejected=d["rejected"], wall=d["wall"], ms_trial=1e3 * d["wall_per_trial"],
                             steps_cmp=s_cmp, wall_cmp=w_cmp, E_end=d["rec"]["E"][-1],
                             umin=d["umin_hist"], umax=d["umax_hist"], mass=d["mass_drift"]))
    return rows


if __name__ == "__main__":
    A3 = load("A3000"); E1 = load("eps01"); E3 = load("eps001_b05")   # bound 0.05; 1024^2 and 2048^2
    cases = [(r"$\alpha=3000$ ($\varepsilon=0.0183$)", A3), (r"$\varepsilon=0.01$ ($\alpha=10^4$)", E1)]
    if E3:
        cases.append((r"$\varepsilon=0.001$ ($\alpha=10^6$)", E3))
    fig_energy(cases)
    fig_dt(A3)
    fig_dt_eps(E1, E3)
    if 128 in A3: fig_snaps("A3000", 128, "dlc_snap_A3000.png")
    if E1: fig_snaps("eps01", max(E1), "dlc_snap_eps01.png")
    if E3: fig_snaps("eps001_b05", max(E3), "dlc_snap_eps001.png")
    fig_linjac(E3)
    fig_eps001_grids()
    GA3 = load("ga_A3000"); GE1 = load("ga_eps01"); GE3 = load("ga_eps001")
    if GA3:
        fig_ga("A3000", A3, GA3, r"$\alpha=3000$ ($\varepsilon=0.0183$)", "dlc_ga_A3000.png")
    if GE1:
        fig_ga("eps01", E1, GE1, r"$\varepsilon=0.01$ ($\alpha=10^4$)", "dlc_ga_eps01.png")
    if GE3:
        fig_ga("eps001", E3, GE3, r"$\varepsilon=0.001$ ($\alpha=10^6$)", "dlc_ga_eps001.png")
        fig_snaps("ga_eps001", max(GE3), "dlc_snap_ga_eps001.png")
    fig_paper2()
    fig_paper2res("III")
    t_cmp = 1.5e-2
    print(f"Paper 1 steps to t={t_cmp}: {paper1_steps(t_cmp):.0f} (from Fig. 16)")
    for r in table_runs([("A3000", A3), ("eps01", E1), ("eps001", E3), ("ga_A3000", GA3), ("ga_eps01", GE1), ("ga_eps001", GE3)], t_cmp):
        print(r)
    for r in json.load(open(os.path.join(RES, "E19_paper2_cpu.json"))):
        print({k: v for k, v in r.items() if k != "hist"})
