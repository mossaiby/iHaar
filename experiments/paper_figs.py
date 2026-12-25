"""Data, field images and tables of the phase-field examples of paper/main.tex.

    python experiments/paper_figs.py

Reads results/P_*.json, results/E19_P_*.json/.npz and results/E19_lj_eps001_N4096.json/.npz (written by
paper_runs.py and degenerate_ch.py); writes paper/Figures/data/*.csv, paper/Figures/*.pdf (fields only; the
graphs are gnuplot scripts) and paper/tables/p_*.tex. Scaled time is tau = t/eps^2, with t the time of the
model; the stored runs use Gomez et al.'s time eps^2 t, so tau = alpha^2 t_G with alpha = 1/eps^2.
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import label

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ch_anisotropy import a4_grad
from export_plot_data import write, R, RES, ROOT

FIG = os.path.join(ROOT, "paper", "Figures"); TAB = os.path.join(ROOT, "paper", "tables")
plt.rcParams.update({"font.family": "STIX Two Text", "mathtext.fontset": "stix", "pdf.fonttype": 42, "font.size": 8,
                     "savefig.dpi": 300})
DROPS = [("e018", 64), ("e018", 128), ("e018", 256), ("e010", 128), ("e010", 256), ("e010", 512), ("e001", 4096)]
# full-grid value of a4 for the 4096^2 state at tau = 1e8 (ch_anisotropy.py on the checkpoint, which is too
# large to keep here); the stored snapshots are 512^2 subsamples
A4_4096, FULL = 0.055, 512


def drop_run(e, N):
    name = "E19_lj_eps001_N4096" if e == "e001" else f"E19_P_{e}_N{N}"
    p = os.path.join(RES, name)
    if not os.path.exists(p + ".json"):
        return None
    d = json.load(open(p + ".json")); z = np.load(p + ".npz")
    d["snaps"] = [(t * d["alpha"] ** 2, u.astype(float)) for t, u in zip(z["t"], z["u"])]
    d["tau"] = np.array(d["rec"]["t"]) * d["alpha"] ** 2
    return d


def snap(d, tau):
    return min(d["snaps"], key=lambda s: abs(np.log(s[0] / tau)))


def drops(u):
    return int(label(u < 0.5)[1])


def tex(v, d=1):
    if v == 0:
        return "$0$"
    m, e = ("%.*e" % (d, v)).split("e")
    return r"$%s\times10^{%d}$" % (m, int(e))


def big(n):
    return "$" + f"{n:,}".replace(",", "{,}") + "$"


def table(name, spec, head, rows):
    with open(os.path.join(TAB, name + ".tex"), "w", newline="\n") as f:
        f.write("\\begin{tabular}{%s}\n\\toprule\n%s\\\\\n\\midrule\n" % (spec, head))
        f.write("\\\\\n".join(r if isinstance(r, str) else " & ".join(r) for r in rows) + "\\\\\n\\bottomrule\n\\end{tabular}\n")


def rates(e, n):
    return ["--"] + ["$%.2f$" % (np.log(a / b) / np.log(q / p)) for a, b, p, q in zip(e, e[1:], n, n[1:])]


def convergence():
    T = R("P_time"); S = {m: R("P_space_" + m) for m in ("AC", "CH", "dCH")}
    ms = ("AC", "CH", "dCH")
    write("pf_time", ["n", "AC", "CH", "dCH"], [T["AC"]["steps"]] + [T[m]["err"] for m in ms])
    write("pf_space", ["N", "AC", "CH", "dCH", "AC_D2", "CH_D2"],
          [S["AC"]["N"]] + [S[m]["ihwc4"] for m in ms] + [S["AC"]["ihwc2"], S["CH"]["ihwc2"]])
    n = T["AC"]["steps"]; rt = {m: rates(T[m]["err"], n) for m in ms}
    table("p_time", "r cc cc cc", r"steps & AC & rate & CH & rate & degenerate CH & rate",
          [[f"${k}$"] + sum(([tex(T[m]["err"][i]), rt[m][i]] for m in ms), []) for i, k in enumerate(n)])
    N = S["AC"]["N"]; cols = [("AC", "ihwc2"), ("CH", "ihwc2"), ("AC", "ihwc4"), ("CH", "ihwc4"), ("dCH", "ihwc4")]
    rs = [rates(S[m][s], N) for m, s in cols]
    table("p_space", "r cc cc cc cc cc",
          r"$N$ & AC, $\mathbf{D}_2$ & rate & CH, $\mathbf{D}_2$ & rate & AC & rate & CH & rate & degenerate CH & rate",
          [[f"${k}$"] + sum(([tex(S[m][s][i]), rs[j][i]] for j, (m, s) in enumerate(cols)), []) for i, k in enumerate(N)])


def interface():
    d = R("P_interface"); u, g = d["uniform"], d["graded"]
    ks = ["fd2", "ihwc2", "ihwc4", "pade4", "spectral"]
    write("pf_interface", ["N"] + ks + ["N_graded", "graded"],
          [[r["N"] for r in u]] + [[max(r[k], 1e-15) for r in u] for k in ks] + [[r["N"] for r in g], [r["err"] for r in g]])
    gr = {r["N"]: r["err"] for r in g}
    table("p_interface", "rc ccccc c", r"$N$ & $\varepsilon/h$ & three-point & $\mathbf{D}_2$ & $\mathbf{D}_2^{(4)}$ & compact & "
          r"pseudo-spectral & $\mathbf{D}_2$, graded",
          [[f"${r['N']}$", "$%.2f$" % (d["eps"] * r["N"])] + [tex(r[k]) for k in ks] + [tex(gr[r["N"]]) if r["N"] in gr else "--"] for r in u])


def circle():
    d = R("P_circle"); r = {(x["N"], x["scheme"]): x for x in d["runs"]}
    cols, hdr = [], []
    for N in (32, 64, 256):
        cols += [r[N, "ihwc4"]["t"], r[N, "ihwc4"]["R2"]]; hdr += [f"t{N}", f"R2_{N}"]
    write("pf_circle", hdr, cols)
    table("p_circle", "rc cc cc rr", r"& & \multicolumn{2}{c}{$\mathbf{D}_2$} & \multicolumn{2}{c}{$\mathbf{D}_2^{(4)}$} & & GMRES\\"
          "\n" r"$N$ & $\varepsilon/h$ & slope & deviation & slope & deviation & steps & per step",
          [[f"${N}$", "$%.2f$" % (d["eps"] * N)] + sum((["$%.3f\\times10^{-4}$" % (r[N, s]["slope"] * 1e4), "$%.1f\\%%$" % (100 * r[N, s]["dev"])]
           for s in ("ihwc2", "ihwc4")), []) + ["$%d$" % r[N, "ihwc4"]["steps"], "$%.1f$" % (r[N, "ihwc4"]["gmres"] / r[N, "ihwc4"]["steps"])]
           for N in (32, 64, 128, 256)])
    print("circle max dE", max(x["dEmax"] for x in d["runs"]))


def drop_figures():
    D = {(e, N): drop_run(e, N) for e, N in DROPS}; D = {k: v for k, v in D.items() if v}
    fine = [k for k in (("e018", 256), ("e010", 512), ("e001", 4096)) if k in D]
    cols, hdr = [], []
    for k in fine:                                           # energy against scaled time
        cols += [D[k]["tau"][1:], D[k]["rec"]["E"][1:]]; hdr += ["tau_" + k[0], "E_" + k[0]]
    for k in ((("e010", 128),) if ("e010", 128) in D else ()):
        cols += [D[k]["tau"][1:], D[k]["rec"]["E"][1:]]; hdr += ["tau_coarse", "E_coarse"]
    write("pf_energy", hdr, cols)
    cols, hdr = [], []
    for k in fine:                                           # step size (median per bin) and GMRES iterations per trial
        d = D[k]; r = d["rec"]; t = np.array(d["dts"]["t"]) * d["alpha"] ** 2; dt = np.array(d["dts"]["dt"]) * d["alpha"] ** 2
        ed = np.logspace(1, np.log10(t[-1]), int(8 * (np.log10(t[-1]) - 1)) + 1); mid = np.sqrt(ed[1:] * ed[:-1])
        med = [float(np.median(dt[(t >= a) & (t < b)])) if ((t >= a) & (t < b)).any() else None for a, b in zip(ed, ed[1:])]
        tr = np.array(r["steps"]) + np.array(r["rej"]); g = np.array(r["gmres"])
        it = np.interp(ed, d["tau"], g); tt = np.interp(ed, d["tau"], tr)
        cols += [mid, med, list(np.diff(it) / np.maximum(np.diff(tt), 1e-9))]; hdr += [f"tau_{k[0]}", f"dtau_{k[0]}", f"gmres_{k[0]}"]
    write("pf_steps", hdr, cols)
    rows, an, last = [], [[], [], [], []], None
    for (e, N), d in D.items():
        s5, se = snap(d, 1e5), d["snaps"][-1]
        a5, ae = a4_grad(s5[1])[0], a4_grad(se[1])[0]
        if N > FULL:
            a5, ae = None, A4_4096
        eh = d["eps"] * N; tr = d["steps"] + d["rejected"]
        i = ("e018", "e010", "e001").index(e); an[0].append(eh); [an[1 + j].append(ae if j == i else None) for j in range(3)]
        rows.append(("\\addlinespace\n" if last not in (None, e) else "") +
                    " & ".join(["$%s$" % {"e018": "0.0183", "e010": "0.01", "e001": "0.001"}[e] if e != last else "", f"${N}^2$",
                    "$%.1f$" % eh, r"$10^{%d}$" % int(np.log10(d["tau"][-1]) + 1e-3), big(d["steps"]), "$%d\\%%$" % round(100 * d["rejected"] / tr),
                    "$%d$" % round(d["gmres"] / tr), "$%d$" % drops(se[1]), "$%.2f$" % ae, "$%.4f$" % d["rec"]["E"][-1]]))
        last = e
        print(e, N, "eps/h %.2f" % eh, "a4(1e5)", a5, "a4(end)", ae, "drops(1e5)", drops(s5[1]), "end", drops(se[1]), "tau", d["tau"][-1],
              "max dE", np.diff(d["rec"]["E"]).max(), "u", d["umin_hist"], d["umax_hist"], "drift %.1e" % d["mass_drift"], "wall", d["wall"])
    write("pf_anisotropy", ["eps_h", "e018", "e010", "e001"], an)
    table("p_drops", "llrlrrrrrr", r"$\varepsilon$ & grid & $\varepsilon/h$ & $\tau$ reached & steps & rejected & "
          r"GMRES & drops & $a_4$ & $\mathcal{E}$", rows)

    def field(u, name, w=1.3, lim=(0, 1), cmap="RdBu_r"):
        fig = plt.figure(figsize=(w, w)); ax = fig.add_axes([0.004, 0.004, 0.992, 0.992])
        ax.imshow(u.T, origin="lower", extent=(0, 1, 0, 1), cmap=cmap, vmin=lim[0], vmax=lim[1], interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        fig.savefig(os.path.join(FIG, name + ".pdf")); plt.close(fig)

    for N in (128, 256, 512):
        if ("e010", N) in D:
            for tau, tag in ((1e4, "4"), (1e6, "6")):
                field(snap(D["e010", N], tau)[1], f"Drops-N{N}-T{tag}", 1.45)
    for k in range(3, 9):
        t, u = snap(D["e001", 4096], 10.0 ** k); field(u, f"Thin-T{k}", 1.45)
    for N in (100, 2048):
        p = os.path.join(RES, f"P_seed_N{N}.npz")
        if os.path.exists(p):
            z = np.load(p); print("seed", N, z["t"], [drops(0.5 * (1 + u)) for u in z["u"]])
            for i in (1, 3, 5):                              # t = 3e-4, 1e-2, 0.2
                u = z["u"][i]; field(u[::2, ::2] if N > 1000 else u, f"Seed-N{N}-{i}", 1.45, (-1, 1))
    s = [R(f"P_seed_N{N}") for N in (100, 2048) if os.path.exists(os.path.join(RES, f"P_seed_N{N}.json"))]
    write("pf_seed", sum(([f"t{q['N']}", f"E{q['N']}"] for q in s), []), sum(([q["rec"]["t"], q["rec"]["E"]] for q in s), []))


def integrators():
    """Adopted scheme against the two earlier time integrators at eps = 0.01 (stored runs, not repeated)."""
    names = (("generalized-$\\alpha$", "ga_eps01"), ("linear BDF2", "eps01"), ("this work", "P_e010"))
    taus, rows = (1e4, 1e5, 1e6), []
    for N in (128, 256):
        for j, (lab, key) in enumerate(names):
            d = json.load(open(os.path.join(RES, f"E19_{key}_N{N}.json"))); r = d["rec"]
            tau = np.array(r["t"]) * d["alpha"] ** 2; n, w, e = [], [], []
            for T in taus:                                   # first record at (or just before) T
                ok = tau[-1] >= 0.98 * T; i = min(np.searchsorted(tau, 0.98 * T), len(tau) - 1)
                n.append(big(r["steps"][i]) if ok else "--"); w.append(big(round(r["wall"][i])) if ok else "--")
                e.append("$%.4f$" % r["E"][i] if ok else "--")
            rows.append(("\\addlinespace\n" if N == 256 and j == 0 else "") + " & ".join([f"${N}^2$" if j == 0 else "", lab] + n + w + [e[1]]))
    table("p_integrators", "ll rrr rrr r", r"& & \multicolumn{3}{c}{steps to $\tau$} & \multicolumn{3}{c}{wall time to $\tau$ [s]} & $\mathcal{E}$ at\\"
          "\n" r"grid & time scheme & $10^4$ & $10^5$ & $10^6$ & $10^4$ & $10^5$ & $10^6$ & $\tau=10^5$", rows)


if __name__ == "__main__":
    integrators(); convergence(); interface(); circle(); drop_figures()
