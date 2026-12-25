"""Individual figure panels for the manuscript (one PDF per panel), arranged in LaTeX.

    python experiments/make_figures.py

Reads results/*.json and results/*.npy (written by run_all.py) and writes figures/panels/*.pdf.
Panels have no titles (the LaTeX captions describe them), consistent fonts, and tight bounding boxes,
so nothing is cropped or overwritten. The 3D Cahn-Hilliard slices need results/ch3d_state.npy, which
is computed here once (a continuation of the E5 setup; no timing is recorded) if it is missing.
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter, FixedLocator, FixedFormatter

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
RES = os.path.join(ROOT, "results"); OUT = os.path.join(ROOT, "figures", "panels")
# (earlier version of the paper; paper/main.tex uses paper_figs.py)
# --paper: write only the field and surface images of the Computational Mechanics manuscript to
# paper/Figures, under the names used there, in the manuscript font (STIX Two). The graphs of that
# manuscript are gnuplot scripts in paper/Figures (data from experiments/export_plot_data.py).
PAPER = "--paper" in sys.argv
PAPER_NAMES = {"el_vm": "Corner-Stress", "el_vm_zoom": "Corner-StressZoom", "star_levelsets": "Star-LevelSets",
               "star_zoom": "Star-Tip", "star_gradient": "Star-Gradient", "ch_snap0": "CH-Snapshot0",
               "ch_snap1": "CH-Snapshot1", "ch_snap2": "CH-Snapshot2", "ch_zoom": "CH-Zoom",
               "ch_gradient": "CH-Gradient", "surf_star": "Surface-Star", "surf_star_tip": "Surface-StarTip",
               "surf_ch": "Surface-CH"}
if PAPER:
    OUT = os.path.join(ROOT, "paper", "Figures")
os.makedirs(OUT, exist_ok=True)
R = lambda n: json.load(open(os.path.join(RES, n + ".json")))
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "lines.linewidth": 1.1, "lines.markersize": 3.5, "savefig.dpi": 300})
if PAPER:
    plt.rcParams.update({"font.family": "STIX Two Text", "mathtext.fontset": "stix", "pdf.fonttype": 42,
                         "axes.unicode_minus": True})
W1, H1 = 2.05, 1.75           # half-width panel (inches); two fit, unscaled, in the 11.9 cm (4.69 in) text block
SQ = 1.2                      # square image panels (three per row, unscaled)


AXW, AXH = 1.55, 1.2          # axes box of every line/scatter panel (inches), so panels side by side match
ML, MT, MR = 0.62, 0.14, 0.1  # fixed left/top/right margins; legends below the axes only extend the bottom


def save(fig, name):
    """Image panels (equal aspect, colorbars) are cropped tightly. Line/scatter panels get the fixed axes
    box AXW x AXH at fixed left and top margins, so that their axes have the same size and, placed
    top-aligned in LaTeX, the same vertical position; the figure grows downward for legends."""
    if PAPER:
        if name not in PAPER_NAMES:
            plt.close(fig); return
        name = PAPER_NAMES[name]
    axs = [a for a in fig.axes if a.get_visible()]
    if not (len(axs) == 1 and axs[0].get_aspect() == "auto" and axs[0].axison and axs[0].name != "3d"):
        fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight", pad_inches=0.02)
        plt.close(fig); return
    ax, pad = axs[0], 0.03
    left, bottom, right = ML, 0.1, MR
    for _ in range(2):
        W, H = left + AXW + right, MT + AXH + bottom
        fig.set_size_inches(W, H); ax.set_position([left / W, bottom / H, AXW / W, AXH / H])
        bb = fig.get_tightbbox(fig.canvas.get_renderer())
        assert bb.y1 <= H + 1e-3, f"{name}: content above the top margin"
        left += max(0.0, -bb.x0 + pad); bottom += max(0.0, -bb.y0 + pad); right += max(0.0, bb.x1 - W + pad)
    W, H = left + AXW + right, MT + AXH + bottom
    fig.set_size_inches(W, H); ax.set_position([left / W, bottom / H, AXW / W, AXH / H])
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    plt.close(fig)


def nodes_axis(ax):
    """Readable ticks for 'nodes per sqrt(2) eps' (avoids overlapping minor log labels)."""
    ax.set_xscale("log")
    t = [0.5, 1, 2, 4, 8]
    ax.xaxis.set_major_locator(FixedLocator(t)); ax.xaxis.set_major_formatter(FixedFormatter([str(v) for v in t]))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"nodes per $\sqrt{2}\,\varepsilon$")


def loglog_dofs(ax, xlabel="unknowns"):
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel(xlabel)
    ax.xaxis.set_minor_formatter(NullFormatter()); ax.grid(alpha=0.25, which="major")


# ----------------------------------------------------------------------------- elasticity, traction
def elasticity_traction():
    E7 = R("E7"); su, sa = E7["sing_uniform"], E7["sing_adaptive"]
    fig, ax = plt.subplots(figsize=(W1, H1))
    ax.plot([r["dofs"] for r in su], [r["eH1"] for r in su], "o-", label="uniform")
    ax.plot([r["dofs"] for r in sa], [r["eH1"] for r in sa], ".-", label="adaptive (Haar details)")
    ax.plot([r["dofs"] for r in sa], [r["eta"] * sa[-1]["eH1"] / sa[-1]["eta"] for r in sa], ":", label="indicator (scaled)")
    d = np.array([3e2, 1.5e5])
    ax.plot(d, su[1]["eH1"] * 1.5 * (d / su[1]["dofs"]) ** -0.2722, "k--", lw=0.7, label=r"$\mathrm{DOF}^{-\lambda/2}$")
    ax.plot(d, sa[-1]["eH1"] * 0.6 * (d / sa[-1]["dofs"]) ** -1.0, "k-.", lw=0.7, label=r"$\mathrm{DOF}^{-1}$")
    loglog_dofs(ax); ax.set_ylabel(r"relative $H^1$ error")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=1, frameon=False)
    save(fig, "trac_error")
    tx, ty = map(np.array, E7["grids"]["12"])
    fig, ax = plt.subplots(figsize=(W1, H1))
    for lab, kn, dist in (("$x$-cells", tx, lambda c: c), ("$y$-cells", ty, lambda c: 1 - c)):
        c = 0.5 * (kn[:-1] + kn[1:]); ax.plot(dist(c), np.diff(kn), ".", ms=3, label=lab)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.grid(alpha=0.25)
    dmin = min(min(tx[1:]), min(1 - ty[:-1])) / 2; hmin = min(np.diff(tx).min(), np.diff(ty).min())
    ax.set_xlim(left=dmin / 3000); ax.set_ylim(bottom=hmin / 100)     # leave the lower-left corner free for the legend
    ax.set_xlabel("distance to the singular point"); ax.set_ylabel("cell size $h$"); ax.legend(loc="lower left", frameon=False)
    save(fig, "trac_cellsize")
    for name, lim in (("trac_grid", (0, 1, 0, 1)),):
        fig, ax = plt.subplots(figsize=(H1, H1))
        for xv in tx: ax.axvline(xv, lw=0.35, color="0.35")
        for yv in ty: ax.axhline(yv, lw=0.35, color="0.35")
        ax.plot([0, 1], [1, 1], color="tab:red", lw=2.5, solid_capstyle="butt", clip_on=False, zorder=3)
        ax.plot([0], [1], marker="*", color="tab:red", ms=9, clip_on=False, zorder=4, markeredgecolor="k", markeredgewidth=0.4)
        pad = 0.02 * (lim[1] - lim[0])
        ax.set_xlim(lim[0] - pad, lim[1] + pad); ax.set_ylim(lim[2] - pad, lim[3] + pad)
        ax.set_aspect("equal"); ax.set_xlabel("$x$"); ax.set_ylabel("$y$")
        if name.endswith("zoom"):
            ax.set_xticks([0, 0.02, 0.04]); ax.set_yticks([0.96, 0.98, 1.0])
        save(fig, name)


# ----------------------------------------------------------------------------- IHWC vs Q2
def ihwc_vs_q2():
    E10 = R("E10"); A, U = E10["adaptive"], E10["uniform"]
    fig, ax = plt.subplots(figsize=(W1, H1))
    ax.plot([r["ihwc_dofs"] for r in U], [r["ihwc_e"] for r in U], "o-", c="tab:blue", label="IHWC, uniform")
    ax.plot([r["q2_dofs"] for r in U], [r["q2_e"] for r in U], "s--", c="tab:orange", label="$Q_2$, uniform")
    ax.plot([r["ihwc_dofs"] for r in A], [r["ihwc_e"] for r in A], ".-", c="tab:blue", label="IHWC, adapted grids")
    ax.plot([r["q2_dofs"] for r in A], [r["q2_e"] for r in A], ".--", c="tab:orange", label="$Q_2$, same grids")
    loglog_dofs(ax); ax.set_ylabel(r"relative $H^1$ error")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=1, frameon=False)
    save(fig, "q2_error")
    fig, ax = plt.subplots(figsize=(W1, H1))
    ax.plot([r["ihwc_e"] for r in A], [r["ihwc_t"] for r in A], ".-", c="tab:blue", label="IHWC, GMRES + FDM")
    ax.plot([r["q2_e"] for r in A], [r["q2pcg_t"] for r in A], ".--", c="tab:orange", label="$Q_2$, CG + FDM")
    Ad = [r for r in A if "q2direct_t" in r]
    ax.plot([r["q2_e"] for r in Ad], [r["q2direct_t"] for r in Ad], "x:", c="tab:red", label="$Q_2$, sparse direct")
    if os.path.exists(os.path.join(RES, "E13.json")):
        for cfg, st, lab in (("default", "^:", "$Q_2$, CG + AMG (default)"), ("evolution", "v:", "$Q_2$, CG + AMG (evolution)")):
            rows = [r for r in R("E13") if r.get("config", "default") == cfg and r.get("converged", True) and r["amg_its"] > 1]
            if rows:
                ax.plot([r["q2_e"] for r in rows], [r["amg_solve"] for r in rows], st, ms=3, label=lab)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.invert_xaxis(); ax.grid(alpha=0.25)
    ax.set_xlabel(r"relative $H^1$ error"); ax.set_ylabel("solve time (s)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=1, frameon=False)
    save(fig, "q2_time")


# ----------------------------------------------------------------------------- interface resolution
def interface_resolution():
    r_ = R("E8a")["resolution"]; p = [r["ppw"] for r in r_]
    fig, ax = plt.subplots(figsize=(W1, H1))
    for key, lab, mk in (("fd3", "3-point finite differences", "s-"), ("ihwc2", r"IHWC, $\mathbf{D}_2$", "o-"), ("ihwc4", r"IHWC, $\mathbf{D}_2^{(4)}$", "^-")):
        ax.plot(p, [r[key] for r in r_], mk, label=lab)
    ax.set_yscale("log"); nodes_axis(ax); ax.set_ylabel("max nodal error"); ax.grid(alpha=0.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.33), ncol=1, frameon=False)
    save(fig, "resolution")
    E9 = R("E9"); rows = E9["resolution"]
    fig, ax = plt.subplots(figsize=(W1, H1))
    for (sc, lab), mk in zip((("fd2", "3-point FD"), ("ihwc2", r"IHWC, $\mathbf{D}_2$"), ("ihwc4", r"IHWC, $\mathbf{D}_2^{(4)}$"),
                              ("pade4", "compact (Padé)"), ("spectral", "cosine pseudo-spectral")), ("s-", "o-", "^-", "v-", "d-")):
        ax.plot([r["ppw"] for r in rows], [r[sc] for r in rows], mk, label=lab)
    ax.set_yscale("log"); nodes_axis(ax); ax.set_ylabel("max nodal error"); ax.grid(alpha=0.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.33), ncol=1, frameon=False)
    save(fig, "scheme_comparison")


# ----------------------------------------------------------------------------- Allen-Cahn star
def _grad_mag(u):
    from ihaar.core import Grid1D
    g = Grid1D.uniform(u.shape[0], bc="N"); return np.hypot(g.D1 @ u, u @ g.D1.T)


def allen_cahn_star():
    P = R("E8b")["params"]; eps = P["eps"]
    L = lambda N, o: np.load(os.path.join(RES, f"star_N{N}_o{o}.npy"))
    ref = L(1024, 4); xf = (np.arange(1024) + .5) / 1024
    x = (np.arange(1024) + .5) / 1024; X, Y = np.meshgrid(x, x, indexing="ij")
    ic = np.tanh((0.25 + 0.08 * np.cos(6 * np.arctan2(Y - .5, X - .5)) - np.hypot(X - .5, Y - .5)) / (np.sqrt(2) * eps))
    styles = (((1024, 4), "k", "-", r"$1024^2$, $\mathbf{D}_2^{(4)}$ (reference)"), ((256, 2), "tab:red", "--", r"$256^2$, $\mathbf{D}_2$"),
              ((256, 4), "tab:blue", "-.", r"$256^2$, $\mathbf{D}_2^{(4)}$"))
    fig, ax = plt.subplots(figsize=(SQ * 1.25, SQ * 1.25))
    ax.contour(xf, xf, ic.T, [0], colors="0.6", linestyles=":", linewidths=1)
    for (N, o), col, ls, lab in styles:
        xx = (np.arange(N) + .5) / N; ax.contour(xx, xx, L(N, o).T, [0], colors=col, linestyles=ls, linewidths=1)
    ax.plot([], [], ":", c="0.6", label="$t=0$")
    for _, col, ls, lab in styles: ax.plot([], [], ls, c=col, label=lab)
    ax.set_aspect("equal"); ax.set_xlim(0.12, 0.88); ax.set_ylim(0.12, 0.88); ax.set_xlabel("$x$"); ax.set_ylabel("$y$")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)
    save(fig, "star_levelsets")
    xx = (np.arange(256) + .5) / 256
    row = ref[:, 512]; kk = np.where((row[:-1] > 0) & (row[1:] <= 0))[0][-1]; xt = xf[kk]
    box = (xt - 0.05, xt + 0.03, 0.46, 0.54)
    fig, ax = plt.subplots(figsize=(SQ * 1.25, SQ * 1.25))
    GX, GY = np.meshgrid(xx, xx, indexing="ij"); m = (GX > box[0]) & (GX < box[1]) & (GY > box[2]) & (GY < box[3])
    ax.plot(GX[m], GY[m], ".", ms=1.6, c="0.55")
    ax.contour(xf, xf, ref.T, [0], colors="k", linewidths=1.1)
    ax.contour(xx, xx, L(256, 2).T, [0], colors="tab:red", linestyles="--", linewidths=1.1)
    ax.contour(xx, xx, L(256, 4).T, [0], colors="tab:blue", linestyles="-.", linewidths=1.1)
    ax.set_xlim(box[:2]); ax.set_ylim(box[2:]); ax.set_aspect("equal"); ax.set_xlabel("$x$"); ax.set_ylabel("$y$")
    save(fig, "star_zoom")
    fig, ax = plt.subplots(figsize=(SQ * 1.25, SQ * 1.25))
    im = ax.imshow(_grad_mag(ref).T, origin="lower", extent=[0, 1, 0, 1], cmap="magma")
    ax.set_xlabel("$x$"); ax.set_ylabel("$y$"); cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.set_label(r"$|\nabla u_h|$")
    save(fig, "star_gradient")


# ----------------------------------------------------------------------------- thin-interface Cahn-Hilliard
def cahn_hilliard_sharp():
    C = R("E8c"); N, eps = C["N"], C["eps"]
    snaps = [np.load(os.path.join(RES, f"ch_sharp_{k}.npy")) for k in range(3)]; u = snaps[-1]
    zb = (0.45, 0.50)                      # zoom window
    for k, uk in enumerate(snaps):
        fig, ax = plt.subplots(figsize=(SQ, SQ))
        im = ax.imshow(uk.T, origin="lower", extent=[0, 1, 0, 1], cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
        ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
        if k > 0: ax.set_yticklabels([])
        if k == 2:
            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04); cb.set_label("$u_h$")
            ax.add_patch(plt.Rectangle((zb[0], zb[0]), zb[1] - zb[0], zb[1] - zb[0], fill=False, ec="k", lw=1.2))
            ax.add_patch(plt.Rectangle((zb[0], zb[0]), zb[1] - zb[0], zb[1] - zb[0], fill=False, ec="w", lw=0.5))
        save(fig, f"ch_snap{k}")

    fig, ax = plt.subplots(figsize=(W1, H1))
    ax.loglog(C["t"][1:], C["E"][1:]); ax.set_xlabel("$t$"); ax.set_ylabel("discrete energy $E_h$"); ax.grid(alpha=0.25)
    save(fig, "ch_energy")
    i0, i1 = int(zb[0] * N), int(zb[1] * N); edges = np.arange(i0, i1 + 1) / N
    fig, ax = plt.subplots(figsize=(SQ * 1.1, SQ * 1.1))
    ax.pcolormesh(edges, edges, u[i0:i1, i0:i1].T, cmap="RdBu_r", vmin=-1, vmax=1, edgecolors="0.7", linewidth=0.1)
    ax.set_aspect("equal"); ax.set_xlabel("$x$"); ax.set_ylabel("$y$"); ax.set_xticks([0.45, 0.475, 0.5]); ax.set_yticks([0.45, 0.475, 0.5])
    save(fig, "ch_zoom")
    gm = _grad_mag(u)
    fig, ax = plt.subplots(figsize=(SQ * 1.1, SQ * 1.1))
    im = ax.imshow(gm.T, origin="lower", extent=[0, 1, 0, 1], cmap="magma"); ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.set_label(r"$|\nabla u_h|$")
    save(fig, "ch_gradient")
    j = int(np.argmax(gm.max(axis=0))); row = u[:, j]; xr = (np.arange(N) + .5) / N
    k = int(np.argmax(np.abs(np.diff(row)))); sl = slice(max(k - 12, 0), k + 14)
    sgn = np.sign(row[k + 1] - row[k]); xc = xr[k] - row[k] * (xr[k + 1] - xr[k]) / (row[k + 1] - row[k])
    z = np.linspace(xr[sl][0], xr[sl][-1], 400)
    fig, ax = plt.subplots(figsize=(W1, H1))
    ax.plot(z, sgn * np.tanh((z - xc) / (np.sqrt(2) * eps)), "k-", lw=0.8, label=r"$\tanh(d/\sqrt{2}\varepsilon)$")
    ax.plot(xr[sl], row[sl], "o", label="nodal values")
    ax.set_xlabel("$x$"); ax.set_ylabel("$u_h$"); ax.legend(loc="lower right", frameon=False); ax.grid(alpha=0.25)
    save(fig, "ch_profile")


# ----------------------------------------------------------------------------- 3D Cahn-Hilliard slices
def cahn_hilliard_3d():
    p = os.path.join(RES, "ch3d_state.npy")
    if not os.path.exists(p):
        from ihaar.phasefield import SAVPhaseField
        N, eps = 96, 0.02; rng = np.random.default_rng(11)
        s = SAVPhaseField(N, 3, eps, 5e-6, "CH", 4, transform="dct"); s.initialize(0.1 + 0.05 * rng.uniform(-1, 1, (N, N, N)))
        for n in range(1500): s.step()
        s2 = SAVPhaseField(N, 3, eps, 5e-5, "CH", 4, transform="dct", S=2.0); s2.initialize(s.u)
        for n in range(600): s2.step()
        np.save(p, s2.u); json.dump(dict(t=1500 * 5e-6 + 600 * 5e-5), open(os.path.join(RES, "ch3d_state.json"), "w"))
    u = np.load(p); N = u.shape[0]
    for k, idx in enumerate([N // 4, N // 2, 3 * N // 4]):
        fig, ax = plt.subplots(figsize=(SQ, SQ))
        im = ax.imshow(u[:, :, idx].T, origin="lower", extent=[0, 1, 0, 1], cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
        if k > 0: ax.set_yticklabels([])
        if k == 2:
            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04); cb.set_label("$u_h$")
        save(fig, f"ch3d_slice{k}")


# ----------------------------------------------------------------------------- method pipeline (schematic)
def pipeline():
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(2 * W1 + 0.6, 1.75)); ax.set_xlim(-0.15, 10.15); ax.set_ylim(0, 3.3); ax.axis("off")
    def box(x, y, w, h, txt, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12", fc=fc, ec="0.3", lw=0.7))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=6.6, linespacing=1.25)
    def arrow(x0, x1, y):
        ax.annotate("", xy=(x1, y), xytext=(x0, y), arrowprops=dict(arrowstyle="-|>", lw=0.8, color="0.25"))
    y, h = 1.95, 1.15
    box(0.0, y, 1.9, h, "1D grids\n$t_0<\\dots<t_N$\n(any grading)", "#e8eef7")
    box(2.45, y, 2.15, h, "tridiagonal $\\mathbf{A}$, $\\mathbf{L}$\n$\\mathbf{D}_2=\\mathbf{A}^{-1}\\mathbf{L}$\n(Algorithm 1)", "#e8eef7")
    box(5.15, y, 2.05, h, "eigenvectors $\\mathbf{V}$\nreal spectrum\n(Theorem 1)", "#fdf0d5")
    box(7.75, y, 2.25, h, "tensor solve:\n$\\mathbf{V}_x\\,(\\hat{\\mathbf{F}}\\oslash\\mathbf{M})\\,\\mathbf{V}_y^{\\mathrm{T}}$\nmatrix products", "#e3f1e3")
    for a, b in ((1.9, 2.45), (4.6, 5.15), (7.2, 7.75)): arrow(a + 0.03, b - 0.03, y + h / 2)
    box(0.0, 0.05, 4.6, 1.45, "classical HWCM:\none dense $N^2\\times N^2$ system\n$O(N^6)$ work", "#f6e0e0")
    box(5.15, 0.05, 4.85, 1.45, "this work:\n$O(N^3)$ work in 2D\non any graded grid", "#e3f1e3")
    save(fig, "pipeline")


# ----------------------------------------------------------------------------- spectrum on a graded grid
def spectrum_graded():
    from ihaar.core import Grid1D
    rng = np.random.default_rng(3); N = 48
    h = np.exp(rng.uniform(np.log(1e-3), 0, N)); t = np.r_[0, np.cumsum(h)] / h.sum()
    fig, ax = plt.subplots(figsize=(W1, H1))
    c = 0.5 * (t[:-1] + t[1:]); ax.semilogy(c, np.diff(t), ".", color="tab:blue")
    ax.set_xlabel("$x$"); ax.set_ylabel("cell size $h_k$"); ax.grid(alpha=0.25)
    save(fig, "spec_grid")
    fig, ax = plt.subplots(figsize=(W1, H1))
    for bc, mk, lab in (("D", "o", "values prescribed"), ("N", "x", "zero slopes")):
        lam = np.linalg.eigvals(Grid1D(t, bc).D2)
        lr = np.sort(-lam.real); lr = lr[lr > 1e-9 * lr.max()]
        ax.semilogy(np.arange(1, lr.size + 1), lr, mk, ms=3, mfc="none", label=lab + " (max $|\\mathrm{Im}\\,\\lambda|/|\\lambda|=%s$)"
                    % ("0" if np.abs(lam.imag).max() == 0 else "%.0e" % (np.abs(lam.imag).max() / np.abs(lam).max())))
    ax.set_xlabel("index"); ax.set_ylabel(r"$-\lambda_k$ (all real)"); ax.grid(alpha=0.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), frameon=False)
    save(fig, "spec_eigs")


# ----------------------------------------------------------------------------- verification and solver cost
def verification_cost():
    E1 = R("E1"); d, n, c = E1["dirichlet"], E1["neumann"], E1["cost"]
    fig, ax = plt.subplots(figsize=(W1, H1))
    N = np.array([r["N"] for r in d], float)
    ax.loglog(N, [r["uniform"] for r in d], "o-", label=r"$-\Delta u=f$, uniform")
    ax.loglog(N, [r["graded"] for r in d], "s-", label=r"$-\Delta u=f$, Chebyshev-graded")
    Nn = np.array([r["N"] for r in n], float)
    ax.loglog(Nn, [r["order2"] for r in n], "^-", label=r"$u-\Delta u=f$, $\mathbf{D}_2$")
    ax.loglog(Nn, [r["order4"] for r in n], "v-", label=r"$u-\Delta u=f$, $\mathbf{D}_2^{(4)}$")
    ax.loglog(N, 0.5 * d[0]["uniform"] * (N / N[0]) ** -2, "k--", lw=0.7, label="slope $-2$")
    ax.loglog(Nn, 0.3 * n[0]["order4"] * (Nn / Nn[0]) ** -4, "k-.", lw=0.7, label="slope $-4$")
    ax.set_xlabel("cells per direction $N$"); ax.set_ylabel("maximum nodal error"); ax.grid(alpha=0.25)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=1, frameon=False)
    save(fig, "verification")
    fig, ax = plt.subplots(figsize=(W1, H1))
    dof = lambda k: [r["dofs"] for r in c if r.get(k) is not None]
    ax.loglog(dof("dense"), [r["dense"] for r in c if r.get("dense") is not None], "o-", label="dense HWCM solve")
    ax.loglog(dof("bartels_stewart"), [r["bartels_stewart"] for r in c], "s-", label="Bartels--Stewart")
    ax.loglog(dof("fdm_setup"), [r["fdm_setup"] + r["fdm_gemm"] for r in c], "^-", label="fast diag. (setup + solve)")
    ax.loglog(dof("fdm_gemm"), [r["fdm_gemm"] for r in c], "v-", label="fast diag. (solve only)")
    ax.loglog(dof("dct"), [r["dct"] for r in c], "d-", label="cosine transform")
    loglog_dofs(ax); ax.set_ylabel("time (s)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=1, frameon=False)
    save(fig, "cost")


# ----------------------------------------------------------------------------- elasticity: stress field on the adapted grid
def elasticity_fields():
    from ihaar.elasticity_bc import ElasticityMixed
    from ihaar.elasticity import WilliamsField
    from matplotlib.colors import LogNorm
    tx, ty = map(np.array, R("E7")["grids"]["12"]); fld = WilliamsField(apex=(0.0, 1.0))
    el = ElasticityMixed(tx, ty, {"T": "T"}); Ue, Ve, _, _ = el.solve(fld)
    def fields(xs, ys):
        Ex, Edx = el.ex.g.eval_matrices(xs); Ey, Edy = el.ey.g.eval_matrices(ys)
        ux, uy = Edx @ Ue @ Ey.T, Ex @ Ue @ Edy.T; vx, vy = Edx @ Ve @ Ey.T, Ex @ Ve @ Edy.T
        sxx, syy, sxy = el.stresses(ux, uy, vx, vy); szz = el.lmb * (ux + vy)
        vm = np.sqrt(0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2) + 3 * sxy ** 2)
        return Ex @ Ue @ Ey.T, Ex @ Ve @ Ey.T, vm
    for name, (x0, x1, y0, y1), grid in (("el_vm", (0, 1, 0, 1), False), ("el_vm_zoom", (0, 0.05, 0.95, 1.0), True)):
        xs = np.geomspace(1e-5, 1, 400) * (x1 - x0) + x0; ys = y1 - np.geomspace(1e-5, 1, 400)[::-1] * (y1 - y0)
        _, _, vm = fields(xs, ys)
        fig, ax = plt.subplots(figsize=(H1 + 0.35, H1))
        # colour limits from an evenly spaced sample, so the singular peak at P does not flatten the rest
        _, _, vu = fields(np.linspace(x0, x1, 201), np.linspace(y0, y1, 201))
        lo, hi = np.percentile(vu, 0.5), np.percentile(vu, 99.0)
        lev = np.geomspace(lo, hi, 64)
        im = ax.contourf(xs, ys, np.clip(vm.T, lo * 0.999, None), levels=lev, cmap="viridis", norm=LogNorm(lo, hi), extend="both")
        im.set_edgecolor("face")
        dec = 10.0 ** (np.arange(np.ceil(2 * np.log10(lo)), np.floor(2 * np.log10(hi)) + 1) / 2)
        ax.contour(xs, ys, vm.T, levels=dec, colors="k", linewidths=0.3, alpha=0.6)
        if grid:
            for xv in tx[(tx >= x0) & (tx <= x1)]: ax.axvline(xv, lw=0.25, color="0.85", alpha=0.5)
            for yv in ty[(ty >= y0) & (ty <= y1)]: ax.axhline(yv, lw=0.25, color="0.85", alpha=0.5)
        ax.plot([x0, x1], [1, 1], color="tab:red", lw=2.0, clip_on=False)
        ax.plot([0], [1], marker="*", color="tab:red", ms=8, clip_on=False, zorder=4, markeredgecolor="k", markeredgewidth=0.4)
        ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect("equal"); ax.set_xlabel("$x$"); ax.set_ylabel("$y$")
        if grid: ax.set_xticks([0, 0.025, 0.05]); ax.set_yticks([0.95, 0.975, 1.0])
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, ticks=LogLocator()); cb.set_label(r"von Mises stress")
        save(fig, name)
    # stress along the line x = y - 1 (45 degrees into the body) versus distance to the singular point
    r = np.geomspace(1e-5, 0.7, 120); xs, ys = r / np.sqrt(2), 1 - r / np.sqrt(2)
    vm = np.array([fields(np.array([a]), np.array([b]))[2][0, 0] for a, b in zip(xs, ys)])
    ux, uy, vx, vy = fld.grad(xs, ys); sxx, syy, sxy = el.stresses(ux, uy, vx, vy); szz = el.lmb * (ux + vy)
    vme = np.sqrt(0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2) + 3 * sxy ** 2)
    fig, ax = plt.subplots(figsize=(W1, H1))
    ax.loglog(r, vme, "k-", lw=0.8, label="exact")
    ax.loglog(r[::4], vm[::4], "o", mfc="none", label="collocation, adapted grid")
    hmin = min(np.diff(tx).min(), np.diff(ty).min()); ax.axvline(hmin, ls=":", color="0.5", lw=0.8)
    ax.text(hmin * 1.3, vme.max() * 0.5, "smallest cell", fontsize=6, color="0.4")
    ax.set_xlabel("distance to the singular point"); ax.set_ylabel("von Mises stress"); ax.grid(alpha=0.25)
    ax.xaxis.set_minor_formatter(NullFormatter()); ax.legend(loc="upper right", frameon=False)
    save(fig, "el_vm_line")


# ----------------------------------------------------------------------------- local refinement with composite patches
def local_refinement():
    E18 = R("E18")
    fig, ax = plt.subplots(figsize=(H1, H1)); n, L = 8, 4
    cols = plt.cm.viridis(np.linspace(0.15, 0.85, L + 1))
    for k in range(L + 1):
        b = 2.0 ** -k; t = np.linspace(0, b, n + 1)
        for v in t:
            ax.plot([v, v], [0, b], color=cols[k], lw=0.5); ax.plot([0, b], [v, v], color=cols[k], lw=0.5)
        ax.plot([0, b, b], [b, b, 0], color=cols[k], lw=1.2)
    ax.plot([0], [0], marker="*", color="tab:red", ms=8, markeredgecolor="k", markeredgewidth=0.4, clip_on=False, zorder=5)
    ax.set_aspect("equal"); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xlabel("$x$"); ax.set_ylabel("$y$")
    save(fig, "local_patches")
    fig, ax = plt.subplots(figsize=(W1, H1)); B, U = E18["balanced"], E18["uniform"]
    ax.plot([r["dofs"] for r in U], [r["e"] for r in U], "o-", label="uniform (%.2f)" % E18["rate_uniform"])
    ax.plot([r["tensor_dofs"] for r in B], [r["tensor_e"] for r in B], "s-", label="graded tensor grid (%.2f)" % E18["rate_tensor"])
    ax.plot([r["comp_dofs"] for r in B], [r["comp_e"] for r in B], "^-", label="composite patches (%.2f)" % E18["rate_comp"])
    loglog_dofs(ax); ax.set_ylabel(r"relative $H^1$ error")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), frameon=False)
    save(fig, "local_error")


# ----------------------------------------------------------------------------- Allen-Cahn shrinking circle
def allen_cahn_circle():
    E3 = R("E3"); eps, R0 = E3["eps"], E3["R0"]
    lab = {"N64_o2": r"$64^2$, $\mathbf{D}_2$", "N64_o4": r"$64^2$, $\mathbf{D}_2^{(4)}$", "N128_o4": r"$128^2$, $\mathbf{D}_2^{(4)}$", "N256_o4": r"$256^2$, $\mathbf{D}_2^{(4)}$"}
    fig, ax = plt.subplots(figsize=(W1, H1))
    for k, r in E3["runs"].items(): ax.plot(r["t"], r["R2"], ".-", ms=2, label=lab.get(k, k))
    t = np.array(E3["runs"]["N256_o4"]["t"]); ax.plot(t, R0 ** 2 - 2 * eps ** 2 * t, "k--", lw=0.7, label=r"$R_0^2-2\varepsilon^2t$")
    ax.set_xlabel("$t$"); ax.set_ylabel("$R^2$"); ax.grid(alpha=0.25); ax.legend(loc="upper right", frameon=False)
    save(fig, "ac_radius")
    fig, ax = plt.subplots(figsize=(W1, H1))
    for k, r in E3["runs"].items(): ax.plot(r["t"], r["E"], ".-", ms=2, label=lab.get(k, k))
    ax.set_xlabel("$t$"); ax.set_ylabel("discrete energy"); ax.grid(alpha=0.25); ax.legend(loc="upper right", frameon=False)
    save(fig, "ac_energy")


# ----------------------------------------------------------------------------- 3D views of the final phase-field states
def surfaces():
    """Final states as surfaces, so that the steep interface walls are visible: the Allen-Cahn star
    (1024^2 reference, whole domain and a tip at full resolution) and the thin-interface Cahn-Hilliard
    run (1024^2, a window at full resolution)."""
    def surf(u, x0, x1, y0, y1, name, stride=1, elev=38, azim=-58):
        N = u.shape[0]; x = (np.arange(N) + .5) / N
        i = np.where((x >= x0) & (x <= x1))[0][::stride]; j = np.where((x >= y0) & (x <= y1))[0][::stride]
        X, Y = np.meshgrid(x[i], x[j], indexing="ij")
        fig = plt.figure(figsize=(2.9, 2.6)); ax = fig.add_subplot(projection="3d")
        ax.plot_surface(X, Y, u[np.ix_(i, j)], cmap="RdBu_r", vmin=-1, vmax=1, rstride=1, cstride=1,
                        linewidth=0, antialiased=False, rasterized=True)
        ax.view_init(elev=elev, azim=azim); ax.set_zlim(-1.1, 1.1); ax.set_zticks([-1, 0, 1])
        ax.set_xticks(np.round(np.linspace(x[i[0]], x[i[-1]], 3), 2)); ax.set_yticks(np.round(np.linspace(x[j[0]], x[j[-1]], 3), 2))
        ax.set_xlabel("$x$", labelpad=-4); ax.set_ylabel("$y$", labelpad=-4); ax.set_zlabel("$u_h$", labelpad=-6)
        ax.tick_params(pad=-2, labelsize=6)
        for a in (ax.xaxis, ax.yaxis, ax.zaxis): a.pane.set_alpha(0.0)
        save(fig, name)
    star = np.load(os.path.join(RES, "star_N1024_o4.npy"))
    surf(star, 0, 1, 0, 1, "surf_star", stride=4)
    row = star[:, 512]; xf = (np.arange(1024) + .5) / 1024
    xt = xf[np.where((row[:-1] > 0) & (row[1:] <= 0))[0][-1]]
    surf(star, xt - 0.06, xt + 0.04, 0.45, 0.55, "surf_star_tip")
    ch = np.load(os.path.join(RES, "ch_sharp_2.npy"))
    surf(ch, 0.44, 0.52, 0.44, 0.52, "surf_ch")


if __name__ == "__main__":
    funcs = (elasticity_traction, ihwc_vs_q2, interface_resolution, allen_cahn_star, cahn_hilliard_sharp, cahn_hilliard_3d,
             pipeline, spectrum_graded, verification_cost, elasticity_fields, local_refinement, allen_cahn_circle,
             surfaces)
    if PAPER:
        funcs = (allen_cahn_star, cahn_hilliard_sharp, elasticity_fields, surfaces)
    for f in funcs:
        f(); print("done:", f.__name__, flush=True)
