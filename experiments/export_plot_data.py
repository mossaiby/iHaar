"""CSV data for the gnuplot figures of the spectrum and Example 1 in paper/main.tex.

    python experiments/export_plot_data.py [--all]

--all also writes the data of the graphs of the earlier version (elastostatics, SAV); the graphs of the
phase-field examples are written by paper_figs.py.

Reads results/*.json (written by run_all.py) and writes paper/Figures/data/*.csv. Each file starts
with a '#' header line naming its columns; missing values are written as NaN. The gnuplot scripts
paper/Figures/*.plt read these files (run them from paper/Figures).
"""
import json, os, sys
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "paper", "Figures", "data")
os.makedirs(OUT, exist_ok=True)
R = lambda n: json.load(open(os.path.join(RES, n + ".json")))


def write(name, header, cols):
    """Write columns of possibly different lengths (shorter ones padded with NaN)."""
    n = max(len(c) for c in cols)
    with open(os.path.join(OUT, name + ".csv"), "w", newline="\n") as f:
        f.write("# " + ",".join(header) + "\n")
        for i in range(n):
            row = []
            for c in cols:
                v = c[i] if i < len(c) else None
                row.append("NaN" if v is None or (isinstance(v, float) and not np.isfinite(v)) else "%.10g" % v)
            f.write(",".join(row) + "\n")
    print("wrote", name + ".csv")


def get(rows, key):
    return [r.get(key) for r in rows]


def spectrum():
    from ihaar.core import Grid1D
    rng = np.random.default_rng(3); N = 48            # the same grid as the earlier matplotlib panel
    h = np.exp(rng.uniform(np.log(1e-3), 0, N)); t = np.r_[0, np.cumsum(h)] / h.sum()
    write("spec_grid", ["x_center", "h"], [0.5 * (t[:-1] + t[1:]), np.diff(t)])
    cols, hdr = [], []
    for bc, tag in (("D", "dirichlet"), ("N", "neumann")):
        lam = np.linalg.eigvals(Grid1D(t, bc).D2)
        lr = np.sort(-lam.real); lr = lr[lr > 1e-9 * lr.max()]
        cols += [np.arange(1, lr.size + 1), lr]; hdr += ["k_" + tag, "minus_lambda_" + tag]
        print("spectrum", tag, "max |Im lambda|/|lambda| =", np.abs(lam.imag).max() / np.abs(lam).max())
    write("spec_eigs", hdr, cols)


def verification_cost():
    E1 = R("E1"); d, n, c = E1["dirichlet"], E1["neumann"], E1["cost"]
    write("verification", ["N_d", "uniform", "graded", "N_n", "order2", "order4"],
          [get(d, "N"), get(d, "uniform"), get(d, "graded"), get(n, "N"), get(n, "order2"), get(n, "order4")])
    fdm = [None if r.get("fdm_setup") is None else r["fdm_setup"] + r["fdm_gemm"] for r in c]
    write("cost", ["dofs", "dense", "bartels_stewart", "fdm_total", "fdm_solve", "dct"],
          [get(c, "dofs"), get(c, "dense"), get(c, "bartels_stewart"), fdm, get(c, "fdm_gemm"), get(c, "dct")])


def traction():
    E7 = R("E7"); su, sa = E7["sing_uniform"], E7["sing_adaptive"]
    scale = sa[-1]["eH1"] / sa[-1]["eta"]
    write("trac_error", ["dofs_uniform", "eH1_uniform", "dofs_adaptive", "eH1_adaptive", "eta_scaled"],
          [get(su, "dofs"), get(su, "eH1"), get(sa, "dofs"), get(sa, "eH1"), [r["eta"] * scale for r in sa]])
    tx, ty = map(np.array, E7["grids"]["12"])
    cx, cy = 0.5 * (tx[:-1] + tx[1:]), 0.5 * (ty[:-1] + ty[1:])
    write("trac_cellsize", ["dist_x", "h_x", "dist_y", "h_y"], [cx, np.diff(tx), 1 - cy, np.diff(ty)])
    write("trac_grid", ["x_knots", "y_knots"], [tx, ty])


def stress_line():
    from ihaar.elasticity_bc import ElasticityMixed
    from ihaar.elasticity import WilliamsField
    tx, ty = map(np.array, R("E7")["grids"]["12"]); fld = WilliamsField(apex=(0.0, 1.0))
    el = ElasticityMixed(tx, ty, {"T": "T"}); Ue, Ve, _, _ = el.solve(fld)

    def vonmises(ux, uy, vx, vy):
        sxx, syy, sxy = el.stresses(ux, uy, vx, vy); szz = el.lmb * (ux + vy)
        return np.sqrt(0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2) + 3 * sxy ** 2)

    def vm_h(x, y):
        Ex, Edx = el.ex.g.eval_matrices(np.array([x])); Ey, Edy = el.ey.g.eval_matrices(np.array([y]))
        return vonmises(Edx @ Ue @ Ey.T, Ex @ Ue @ Edy.T, Edx @ Ve @ Ey.T, Ex @ Ve @ Edy.T)[0, 0]

    r = np.geomspace(1e-5, 0.7, 120); xs, ys = r / np.sqrt(2), 1 - r / np.sqrt(2)
    vme = vonmises(*fld.grad(xs, ys))
    vmh = np.array([vm_h(a, b) for a, b in zip(xs, ys)])
    write("el_vm_line", ["r", "vm_exact", "r_h", "vm_h"], [r, vme, r[::4], vmh[::4]])
    print("smallest cell", min(np.diff(tx).min(), np.diff(ty).min()))


def adaptivity_cases():
    E16 = R("E16")
    for name, r in E16.items():
        I, O = r["indicator"]["rows"], r["oracle"]["rows"]
        write("adapt_" + name, ["dofs_ind", "eH1_ind", "dofs_oracle", "eH1_oracle", "dofs_uniform128", "eH1_uniform128"],
              [get(I, "dofs"), get(I, "eH1"), get(O, "dofs"), get(O, "eH1"), [r["uniform128"]["dofs"]], [r["uniform128"]["eH1"]]])
        print("adapt", name, "rate ind %.2f oracle %.2f lam %s" % (r["indicator"]["rate"], r["oracle"]["rate"], r["lam"]))


def q2():
    E10 = R("E10"); A, U = E10["adaptive"], E10["uniform"]
    write("q2_error", ["dofs_ihwc_u", "e_ihwc_u", "dofs_q2_u", "e_q2_u", "dofs_ihwc_a", "e_ihwc_a", "dofs_q2_a", "e_q2_a"],
          [get(U, "ihwc_dofs"), get(U, "ihwc_e"), get(U, "q2_dofs"), get(U, "q2_e"),
           get(A, "ihwc_dofs"), get(A, "ihwc_e"), get(A, "q2_dofs"), get(A, "q2_e")])
    cols = [get(A, "ihwc_e"), get(A, "ihwc_t"), get(A, "q2_e"), get(A, "q2pcg_t"), get(A, "q2direct_t")]
    hdr = ["e_ihwc", "t_ihwc", "e_q2", "t_q2_cg_fdm", "t_q2_direct"]
    E13 = R("E13")
    for cfg in ("default", "evolution"):
        rows = [r for r in E13 if r.get("config", "default") == cfg and r.get("converged", True) and r["amg_its"] > 1]
        cols += [get(rows, "q2_e"), get(rows, "amg_solve")]; hdr += ["e_amg_" + cfg, "t_amg_" + cfg]
    write("q2_time", hdr, cols)


def local():
    E18 = R("E18"); B, U = E18["balanced"], E18["uniform"]
    write("local_error", ["dofs_uniform", "e_uniform", "dofs_tensor", "e_tensor", "dofs_comp", "e_comp"],
          [get(U, "dofs"), get(U, "e"), get(B, "tensor_dofs"), get(B, "tensor_e"), get(B, "comp_dofs"), get(B, "comp_e")])
    print("local rates uniform %.2f tensor %.2f composite %.2f" % (E18["rate_uniform"], E18["rate_tensor"], E18["rate_comp"]))


def interface():
    r_ = R("E8a")["resolution"]
    write("resolution", ["ppw", "fd3", "ihwc2", "ihwc4"], [get(r_, "ppw"), get(r_, "fd3"), get(r_, "ihwc2"), get(r_, "ihwc4")])
    rows = R("E9")["resolution"]
    write("scheme_comparison", ["ppw", "fd2", "ihwc2", "ihwc4", "pade4", "spectral"],
          [get(rows, k) for k in ("ppw", "fd2", "ihwc2", "ihwc4", "pade4", "spectral")])


def allen_cahn_circle():
    E3 = R("E3"); hdr, cols = [], []
    for k in ("N64_o2", "N64_o4", "N128_o4", "N256_o4"):
        r = E3["runs"][k]; hdr += ["t_" + k, "R2_" + k, "E_" + k]; cols += [r["t"], r["R2"], r["E"]]
    write("ac_circle", hdr, cols)
    print("ac eps %g R0 %g" % (E3["eps"], E3["R0"]))


def cahn_hilliard():
    C = R("E8c"); N, eps = C["N"], C["eps"]
    write("ch_energy", ["t", "E"], [C["t"][1:], C["E"][1:]])
    from ihaar.core import Grid1D
    u = np.load(os.path.join(RES, "ch_sharp_2.npy"))
    g = Grid1D.uniform(u.shape[0], bc="N"); gm = np.hypot(g.D1 @ u, u @ g.D1.T)
    j = int(np.argmax(gm.max(axis=0))); row = u[:, j]; xr = (np.arange(N) + .5) / N
    k = int(np.argmax(np.abs(np.diff(row)))); sl = slice(max(k - 12, 0), k + 14)
    sgn = np.sign(row[k + 1] - row[k]); xc = xr[k] - row[k] * (xr[k + 1] - xr[k]) / (row[k + 1] - row[k])
    z = np.linspace(xr[sl][0], xr[sl][-1], 400)
    write("ch_profile", ["x_h", "u_h", "x", "u_tanh"], [xr[sl], row[sl], z, sgn * np.tanh((z - xc) / (np.sqrt(2) * eps))])


if __name__ == "__main__":
    for f in (spectrum, verification_cost) if "--all" not in sys.argv else (
              spectrum, verification_cost, traction, stress_line, adaptivity_cases, q2, local, interface,
              allen_cahn_circle, cahn_hilliard):
        f()
