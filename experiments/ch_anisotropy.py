"""Grid anisotropy of the droplet shapes (are droplets squarish?).

a4 = sum w cos(4 theta) / sum w, where theta is the direction of grad u and w = |grad u|^2
(so only interfaces count). Axis-aligned squares give a4 > 0, diagonal squares a4 < 0,
round droplets a4 = 0. A perfect square gives a4 = 1, a circle 0.
Gradients are spectral (cosine series, exact for the Neumann grid) on full-resolution
states. On 512^2 snapshots the structure-factor version is used: s4 = ring average of
S(k) cos(4 phi) / ring average of S(k), over 0.5 k* < |k| < 3 k*.

Usage: aniso.py file ... ; each file is a run checkpoint (.ckpt.pkl, uses state and
snapshots), a state pickle (key "state"), or an .npz with t and u (snapshots).
--crop DIR saves a 0.1 x 0.1 window around the domain centre of each full state."""
import sys, os, pickle, numpy as np
from scipy.fft import dct, idst

ALPHA = 1e6


def deriv(u, axis):
    """du/dx on cell centres x_j = (j + 1/2)/N, x in [0, 1], from the cosine series."""
    N = u.shape[axis]
    y = dct(u, type=2, axis=axis, workers=-1)          # u_j = (1/N)[y0/2 + sum y_k cos(pi k x_j)]
    k = np.arange(1, N) * np.pi
    sh = [1] * u.ndim; sh[axis] = N - 1
    z = np.zeros_like(y)
    sl = [slice(None)] * u.ndim; sl[axis] = slice(0, N - 1)
    sl2 = [slice(None)] * u.ndim; sl2[axis] = slice(1, N)
    z[tuple(sl)] = -y[tuple(sl2)] * k.reshape(sh)      # coefficient of sin(pi m x), m = 1..N-1
    return idst(z, type=2, axis=axis, workers=-1)


def a4_grad(u):
    ux, uy = deriv(u, 0), deriv(u, 1)
    w = ux * ux + uy * uy
    th = np.arctan2(uy, ux)
    return float((w * np.cos(4 * th)).sum() / w.sum()), float((w * np.cos(8 * th)).sum() / w.sum())


def s4_ring(u):
    n = u.shape[0]
    S = np.abs(np.fft.fft2(u - u.mean())) ** 2
    k = np.fft.fftfreq(n, 1 / n)
    KX, KY = np.meshgrid(k, k, indexing="ij"); K = np.hypot(KX, KY); S[0, 0] = 0
    kstar = (K * S).sum() / S.sum()
    m = (K > 0.5 * kstar) & (K < 3 * kstar)
    phi = np.arctan2(KY, KX)
    return float((S * np.cos(4 * phi))[m].sum() / S[m].sum()), float(kstar)


def check():
    N = 256; x = (np.arange(N) + 0.5) / N
    X, Y = np.meshgrid(x, x, indexing="ij")
    u = np.cos(3 * np.pi * X) * np.cos(2 * np.pi * Y) + np.cos(7 * np.pi * X)
    ex = -3 * np.pi * np.sin(3 * np.pi * X) * np.cos(2 * np.pi * Y) - 7 * np.pi * np.sin(7 * np.pi * X)
    assert np.abs(deriv(u, 0) - ex).max() < 1e-9, np.abs(deriv(u, 0) - ex).max()
    r = np.hypot(X - 0.5, Y - 0.5); c = 0.5 * (1 - np.tanh((r - 0.2) / 0.01))
    sq = 0.5 * (1 - np.tanh((np.maximum(abs(X - 0.5), abs(Y - 0.5)) - 0.2) / 0.01))
    print(f"self-check ok: circle a4={a4_grad(c)[0]:+.3f}  square a4={a4_grad(sq)[0]:+.3f}")


def main(args):
    crop = None
    if "--crop" in args:
        i = args.index("--crop"); crop = args[i + 1]; del args[i:i + 2]
        os.makedirs(crop, exist_ok=True)
    check()
    for p in args:
        name = os.path.basename(p)
        snaps, state = [], None
        if p.endswith(".npz"):
            z = np.load(p); snaps = list(zip(z["t"], z["u"]))
        else:
            c = pickle.load(open(p, "rb"))
            state = c.get("state")
            if "snap_t" in c:
                snaps = list(zip(c["snap_t"], c["snap_u"]))
        if state is not None:
            u = np.asarray(state["u"], float); t = state["t"] / ALPHA; N = u.shape[0]
            a4, a8 = a4_grad(u)
            print(f"{name}: FULL N={N} t={t:.3e}  a4={a4:+.4f}  a8={a8:+.4f}", flush=True)
            if crop:
                h = N // 20; c0 = N // 2
                np.save(os.path.join(crop, f"crop_N{N}_t{t:.2e}.npy"), u[c0 - h:c0 + h, c0 - h:c0 + h].astype(np.float32))
        for t, u in snaps:
            u = np.asarray(u, float)
            if t < 1e-9:
                continue
            s4, ks = s4_ring(u)
            print(f"{name}: snap t={t:.3e}  s4={s4:+.4f}  k*={ks:.1f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
