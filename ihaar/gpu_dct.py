"""Orthonormal 2D DCT-II / DCT-III on the GPU via rfft (Makhoul's reordering), with fused
CuPy kernels for the reordering and the twiddle; the second axis is done on a transposed
layout that the kernels read and write directly."""
import numpy as np
import cupy as cp

_PRE = cp.ElementwiseKernel(
    "raw T x, int32 N", "T v",
    "int r = i / N, k = i % N; v = x[r * N + (k < N / 2 ? 2 * k : 2 * (N - 1 - k) + 1)];",
    "fdct_pre")
_PRE_T = cp.ElementwiseKernel(          # x: (N, M) -> v: (M, N), reordered along x's axis 0
    "raw T x, int32 N, int32 M", "T v",
    "int c = i / N, k = i % N; v = x[(k < N / 2 ? 2 * k : 2 * (N - 1 - k) + 1) * M + c];",
    "fdct_pre_t")
_POST = cp.ElementwiseKernel(           # V: (R, H) complex, y: (R, N)
    "raw C V, raw C W, int32 N, int32 H, T c, T c0", "T y",
    """int r = i / N, k = i % N;
       if (k <= N / 2) { C z = V[r * H + k] * W[k]; y = (k == 0 ? c0 : c) * z.real(); }
       else { int j = N - k; C z = V[r * H + j] * W[j]; y = -c * z.imag(); }""",
    "fdct_post")
_POST_T = cp.ElementwiseKernel(         # V: (M, H) complex from the transposed pass, y: (N, M)
    "raw C V, raw C W, int32 N, int32 M, int32 H, T c, T c0", "T y",
    """int k = i / M, col = i % M;
       if (k <= N / 2) { C z = V[col * H + k] * W[k]; y = (k == 0 ? c0 : c) * z.real(); }
       else { int j = N - k; C z = V[col * H + j] * W[j]; y = -c * z.imag(); }""",
    "fdct_post_t")
_IPRE = cp.ElementwiseKernel(           # y: (R, N) -> Z conj(W): (R, H)
    "raw T y, raw C W, int32 N, int32 H, T ic, T ic0", "C out",
    """int r = i / H, k = i % H; const T* row = &y[r * N];
       C z = (k == 0) ? C(ic0 * row[0], 0) : (k < N / 2 ? C(ic * row[k], -ic * row[N - k]) : C(ic * row[k], -ic * row[k]));
       out = z * conj(W[k]);""",
    "fdct_ipre")
_IPRE_T = cp.ElementwiseKernel(         # y: (N, M), transform along axis 0 -> (M, H)
    "raw T y, raw C W, int32 N, int32 M, int32 H, T ic, T ic0", "C out",
    """int col = i / H, k = i % H;
       C z = (k == 0) ? C(ic0 * y[col], 0) : (k < N / 2 ? C(ic * y[k * M + col], -ic * y[(N - k) * M + col]) : C(ic * y[k * M + col], -ic * y[k * M + col]));
       out = z * conj(W[k]);""",
    "fdct_ipre_t")
_IPOST = cp.ElementwiseKernel(          # v: (R, N) -> x: (R, N)
    "raw T v, int32 N", "T x",
    "int r = i / N, m = i % N; x = v[r * N + ((m & 1) ? N - 1 - (m >> 1) : (m >> 1))];",
    "fdct_ipost")
_IPOST_T = cp.ElementwiseKernel(        # v: (M, N) -> x: (N, M)
    "raw T v, int32 N, int32 M", "T x",
    "int m = i / M, col = i % M; x = v[col * N + ((m & 1) ? N - 1 - (m >> 1) : (m >> 1))];",
    "fdct_ipost_t")


class FastDCT2:
    """dctn/idctn(type=2, norm='ortho') for 2D cupy arrays with even sizes."""

    def __init__(self):
        self._w = {}

    def _tw(self, N, dt):
        key = (N, np.dtype(dt).char)
        if key not in self._w:
            cdt = np.complex64 if np.dtype(dt) == np.float32 else np.complex128
            k = np.arange(N // 2 + 1)
            self._w[key] = cp.asarray(np.exp(-1j * np.pi * k / (2 * N)).astype(cdt))
        return self._w[key]

    def dctn(self, x):
        N0, N1 = x.shape
        T = x.dtype.type
        x = cp.ascontiguousarray(x)
        # axis 1
        v = _PRE(x, np.int32(N1), cp.empty((N0, N1), x.dtype))
        V = cp.fft.rfft(v, axis=1)
        c = np.sqrt(2.0 / N1)
        a = _POST(V, self._tw(N1, T), np.int32(N1), np.int32(N1 // 2 + 1), T(c), T(c / np.sqrt(2)),
                  cp.empty((N0, N1), x.dtype))
        # axis 0 (on the transposed layout)
        v = _PRE_T(a, np.int32(N0), np.int32(N1), cp.empty((N1, N0), x.dtype))
        V = cp.fft.rfft(v, axis=1)
        c = np.sqrt(2.0 / N0)
        return _POST_T(V, self._tw(N0, T), np.int32(N0), np.int32(N1), np.int32(N0 // 2 + 1), T(c),
                       T(c / np.sqrt(2)), cp.empty((N0, N1), x.dtype))

    def idctn(self, y):
        N0, N1 = y.shape
        T = y.dtype.type
        cdt = np.complex64 if y.dtype == np.float32 else np.complex128
        y = cp.ascontiguousarray(y)
        # axis 0 (transposed layout)
        H0 = N0 // 2 + 1
        ic = 1.0 / np.sqrt(2.0 / N0)
        Z = cp.empty((N1, H0), cdt)
        _IPRE_T(y, self._tw(N0, T), np.int32(N0), np.int32(N1), np.int32(H0), T(ic), T(ic * np.sqrt(2)), Z)
        v = cp.fft.irfft(Z, n=N0, axis=1)
        a = _IPOST_T(v, np.int32(N0), np.int32(N1), cp.empty((N0, N1), y.dtype))
        # axis 1
        H1 = N1 // 2 + 1
        ic = 1.0 / np.sqrt(2.0 / N1)
        Z = cp.empty((N0, H1), cdt)
        _IPRE(a, self._tw(N1, T), np.int32(N1), np.int32(H1), T(ic), T(ic * np.sqrt(2)), Z)
        v = cp.fft.irfft(Z, n=N1, axis=1)
        return _IPOST(v, np.int32(N1), cp.empty((N0, N1), y.dtype))
