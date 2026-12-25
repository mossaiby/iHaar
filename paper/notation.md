# Notation of main.tex

| symbol | meaning |
|---|---|
| HWCM | Haar wavelet collocation method (only name used for the method) |
| N, h_k, h, m_k | cells per direction, cell width, uniform width, cell midpoint |
| U, c, g, e | nodal values, cell values of u'', boundary vectors |
| L, A, D_2, D_2^(4) | difference and averaging matrix, second derivative, corrected operator |
| V, Lambda, lambda_k | eigenvectors and eigenvalues of D_2 |
| Delta_h | discrete Laplacian (tensor sum of D_2 or D_2^(4)) |
| u, mu, F, M | order parameter, chemical potential, free energy density, mobility |
| eps, theta | interface parameter, coefficient of the logarithmic potential (3/2) |
| eps/h | resolution (only measure used) |
| t, tau = t/eps^2 | time, scaled time; Gomez et al. use eps^2 t |
| E(u) | free energy |
| G(u) | u^2/2 - u^3/3 |
| N(u), J(u) | right-hand side of the semidiscrete equation and its Jacobian |
| omega | ratio of successive time steps |
| a_0, a_1, a_2 | BDF2 coefficients |
| ubar | extrapolated state |
| P | preconditioner |
| e_n, tol | local error estimate, tolerance |
| a_4 | shape anisotropy; phi = direction of grad u |
