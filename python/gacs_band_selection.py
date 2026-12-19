"""
Noise-Adjusted Genetic Algorithm + Compressed Sensing (GA-CS) for
Hyperspectral Band Selection (Unsupervised and Supervised variants).

Implements:
- Unsupervised spectral neighbor-regression noise estimation (HySime-style).
- K-SVD dictionary learning with Orthogonal Matching Pursuit (OMP).
- Column-normalized OMP and CoSaMP sparse recovery solvers.
- Elitist fixed-cardinality Genetic Algorithm (swap mutation & intersection crossover).
- Reference baselines: OPBS, ISSC, E-FDPC, MVPCA.
"""

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans, SpectralClustering
from sklearn.preprocessing import MinMaxScaler, StandardScaler


def estimate_band_noise_std(X):
    """Estimate per-band noise std via linear regression on adjacent spectral bands."""
    n_samples, n_bands = X.shape
    noise_std = np.zeros(n_bands, dtype=np.float64)
    ones = np.ones(n_samples, dtype=np.float64)
    for j in range(n_bands):
        neighbors = []
        if j > 0:
            neighbors.append(X[:, j - 1])
        if j < n_bands - 1:
            neighbors.append(X[:, j + 1])
        design = np.column_stack(neighbors + [ones])
        weights, _, _, _ = np.linalg.lstsq(design, X[:, j], rcond=None)
        noise_std[j] = np.std(X[:, j] - design @ weights) + 1e-12
    return noise_std


def noise_adjust_fit_transform(X):
    """Center and scale each band by its estimated noise standard deviation."""
    noise_std = estimate_band_noise_std(X)
    mean = X.mean(axis=0, keepdims=True)
    return (X - mean) / noise_std[None, :], mean, noise_std


def fast_omp(D, X, sparsity):
    """
    Column-normalized Batch Orthogonal Matching Pursuit using Gram submatrices.

    Parameters
    ----------
    D : ndarray of shape (m, K)
        Sensing dictionary (rows correspond to selected bands).
    X : ndarray of shape (m, N)
        Measured spectral signals.
    sparsity : int
        Maximum number of nonzero atoms per signal.
    """
    m, K = D.shape
    n_signals = X.shape[1]
    col_norms = np.linalg.norm(D, axis=0)
    col_norms = np.where(col_norms < 1e-12, 1.0, col_norms)
    Dn = D / col_norms[None, :]
    G = Dn.T @ Dn
    DtX = Dn.T @ X

    A = np.zeros((K, n_signals), dtype=np.float64)
    L_eff = min(sparsity, m, K)
    reg_eye = np.eye(L_eff) * 1e-8

    for i in range(n_signals):
        dtx = DtX[:, i]
        r_proj = dtx.copy()
        idx = []
        coef = None
        for _ in range(L_eff):
            ap = np.abs(r_proj)
            if idx:
                ap[idx] = -1.0
            best = int(np.argmax(ap))
            if ap[best] < 1e-10:
                break
            idx.append(best)
            k_cur = len(idx)
            coef = np.linalg.solve(G[np.ix_(idx, idx)] + reg_eye[:k_cur, :k_cur], dtx[idx])
            r_proj = dtx - G[:, idx] @ coef
        if idx and coef is not None:
            A[idx, i] = coef / col_norms[idx]
    return A


def fast_cosamp(D, X, sparsity, max_iter=8, tol=1e-4):
    """Column-normalized Gram-accelerated CoSaMP sparse recovery."""
    m, n_atoms = D.shape
    n_signals = X.shape[1]
    col_norms = np.linalg.norm(D, axis=0)
    col_norms = np.where(col_norms < 1e-12, 1.0, col_norms)
    Dn = D / col_norms[None, :]
    G = Dn.T @ Dn
    DtX = Dn.T @ X

    A = np.zeros((n_atoms, n_signals), dtype=np.float64)
    K_eff = min(sparsity, max(1, m // 2))
    two_K = min(2 * K_eff, n_atoms, max(2, m - 1))
    x_norm2 = np.sum(X ** 2, axis=0)

    for i in range(n_signals):
        if x_norm2[i] < 1e-12:
            continue
        dtx = DtX[:, i]
        r_proj = dtx.copy()
        support = np.array([], dtype=int)
        b = None
        for _ in range(max_iter):
            corr = np.abs(r_proj)
            omega = np.argpartition(corr, -two_K)[-two_K:]
            omega = omega[corr[omega] > 1e-10]
            support = np.union1d(support, omega)
            if support.size == 0:
                break
            b_full = np.linalg.solve(G[np.ix_(support, support)] + 1e-8 * np.eye(support.size), dtx[support])
            if b_full.size > K_eff:
                keep = np.argpartition(np.abs(b_full), -K_eff)[-K_eff:]
                support = support[keep]
                b = np.linalg.solve(G[np.ix_(support, support)] + 1e-8 * np.eye(support.size), dtx[support])
            else:
                b = b_full
            r_proj = dtx - G[:, support] @ b
            err2 = max(0.0, x_norm2[i] - np.dot(b, dtx[support]))
            if err2 / x_norm2[i] <= tol * tol:
                break
        if support.size > 0 and b is not None:
            A[support, i] = b / col_norms[support]
    return A


def learn_ksvd(X_cols, n_atoms=64, L=6, n_iter=12, seed=42):
    """Learn an adaptive sparsifying dictionary via K-SVD (X_cols: B x N)."""
    rng = np.random.RandomState(seed)
    n_bands, n_samples = X_cols.shape
    if n_samples <= n_atoms:
        reps = int(np.ceil(n_atoms / n_samples))
        D = np.tile(X_cols, (1, reps))[:, :n_atoms].copy()
        if n_samples < n_atoms:
            D[:, n_samples:] += 1e-4 * rng.randn(n_bands, n_atoms - n_samples)
    else:
        D = X_cols[:, rng.choice(n_samples, size=n_atoms, replace=False)].copy()

    norms = np.linalg.norm(D, axis=0)
    D /= np.where(norms < 1e-12, 1.0, norms)[None, :]

    for _ in range(n_iter):
        A = fast_omp(D, X_cols, L)
        for k in range(n_atoms):
            rel = np.flatnonzero(A[k, :])
            if rel.size == 0:
                err = np.sum((X_cols - D @ A) ** 2, axis=0)
                atom = X_cols[:, int(np.argmax(err))].copy()
                nm = np.linalg.norm(atom)
                D[:, k] = atom / (nm if nm > 1e-12 else 1.0)
                A[k, :] = 0.0
            else:
                A_tmp = A[:, rel].copy()
                A_tmp[k, :] = 0.0
                E = X_cols[:, rel] - D @ A_tmp
                u, s, vt = np.linalg.svd(E, full_matrices=False)
                D[:, k] = u[:, 0]
                A[k, rel] = s[0] * vt[0, :]
    return D


def evaluate_cs_rmse(Psi, X_val, selected_idx, sparsity, solver='omp'):
    """Reconstruct X_val from selected_idx using Psi and return overall RMSE."""
    Theta = Psi[selected_idx, :]
    Y = X_val[selected_idx, :]
    if solver == 'cosamp':
        S = fast_cosamp(Theta, Y, sparsity)
    else:
        S = fast_omp(Theta, Y, sparsity)
    return float(np.sqrt(np.mean((X_val - Psi @ S) ** 2)))


def scale_spectra(X, scaling='noise_adjusted'):
    """Apply spectral scaling prior to dictionary learning and GA search."""
    if scaling == 'noise_adjusted':
        Xs, _, _ = noise_adjust_fit_transform(X)
        return Xs
    if scaling == 'centered':
        return X - X.mean(axis=0, keepdims=True)
    if scaling == 'zscore':
        return StandardScaler().fit_transform(X)
    if scaling == 'global_norm':
        return X / (np.linalg.norm(X, axis=1).mean() + 1e-12)
    raise ValueError(f'Unknown scaling mode: {scaling}')


def ga_band_select(Psi, X_val, num_bands, sparsity=None, solver='omp',
                   pop_size=40, n_gen=55, elite_k=4, mut_rate=0.25, seed=42,
                   return_eval_count=False):
    """Elitist fixed-cardinality Genetic Algorithm minimizing CS reconstruction RMSE."""
    n_total = Psi.shape[0]
    if sparsity is None:
        sparsity = min(6, max(3, num_bands // 3))
    rng = np.random.RandomState(seed)

    pop = np.zeros((pop_size, n_total), dtype=bool)
    for i in range(pop_size):
        pop[i, rng.choice(n_total, size=num_bands, replace=False)] = True

    cache = {}

    def cached_fitness(chrom):
        key = chrom.tobytes()
        if key not in cache:
            sel = np.flatnonzero(chrom)
            cache[key] = evaluate_cs_rmse(Psi, X_val, sel, sparsity, solver=solver)
        return cache[key]

    best_fit = np.inf
    best_chrom = None
    history = []

    for _ in range(n_gen):
        fits = np.array([cached_fitness(pop[i]) for i in range(pop_size)])
        order = np.argsort(fits)
        pop, fits = pop[order], fits[order]
        if fits[0] < best_fit:
            best_fit = float(fits[0])
            best_chrom = pop[0].copy()
        history.append(best_fit)

        new_pop = np.zeros_like(pop)
        new_pop[:elite_k] = pop[:elite_k]
        idx = elite_k
        while idx < pop_size:
            t1 = rng.choice(pop_size // 2, size=3, replace=False)
            p1 = pop[t1[np.argmin(fits[t1])]]
            t2 = rng.choice(pop_size // 2, size=3, replace=False)
            p2 = pop[t2[np.argmin(fits[t2])]]

            both = p1 & p2
            either = p1 ^ p2
            child = both.copy()
            need = num_bands - int(child.sum())
            if need > 0:
                diff_idx = np.flatnonzero(either)
                if diff_idx.size >= need:
                    child[rng.choice(diff_idx, size=need, replace=False)] = True
                else:
                    child[diff_idx] = True
                    rem = num_bands - int(child.sum())
                    child[rng.choice(np.flatnonzero(~child), size=rem, replace=False)] = True

            if rng.rand() < mut_rate:
                n_swaps = rng.randint(1, min(3, num_bands, n_total - num_bands) + 1)
                child[rng.choice(np.flatnonzero(child), size=n_swaps, replace=False)] = False
                child[rng.choice(np.flatnonzero(~child), size=n_swaps, replace=False)] = True

            new_pop[idx] = child
            idx += 1
        pop = new_pop

    sel_idx = np.flatnonzero(best_chrom)
    if return_eval_count:
        return sel_idx, best_fit, history, len(cache)
    return sel_idx, best_fit, history


def random_search_select(Psi, X_val, num_bands, n_evals, sparsity=None, solver='omp', seed=42):
    """Evaluate n_evals unique random p-band subsets on the CS objective without evolution."""
    n_total = Psi.shape[0]
    if sparsity is None:
        sparsity = min(6, max(3, num_bands // 3))
    rng = np.random.RandomState(seed)
    seen = set()
    best_fit = np.inf
    best_sel = None
    while len(seen) < n_evals:
        cand = tuple(sorted(rng.choice(n_total, size=num_bands, replace=False).tolist()))
        if cand in seen:
            continue
        seen.add(cand)
        sel = np.array(cand, dtype=int)
        val = evaluate_cs_rmse(Psi, X_val, sel, sparsity, solver=solver)
        if val < best_fit:
            best_fit = val
            best_sel = sel
    return best_sel, best_fit


def grid_select(n_bands, p):
    """Deterministic uniformly spaced spectral bands across [0, n_bands - 1]."""
    return np.rint(np.linspace(0, n_bands - 1, p)).astype(int)


def prepare_unsupervised_inputs(X_all, n_sample=2500, n_atoms=64, n_val_clusters=45,
                                scaling='noise_adjusted', seed=42, return_meta=False):
    """Build dictionary and search representatives from unlabeled scene samples."""
    rng = np.random.RandomState(seed)
    idx = rng.choice(X_all.shape[0], size=min(n_sample, X_all.shape[0]), replace=False)
    Xu_raw = X_all[idx]
    Xu_scaled = scale_spectra(Xu_raw, scaling=scaling)

    n_dict = int(0.6 * len(Xu_scaled))
    Psi = learn_ksvd(Xu_scaled[:n_dict].T, n_atoms=n_atoms, L=6, n_iter=12, seed=seed)
    km = KMeans(n_clusters=n_val_clusters, n_init=5, random_state=seed).fit(Xu_scaled[n_dict:])
    nn = np.argmin(cdist(km.cluster_centers_, Xu_scaled[n_dict:]), axis=1) + n_dict
    X_val = Xu_scaled[nn].T
    if return_meta:
        _, mu, scale = noise_adjust_fit_transform(Xu_raw)
        return Xu_raw, Xu_scaled, Psi, X_val, idx, mu, scale
    return Xu_raw, Xu_scaled, Psi, X_val


def prepare_supervised_inputs(X_train, y_train, n_atoms=64, min_per_class=15,
                              max_per_class=30, val_per_class=3,
                              scaling='noise_adjusted', seed=42):
    """Build class-balanced dictionary and search targets from labeled training data only."""
    rng = np.random.RandomState(seed)
    Xs_scaled = scale_spectra(X_train, scaling=scaling)

    dict_parts, val_parts = [], []
    for c in np.unique(y_train):
        Xc = Xs_scaled[y_train == c]
        if len(Xc) < min_per_class:
            reps = int(np.ceil(min_per_class / len(Xc)))
            dict_parts.append(np.tile(Xc, (reps, 1))[:min_per_class])
        else:
            dict_parts.append(Xc[rng.choice(len(Xc), size=min(max_per_class, len(Xc)), replace=False)])

        if len(Xc) > val_per_class:
            km_c = KMeans(n_clusters=val_per_class, n_init=5, random_state=seed).fit(Xc)
            pick = np.argmin(cdist(km_c.cluster_centers_, Xc), axis=1)
            val_parts.append(Xc[pick])
        else:
            val_parts.append(Xc)

    Psi = learn_ksvd(np.vstack(dict_parts).T, n_atoms=n_atoms, L=6, n_iter=12, seed=seed)
    X_val = np.vstack(val_parts).T
    return Psi, X_val


def opbs_select(X_na, p):
    """Orthogonal-Projection-based Band Selection (OPBS)."""
    Xc = X_na - X_na.mean(axis=0, keepdims=True)
    sel = [int(np.argmax(np.linalg.norm(Xc, axis=0)))]
    Z = Xc.copy()
    for _ in range(1, p):
        q = Z[:, sel[-1]]
        qn = np.linalg.norm(q)
        if qn > 1e-12:
            q /= qn
            Z = Z - np.outer(q, q @ Z)
        rn = np.linalg.norm(Z, axis=0)
        rn[sel] = -1.0
        sel.append(int(np.argmax(rn)))
    return np.array(sorted(sel))


def issc_select(X_in, p, reg=10.0, seed=42):
    """L2 self-representation Improved Sparse Subspace Clustering (Sun et al., 2015)."""
    n_bands = X_in.shape[1]
    Xn = X_in / (np.linalg.norm(X_in, axis=0, keepdims=True) + 1e-12)
    G = Xn.T @ Xn
    P = np.linalg.inv(G + reg * np.eye(n_bands))
    W = -P / np.diag(P)[None, :]
    np.fill_diagonal(W, 0.0)
    aff = 0.5 * (np.abs(W) + np.abs(W.T))
    np.fill_diagonal(aff, 0.0)
    lbls = SpectralClustering(n_clusters=p, affinity='precomputed',
                              random_state=seed, n_init=10).fit_predict(aff)
    sel = []
    for k in range(p):
        members = np.flatnonzero(lbls == k)
        sub_aff = aff[np.ix_(members, members)].sum(axis=1)
        sel.append(int(members[np.argmax(sub_aff)]))
    return np.array(sorted(sel))


def efdpc_select(X_raw, p):
    """Enhanced Fast Density-Peak-Based Clustering (Jia et al., 2016) band selection."""
    Xn = MinMaxScaler().fit_transform(X_raw)
    Bn = Xn / (np.linalg.norm(Xn, axis=0, keepdims=True) + 1e-12)
    Dmat = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * (Bn.T @ Bn)))
    n_bands = X_raw.shape[1]
    dc = np.percentile(Dmat[np.triu_indices(n_bands, k=1)], 2.0)
    rho = np.sum(np.exp(-(Dmat / (dc + 1e-12)) ** 2), axis=1) - 1.0
    delta = np.zeros(n_bands)
    r_ord = np.argsort(rho)[::-1]
    for rank, i in enumerate(r_ord):
        delta[i] = Dmat[i].max() if rank == 0 else Dmat[i, r_ord[:rank]].min()
    score = (rho / (rho.max() + 1e-12)) * (delta / (delta.max() + 1e-12))
    return np.sort(np.argsort(score)[::-1][:p])


def mvpca_select(X_raw, p, var_thresh=0.999):
    """Top-k PC Maximum-Variance PCA (Chang et al., 1999) band prioritization."""
    Xc = X_raw - X_raw.mean(axis=0, keepdims=True)
    evals, evecs = np.linalg.eigh(np.cov(Xc, rowvar=False))
    idx = np.argsort(evals)[::-1]
    evals, evecs = np.maximum(evals[idx], 0.0), evecs[:, idx]
    cum = np.cumsum(evals) / (evals.sum() + 1e-12)
    k = max(1, min(X_raw.shape[1] - 1, int(np.searchsorted(cum, var_thresh)) + 1))
    scores = (evecs[:, :k] ** 2) @ evals[:k]
    return np.sort(np.argsort(scores)[::-1][:p])
