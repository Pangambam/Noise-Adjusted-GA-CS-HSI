"""
Reproducible experimental driver for the Remote Sensing Letters manuscript:
Evaluates Noise-Adjusted GA-CS (Unsupervised GA-CS-U and Supervised GA-CS-S)
against OPBS (Raw and Noise-Adjusted), L2-ISSC, E-FDPC, top-k PC MVPCA,
uniformly spaced Grid, equal-budget Random Search, and single-draw Random across
Indian Pines, Pavia University, and Salinas under stratified within-scene splits.
"""

import argparse
import json
import os
import time
import numpy as np
import scipy.io
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, cohen_kappa_score, recall_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import gacs_band_selection as gacs


DATASETS = {
    'Indian Pines': (['IndianPines.mat', 'Result/Indian Pines/IndianPines.mat'], 0.10),
    'Pavia University': (['Pavia.mat', 'Result/Pavia/Pavia.mat'], 0.05),
    'Salinas': (['Salinas.mat', 'Result/Salinas/Salinas.mat'], 0.05),
}


def resolve_dataset_path(base_dir, rel_candidates):
    """Return the first existing dataset path among data/ or legacy Result/ locations."""
    for rel in rel_candidates:
        candidate = os.path.join(base_dir, rel)
        if os.path.isfile(candidate):
            return candidate
    raise FileNotFoundError(
        f'Dataset not found in {base_dir}. Expected one of {rel_candidates}.'
    )


def load_dataset(mat_path):
    """Load HSI cube and ground truth, returning full pixels, labeled subset, and indices."""
    mat = scipy.io.loadmat(mat_path, squeeze_me=True)
    hsi = mat['HSI'].astype(np.float64)
    gt = mat['GT']
    _, _, n_bands = hsi.shape
    X_all = hsi.reshape(-1, n_bands)
    y_all = gt.reshape(-1)
    mask_idx = np.flatnonzero(y_all != 0)
    return X_all, X_all[mask_idx], y_all[mask_idx], mask_idx, n_bands, hsi.shape, gt


def evaluate_classifiers(X_tr, y_tr, X_te, y_te, sel_idx):
    """Evaluate selected band indices using RBF-SVM and Random Forest."""
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(X_tr[:, sel_idx])
    Xte = scaler.transform(X_te[:, sel_idx])

    svm = SVC(kernel='rbf', C=10.0, gamma='scale').fit(Xtr, y_tr)
    p_svm = svm.predict(Xte)

    rf = RandomForestClassifier(n_estimators=120, n_jobs=-1, random_state=42).fit(Xtr, y_tr)
    p_rf = rf.predict(Xte)

    return {
        'svm_oa': float(accuracy_score(y_te, p_svm)),
        'svm_aa': float(recall_score(y_te, p_svm, average='macro')),
        'svm_kap': float(cohen_kappa_score(y_te, p_svm)),
        'rf_oa': float(accuracy_score(y_te, p_rf)),
        'rf_aa': float(recall_score(y_te, p_rf, average='macro')),
        'rf_kap': float(cohen_kappa_score(y_te, p_rf)),
    }


def evaluate_reconstruction_suite(Psi_u, X_u_val, X_raw_u, scale, T_indep, train_c, test_c, sel_idx, L_ev):
    """
    Compute search-target CS RMSE (on the 45 search representatives) separately from
    independent out-of-sample reconstruction errors on 1,000 non-design, non-train spectra.
    """
    search_rmse = gacs.evaluate_cs_rmse(Psi_u, X_u_val, sel_idx, L_ev, solver='omp')
    C_ind = gacs.fast_omp(Psi_u[sel_idx, :], T_indep[sel_idx, :], L_ev)
    err_scaled = T_indep - Psi_u @ C_ind
    indep_scaled_rmse = float(np.sqrt(np.mean(err_scaled ** 2)))
    indep_orig_omp_rmse = float(np.sqrt(np.mean((err_scaled.T * scale) ** 2)))
    fitted = np.linalg.lstsq(train_c[:, sel_idx], train_c, rcond=None)[0]
    err_ols = test_c - test_c[:, sel_idx] @ fitted
    indep_ols_rmse = float(np.sqrt(np.mean(err_ols ** 2)))
    return {
        'search_rmse': float(search_rmse),
        'indep_scaled_rmse': indep_scaled_rmse,
        'indep_orig_omp_rmse': indep_orig_omp_rmse,
        'indep_ols_rmse': indep_ols_rmse,
    }


def run_benchmark(base_dir, band_counts=(10, 15, 20, 30), n_splits=3, output_json=None,
                  run_ablations=True, maps_npz=None):
    """Run the 3-dataset stratified benchmark, independent reconstruction checks, and ablations."""
    results = {'datasets': {}, 'ablations': {}}
    methods = [
        'GA-CS-U', 'GA-CS-S', 'OPBS-Raw', 'OPBS-NA', 'ISSC',
        'E-FDPC', 'MVPCA', 'Grid', 'RandSearch', 'Random'
    ]
    map_bundle = {}

    for ds_name, (rel_candidates, tr_frac) in DATASETS.items():
        mat_path = resolve_dataset_path(base_dir, rel_candidates)
        X_all, X, y, mask_idx, n_bands, shape, gt = load_dataset(mat_path)
        splits = list(StratifiedShuffleSplit(
            n_splits=n_splits, train_size=tr_frac, random_state=42
        ).split(X, y))

        ds_res = {'B': int(n_bands), 'train_frac': tr_frac, 'all_bands': [], 'overlaps': [], 'p_results': {}}
        split_cache = []
        for sp_i, (tr_i, te_i) in enumerate(splits):
            seed = 42 + sp_i
            X_tr, y_tr = X[tr_i], y[tr_i]
            X_te, y_te = X[te_i], y[te_i]
            tr_global, te_global = mask_idx[tr_i], mask_idx[te_i]

            t_prep_u0 = time.time()
            Xu_raw, Xu_na, Psi_u, X_u_val, design_idx, mu_u, scale_u = gacs.prepare_unsupervised_inputs(
                X_all, seed=seed, return_meta=True
            )
            t_prep_u = time.time() - t_prep_u0

            t_prep_s0 = time.time()
            Psi_s, X_s_val = gacs.prepare_supervised_inputs(X_tr, y_tr, seed=seed)
            t_prep_s = time.time() - t_prep_s0

            excluded = np.union1d(design_idx, tr_global)
            pool = np.setdiff1d(np.arange(len(X_all)), excluded)
            indep_idx = np.random.RandomState(10000 + seed).choice(pool, size=min(1000, len(pool)), replace=False)
            T_indep = ((X_all[indep_idx] - mu_u) / scale_u).T
            X0 = Xu_raw[:int(0.6 * len(Xu_raw))].mean(axis=0, keepdims=True)
            train_c = Xu_raw[:int(0.6 * len(Xu_raw))] - X0
            test_c = X_all[indep_idx] - X0
            ds_res['overlaps'].append(int(len(np.intersect1d(design_idx, te_global))))

            split_cache.append((
                seed, X_tr, y_tr, X_te, y_te, Xu_raw, Xu_na, Psi_u, X_u_val,
                Psi_s, X_s_val, scale_u, T_indep, train_c, test_c, t_prep_u, t_prep_s
            ))
            ds_res['all_bands'].append(evaluate_classifiers(X_tr, y_tr, X_te, y_te, np.arange(n_bands)))

        for p in band_counts:
            L_ev = min(6, max(3, p // 3))
            p_rec = {m: [] for m in methods}
            p_bands = {m: [] for m in methods}
            p_search_times = {m: [] for m in methods}
            p_total_times = {m: [] for m in methods}
            p_evals = []
            p_recon = {m: [] for m in methods}

            for sp_i, sp_item in enumerate(split_cache):
                (seed, X_tr, y_tr, X_te, y_te, Xu_raw, Xu_na, Psi_u, X_u_val,
                 Psi_s, X_s_val, scale_u, T_indep, train_c, test_c, t_prep_u, t_prep_s) = sp_item
                rng = np.random.RandomState(seed)

                t0 = time.time()
                sel_u, _, hist_u, n_eval_u = gacs.ga_band_select(
                    Psi_u, X_u_val, p, L_ev, seed=seed, return_eval_count=True
                )
                tu_search = time.time() - t0
                p_evals.append(int(n_eval_u))

                t0 = time.time()
                sel_s, _, _ = gacs.ga_band_select(Psi_s, X_s_val, p, L_ev, seed=seed)
                ts_search = time.time() - t0

                t0 = time.time()
                sel_op_raw = gacs.opbs_select(Xu_raw, p)
                t_op_raw = time.time() - t0

                t0 = time.time()
                sel_op_na = gacs.opbs_select(Xu_na, p)
                t_op_na = time.time() - t0

                t0 = time.time()
                sel_is = gacs.issc_select(Xu_raw, p, seed=seed)
                t_is = time.time() - t0

                t0 = time.time()
                sel_ef = gacs.efdpc_select(Xu_raw, p)
                t_ef = time.time() - t0

                t0 = time.time()
                sel_mv = gacs.mvpca_select(Xu_raw, p)
                t_mv = time.time() - t0

                sel_grid = gacs.grid_select(n_bands, p)

                t0 = time.time()
                sel_rs, _ = gacs.random_search_select(Psi_u, X_u_val, p, n_eval_u, sparsity=L_ev, seed=seed)
                t_rs = time.time() - t0

                sel_rd = np.sort(rng.choice(n_bands, size=p, replace=False))

                selections = {
                    'GA-CS-U': (sel_u, tu_search, tu_search + t_prep_u),
                    'GA-CS-S': (sel_s, ts_search, ts_search + t_prep_s),
                    'OPBS-Raw': (sel_op_raw, t_op_raw, t_op_raw),
                    'OPBS-NA': (sel_op_na, t_op_na, t_op_na + t_prep_u),
                    'ISSC': (sel_is, t_is, t_is),
                    'E-FDPC': (sel_ef, t_ef, t_ef),
                    'MVPCA': (sel_mv, t_mv, t_mv),
                    'Grid': (sel_grid, 0.0, 0.0),
                    'RandSearch': (sel_rs, t_rs, t_rs + t_prep_u),
                    'Random': (sel_rd, 0.0, 0.0),
                }
                for mtd, (sel, t_srch, t_tot) in selections.items():
                    p_rec[mtd].append(evaluate_classifiers(X_tr, y_tr, X_te, y_te, sel))
                    p_bands[mtd].append((sel + 1).tolist())
                    p_search_times[mtd].append(t_srch)
                    p_total_times[mtd].append(t_tot)
                    p_recon[mtd].append(evaluate_reconstruction_suite(
                        Psi_u, X_u_val, Xu_raw, scale_u, T_indep, train_c, test_c, sel, L_ev
                    ))

                if sp_i == 0 and p == 20 and maps_npz:
                    key_base = ds_name.lower().replace(' ', '_')
                    map_bundle[f'{key_base}_gt'] = gt
                    for m_lbl, sel_map in [('all', np.arange(n_bands)), ('gacsu', sel_u),
                                           ('gacss', sel_s), ('opbs_na', sel_op_na), ('opbs_raw', sel_op_raw)]:
                        sc_m = StandardScaler()
                        Xtr_m = sc_m.fit_transform(X_tr[:, sel_map])
                        svm_m = SVC(kernel='rbf', C=10.0, gamma='scale').fit(Xtr_m, y_tr)
                        full_pred = np.zeros(X_all.shape[0], dtype=int)
                        full_pred[mask_idx] = svm_m.predict(sc_m.transform(X[:, sel_map]))
                        map_bundle[f'{key_base}_{m_lbl}'] = full_pred.reshape(shape[0], shape[1])
                        map_bundle[f'{key_base}_{m_lbl}_oa'] = accuracy_score(
                            y_te, svm_m.predict(sc_m.transform(X_te[:, sel_map]))
                        ) * 100.0

            ds_res['p_results'][str(p)] = {
                'metrics': p_rec, 'bands': p_bands,
                'search_times': p_search_times, 'total_times': p_total_times,
                'unique_evals': p_evals, 'recon': p_recon,
            }
            print(
                f'{ds_name} p={p}: GA-CS-U={np.mean([r["svm_oa"] for r in p_rec["GA-CS-U"]])*100:.2f}%, '
                f'GA-CS-S={np.mean([r["svm_oa"] for r in p_rec["GA-CS-S"]])*100:.2f}%, '
                f'OPBS-Raw={np.mean([r["svm_oa"] for r in p_rec["OPBS-Raw"]])*100:.2f}%, '
                f'OPBS-NA={np.mean([r["svm_oa"] for r in p_rec["OPBS-NA"]])*100:.2f}%, '
                f'RandSearch={np.mean([r["svm_oa"] for r in p_rec["RandSearch"]])*100:.2f}%',
                flush=True
            )

        results['datasets'][ds_name] = ds_res

    if run_ablations:
        mat_ip = resolve_dataset_path(base_dir, DATASETS['Indian Pines'][0])
        X_all, X, y, mask_idx, _, _, _ = load_dataset(mat_ip)
        splits_ip = list(StratifiedShuffleSplit(n_splits=n_splits, train_size=0.10, random_state=42).split(X, y))

        scaling_abl = {}
        for mode_sc in ('global_norm', 'centered', 'zscore', 'noise_adjusted'):
            scaling_abl[mode_sc] = {}
            mode_cache = []
            for sp_i, (tr_i, te_i) in enumerate(splits_ip):
                seed = 42 + sp_i
                _, _, Psi_u, X_u_val = gacs.prepare_unsupervised_inputs(X_all, scaling=mode_sc, seed=seed)
                Psi_s, X_s_val = gacs.prepare_supervised_inputs(X[tr_i], y[tr_i], scaling=mode_sc, seed=seed)
                mode_cache.append((seed, X[tr_i], y[tr_i], X[te_i], y[te_i], Psi_u, X_u_val, Psi_s, X_s_val))
            for p in (15, 20, 30):
                L_ev = min(6, max(3, p // 3))
                u_oas, s_oas = [], []
                for seed, X_tr_i, y_tr_i, X_te_i, y_te_i, Psi_u, X_u_val, Psi_s, X_s_val in mode_cache:
                    sel_u, _, _ = gacs.ga_band_select(Psi_u, X_u_val, p, L_ev, seed=seed)
                    sel_s, _, _ = gacs.ga_band_select(Psi_s, X_s_val, p, L_ev, seed=seed)
                    u_oas.append(evaluate_classifiers(X_tr_i, y_tr_i, X_te_i, y_te_i, sel_u)['svm_oa'])
                    s_oas.append(evaluate_classifiers(X_tr_i, y_tr_i, X_te_i, y_te_i, sel_s)['svm_oa'])
                scaling_abl[mode_sc][str(p)] = {'u_oa': u_oas, 's_oa': s_oas}
                print(
                    f'Ablation scaling={mode_sc} p={p}: U={np.mean(u_oas)*100:.2f}%, S={np.mean(s_oas)*100:.2f}%',
                    flush=True
                )

        solver_abl = {}
        solver_cache = []
        for sp_i, (tr_i, te_i) in enumerate(splits_ip):
            seed = 42 + sp_i
            tr_global = mask_idx[tr_i]
            t_p0 = time.time()
            Xu_raw, _, Psi_u, X_u_val, design_idx, mu_u, scale_u = gacs.prepare_unsupervised_inputs(
                X_all, seed=seed, return_meta=True
            )
            t_prep = time.time() - t_p0
            excluded = np.union1d(design_idx, tr_global)
            pool = np.setdiff1d(np.arange(len(X_all)), excluded)
            indep_idx = np.random.RandomState(10000 + seed).choice(pool, size=min(1000, len(pool)), replace=False)
            T_indep = ((X_all[indep_idx] - mu_u) / scale_u).T
            solver_cache.append((seed, X[tr_i], y[tr_i], X[te_i], y[te_i], Psi_u, X_u_val, T_indep, t_prep))

        for p in (10, 15, 20, 30):
            L_ev = min(6, max(3, p // 3))
            cos_oas, cos_search_t, cos_total_t, cos_s_rmse, cos_ind_rmse = [], [], [], [], []
            for seed, X_tr_i, y_tr_i, X_te_i, y_te_i, Psi_u, X_u_val, T_indep, t_prep in solver_cache:
                t0 = time.time()
                sel_c, _, _ = gacs.ga_band_select(Psi_u, X_u_val, p, L_ev, solver='cosamp', seed=seed)
                t_srch = time.time() - t0
                cos_oas.append(evaluate_classifiers(X_tr_i, y_tr_i, X_te_i, y_te_i, sel_c)['svm_oa'])
                cos_search_t.append(t_srch)
                cos_total_t.append(t_srch + t_prep)
                cos_s_rmse.append(gacs.evaluate_cs_rmse(Psi_u, X_u_val, sel_c, L_ev, solver='cosamp'))
                C_ind = gacs.fast_cosamp(Psi_u[sel_c, :], T_indep[sel_c, :], L_ev)
                cos_ind_rmse.append(float(np.sqrt(np.mean((T_indep - Psi_u @ C_ind) ** 2))))
            solver_abl[str(p)] = {
                'cosamp_oa': cos_oas,
                'cosamp_search_time': cos_search_t,
                'cosamp_total_time': cos_total_t,
                'cosamp_search_rmse': cos_s_rmse,
                'cosamp_indep_rmse': cos_ind_rmse,
            }
            print(
                f'Ablation CoSaMP p={p}: OA={np.mean(cos_oas)*100:.2f}%, '
                f'search_t={np.mean(cos_search_t):.2f}s, total_t={np.mean(cos_total_t):.2f}s',
                flush=True
            )

        results['ablations'] = {'scaling': scaling_abl, 'solver': solver_abl}

    if maps_npz and map_bundle:
        np.savez_compressed(maps_npz, **map_bundle)
    if output_json:
        with open(output_json, 'w') as fp:
            json.dump(results, fp, indent=2)
    return results


if __name__ == '__main__':
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser(description='Reproduce GA-CS HSI band selection benchmark.')
    parser.add_argument('--data-dir', default=os.path.join(repo_root, 'data'))
    parser.add_argument('--output', default=None)
    parser.add_argument('--maps-npz', default=None)
    parser.add_argument('--no-ablations', action='store_true')
    args = parser.parse_args()
    run_benchmark(
        args.data_dir,
        output_json=args.output,
        run_ablations=not args.no_ablations,
        maps_npz=args.maps_npz,
    )
