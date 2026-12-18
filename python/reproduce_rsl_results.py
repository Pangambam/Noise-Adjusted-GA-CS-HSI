"""
Reproducible experimental driver for the Remote Sensing Letters manuscript:
Evaluates Noise-Adjusted GA-CS (Unsupervised GA-CS-U and Supervised GA-CS-S)
against OPBS, ISSC, E-FDPC, MVPCA, and Random across Indian Pines, Pavia University,
and Salinas under stratified disjoint train/test splits.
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
    """Return the first existing dataset path among standard data/ or legacy Result/ locations."""
    for rel in rel_candidates:
        candidate = os.path.join(base_dir, rel)
        if os.path.isfile(candidate):
            return candidate
    raise FileNotFoundError(
        f'Dataset not found in {base_dir}. Expected one of {rel_candidates}. '
        'See data/README.md for dataset placement.'
    )


def load_dataset(mat_path):
    """Load HSI cube and ground truth, returning full pixels and labeled subset."""
    mat = scipy.io.loadmat(mat_path, squeeze_me=True)
    hsi = mat['HSI'].astype(np.float64)
    gt = mat['GT']
    _, _, n_bands = hsi.shape
    X_all = hsi.reshape(-1, n_bands)
    y_all = gt.reshape(-1)
    mask = y_all != 0
    return X_all, X_all[mask], y_all[mask], n_bands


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


def run_benchmark(base_dir, band_counts=(10, 15, 20, 30), n_splits=3, output_json=None):
    """Run the 3-dataset stratified benchmark and optionally save results to JSON."""
    results = {}
    methods = ['GA-CS-U', 'GA-CS-S', 'OPBS', 'ISSC', 'E-FDPC', 'MVPCA', 'Random']

    for ds_name, (rel_candidates, tr_frac) in DATASETS.items():
        mat_path = resolve_dataset_path(base_dir, rel_candidates)
        X_all, X, y, n_bands = load_dataset(mat_path)
        splits = list(StratifiedShuffleSplit(
            n_splits=n_splits, train_size=tr_frac, random_state=42
        ).split(X, y))

        ds_res = {'B': int(n_bands), 'train_frac': tr_frac, 'all_bands': [], 'p_results': {}}
        split_cache = []
        for sp_i, (tr_idx, te_idx) in enumerate(splits):
            seed = 42 + sp_i
            X_tr, y_tr = X[tr_idx], y[tr_idx]
            X_te, y_te = X[te_idx], y[te_idx]
            Xu_raw, Xu_na, Psi_u, X_u_val = gacs.prepare_unsupervised_inputs(X_all, seed=seed)
            Psi_s, X_s_val = gacs.prepare_supervised_inputs(X_tr, y_tr, seed=seed)
            split_cache.append((seed, X_tr, y_tr, X_te, y_te, Xu_raw, Xu_na, Psi_u, X_u_val, Psi_s, X_s_val))
            ds_res['all_bands'].append(evaluate_classifiers(X_tr, y_tr, X_te, y_te, np.arange(n_bands)))

        for p in band_counts:
            L_ev = min(6, max(3, p // 3))
            p_rec = {m: [] for m in methods}
            p_bands = {m: [] for m in methods}
            p_times = {m: [] for m in methods}
            p_rmse = {m: [] for m in methods}

            for seed, X_tr, y_tr, X_te, y_te, Xu_raw, Xu_na, Psi_u, X_u_val, Psi_s, X_s_val in split_cache:
                rng = np.random.RandomState(seed)

                t0 = time.time()
                sel_u, _, _ = gacs.ga_band_select(Psi_u, X_u_val, p, L_ev, seed=seed)
                t_u = time.time() - t0

                t0 = time.time()
                sel_s, _, _ = gacs.ga_band_select(Psi_s, X_s_val, p, L_ev, seed=seed)
                t_s = time.time() - t0

                t0 = time.time()
                sel_op = gacs.opbs_select(Xu_na, p)
                t_op = time.time() - t0

                t0 = time.time()
                sel_is = gacs.issc_select(Xu_na, p, seed=seed)
                t_is = time.time() - t0

                t0 = time.time()
                sel_ef = gacs.efdpc_select(Xu_raw, p)
                t_ef = time.time() - t0

                t0 = time.time()
                sel_mv = gacs.mvpca_select(Xu_raw, p)
                t_mv = time.time() - t0

                sel_rd = np.sort(rng.choice(n_bands, size=p, replace=False))

                selections = {
                    'GA-CS-U': (sel_u, t_u),
                    'GA-CS-S': (sel_s, t_s),
                    'OPBS': (sel_op, t_op),
                    'ISSC': (sel_is, t_is),
                    'E-FDPC': (sel_ef, t_ef),
                    'MVPCA': (sel_mv, t_mv),
                    'Random': (sel_rd, 0.0),
                }
                for mtd, (sel, dt) in selections.items():
                    p_rec[mtd].append(evaluate_classifiers(X_tr, y_tr, X_te, y_te, sel))
                    p_bands[mtd].append((sel + 1).tolist())
                    p_times[mtd].append(dt)
                    p_rmse[mtd].append(gacs.evaluate_cs_rmse(Psi_u, X_u_val, sel, L_ev))

            ds_res['p_results'][str(p)] = {
                'metrics': p_rec, 'bands': p_bands, 'times': p_times, 'rmse': p_rmse
            }
            print(f'{ds_name} p={p}: GA-CS-U={np.mean([r["svm_oa"] for r in p_rec["GA-CS-U"]])*100:.2f}%, '
                  f'GA-CS-S={np.mean([r["svm_oa"] for r in p_rec["GA-CS-S"]])*100:.2f}%')

        results[ds_name] = ds_res

    if output_json:
        with open(output_json, 'w') as fp:
            json.dump(results, fp, indent=2)
    return results


if __name__ == '__main__':
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser(description='Reproduce GA-CS HSI band selection benchmark.')
    parser.add_argument('--data-dir', default=os.path.join(repo_root, 'data'))
    parser.add_argument('--output', default=None)
    args = parser.parse_args()
    run_benchmark(args.data_dir, output_json=args.output)
