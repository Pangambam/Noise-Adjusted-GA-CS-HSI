# Noise-Adjusted GA-CS for Hyperspectral Band Selection

Official MATLAB and Python implementation accompanying the manuscript submitted to *Remote Sensing Letters*:

> **Noise-Adjusted Compressive Sensing and Genetic Algorithm Optimization for Hyperspectral Band Selection**  
> Shubham Maurya, Anubha Prajapati, Pangambam Sendash Singh, Sounak Sadhukhan, Subbiah Karthikeyan, and Pramod Kumar Soni

## Overview

Applying reconstruction-driven Compressive Sensing (CS) directly to hyperspectral cubes fails in practice:
- **Global scaling** allows high-amplitude VNIR bands to dominate SWIR bands in full-spectrum RMSE.
- **Per-band $z$-scoring** inflates low-SNR water-absorption and sensor-edge bands to unit variance, causing CS reconstruction error minimization to chase random sensor noise.

This repository implements a **Noise-Adjusted GA-CS** band selection framework that:
1. Estimates per-band local prediction residual standard deviation $\hat{\sigma}_j$ unsupervised via adjacent-band linear regression and centers/scales spectra into noise-adjusted space $\tilde{x}_{i,j} = (x_{i,j} - \mu_j)/\hat{\sigma}_j$, suppressing low-SNR water-absorption/edge channels while balancing VNIR–SWIR energy without labels or manual band removal.
2. Learns an adaptive sparsifying dictionary $\mathbf{\Psi} \in \mathbb{R}^{B \times 64}$ via **K-SVD** under two symmetric regimes: unsupervised (**GA-CS-U**) and train-only class-balanced supervised (**GA-CS-S**).
3. Optimizes a fixed-cardinality $p$-band subset via an **elitist Genetic Algorithm** (intersection-preserving crossover, 1–2 swap mutation, hash cache) minimizing full-spectrum CS reconstruction RMSE with **column-normalized OMP** (ablated against **CoSaMP**).

## Repository Structure

```text
Noise-Adjusted-GA-CS-HSI/
├── matlab/                  # Bug-fixed MATLAB implementation matching the RSL paper
│   ├── run_gacs_benchmark.m
│   ├── gacs_band_select.m
│   ├── estimate_band_noise_std.m
│   ├── noise_adjust_fit_transform.m
│   ├── learn_ksvd.m
│   ├── fast_omp.m
│   ├── fast_cosamp.m
│   ├── prepare_unsupervised_inputs.m
│   ├── prepare_supervised_inputs.m
│   ├── opbs_select.m
│   ├── issc_select.m
│   ├── efdpc_select.m
│   ├── mvpca_select.m
│   ├── grid_select.m
│   ├── random_search_select.m
│   └── evaluate_cs_rmse.m
├── python/                  # Exact Python benchmark scripts used for Tables 1–3 & Figures 2–4
│   ├── gacs_band_selection.py
│   └── reproduce_rsl_results.py
├── data/                    # Place IndianPines.mat, Pavia.mat, Salinas.mat here (see data/README.md)
├── legacy_2024_matlab/      # Archived 2024 prototype scripts with documented bug notes
├── requirements.txt
└── LICENSE
```

## Quick Start

### 1. MATLAB (`matlab/`)

Requires MATLAB (with Statistics and Machine Learning Toolbox for `kmeans`, `fitcecoc`, and `TreeBagger`).

1. Place `IndianPines.mat`, `Pavia.mat`, and `Salinas.mat` inside `data/` (optional — if empty, a synthetic 60-band smoke test runs automatically).
2. In MATLAB, run:
```matlab
cd matlab
results = run_gacs_benchmark();
```

### 2. Python Reproduction (`python/`)

Tested with Python 3.10+ (`numpy`, `scipy`, `scikit-learn`):

```bash
pip install -r requirements.txt
python python/reproduce_rsl_results.py --data-dir data --output results_rsl.json
```
Optional flags: `--maps-npz <path>` saves Split-1 classification maps; `--no-ablations` skips Indian Pines preprocessing and CoSaMP ablations for faster classification runs.

## Key Benchmark Summary (3-Split Within-Scene RBF-SVM OA % at $p=30$ Bands)

| Dataset | All Bands ($B$) | GA-CS-U | GA-CS-S | OPBS-NA | OPBS-Raw | ISSC | E-FDPC | MVPCA | Grid | RandSearch |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Indian Pines (`10%/90%`, $B=200$) | 78.65 | **78.03** | 77.82 | 76.57 | 67.70 | 72.13 | 65.61 | 61.03 | 74.45 | 75.07 |
| Pavia University (`5%/95%`, $B=103$) | 89.10 | 87.30 | 88.47 | 88.22 | **89.29** | 83.95 | 83.00 | 85.35 | 88.68 | 87.40 |
| Salinas (`5%/95%`, $B=204$) | 90.73 | 90.24 | 90.21 | **90.37** | 89.53 | 88.52 | 89.67 | 84.95 | 89.90 | 90.07 |

On the 45-pixel search set, `GA-CS-U` attains the lowest scaled CS RMSE across all **12** `(dataset, p)` settings ($p \in \{10, 15, 20, 30\}$), whereas on 1,000 independent unseen spectra per split `OPBS-NA` achieves lower out-of-sample scaled OMP RMSE in 11/12 cases (and `OPBS-NA`/`OPBS-Raw` lead under unconstrained OLS reconstruction in all 12/12 cases). Meanwhile, noise-adjusted scaling substantially improves AVIRIS classification (`+8.51` to `+11.72` pp for `OPBS-NA` over `OPBS-Raw`, and top OA for `GA-CS-U` on Indian Pines at $p \in \{15, 20, 30\}$), while class balancing (`GA-CS-S`) lifts background-skewed Pavia University over `GA-CS-U`.

## Citation

If you use this code in your research, please cite:

```bibtex
@misc{maurya2026noiseadjusted,
  title  = {Noise-Adjusted Compressive Sensing and Genetic Algorithm Optimization for Hyperspectral Band Selection},
  author = {Maurya, Shubham and Prajapati, Anubha and Singh, Pangambam Sendash and Sadhukhan, Sounak and Karthikeyan, Subbiah and Soni, Pramod Kumar},
  year   = {2026},
  note   = {Accompanying manuscript submitted to Remote Sensing Letters}
}
```
