# Legacy 2024 MATLAB Prototype (Archival Only)

This folder preserves the original 2024 MATLAB prototype scripts (sanitized only to remove local absolute paths and completion audio alarms) for historical provenance.

> **Important:** Use `../matlab/` (or `../python/`) to reproduce the paper. The 2024 scripts contain five structural bugs documented during our codebase audit:

1. **Classwise Supervised Label Dependency (`MainGAAllBand.m`):** Used `GT` labels (`classwise`) inside an iterative per-class GA-CS loop rather than an unlabeled formulation. Now cleanly separated into `GA-CS-U` (unsupervised) and `GA-CS-S` (train-only class-balanced supervised).
2. **3D `zscore(HSI)` Axis Bug (`MainGAAllBand.m`, `MainGASingleBand.m`):** Calling `zscore(HSI)` on a 3D `H x W x B` cube standardized along the first spatial axis (`dim = 1`), and re-standardized inside the loop. Replaced with unsupervised spectral neighbor-regression noise adjustment.
3. **Evaluation Leakage (`PaviaCodeTrainTest.m`):** Tested the 5-fold CV SVM over `testData` containing the entire labeled ground truth while `trainData` was drawn from the same cube, and applied `permIDX` twice. Replaced with strictly disjoint stratified train/test splits.
4. **Underdetermined Sparse Recovery (`KSVD.m`, `fitnessFunction.m`, `cosamp.m`):** Paired `KSVD` default sparsity `L = 1` with `cosamp(..., K = 5)` on `m = 5` measurements (`m < 2K`) without column normalization. Fixed via `K = 64`, `L_dict = 6`, `p > 2L`, and column-normalized OMP/CoSaMP.
5. **No Elitism & Destructive Mutation (`MainGAAllBand.m`, `mutate.m`):** Flipped `randi([1, nBands])` bits per mutation event and overwrote the population without carrying elites forward. Replaced with top-4 elitism, intersection-preserving crossover, and 1–2 swap mutation (`||b||_0 = p`).
