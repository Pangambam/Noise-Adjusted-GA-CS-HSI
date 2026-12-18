# Benchmark Hyperspectral Datasets

Raw `.mat` hyperspectral cubes are excluded from Git tracking because several scene and intermediate files exceed GitHub's 100 MB single-file limit.

## Expected Files

Place the benchmark `.mat` files inside this `data/` directory using variable names `HSI` (`H x W x B` spectral cube) and `GT` (`H x W` ground-truth label map, where `0` is unlabeled background):

- `data/IndianPines.mat` — AVIRIS Indian Pines (`145 x 145 x 200`, 16 classes)
- `data/Pavia.mat` — ROSIS Pavia University (`610 x 340 x 103`, 9 classes)
- `data/Salinas.mat` — AVIRIS Salinas (`512 x 217 x 204`, 16 classes)

All three standard benchmark datasets are publicly distributed via the Grupo de Inteligencia Computacional (GIC), University of the Basque Country:
https://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes

## Quick Check Without Downloads

Running `matlab/run_gacs_benchmark.m` without `.mat` files in `data/` automatically runs a built-in synthetic 60-band hyperspectral sanity test (with simulated low-SNR noisy bands) so you can verify the pipeline immediately.
