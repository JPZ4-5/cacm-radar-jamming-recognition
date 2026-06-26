# Causality-Aware Constraint Minimization for Radar Jamming Recognition

This repository contains the cleaned research code for causality-aware constraint minimization (CACM) in radar jamming recognition under multi-attribute distribution shifts.

This first public version includes the Python code for model training, evaluation, plotting, and causal analysis. Generated datasets, trained checkpoints, logs, paper figures, and full radar jamming simulation scripts are not included.

## Repository layout

- `algorithms/`: ERM, invariant baselines, and CACM training modules.
- `datasets/`: Parquet-based radar jamming dataset loader.
- `dataloaders/`: multi-domain training and evaluation dataloaders.
- `models/`: radar image backbones and classifiers.
- `batch_experiments.py`: main ERM/CACM batch experiment launcher.
- `batch_erm.py`, `batch_cacm_multiclass.py`, `batch_invariant.py`: single-run training entry points.
- `run_icc_analysis.py`, `run_icc_per_jamm.py`: graph validation and ICC analysis scripts.
- `plot_roc_confmatrix.py`, `plot_jnr_width_heatmaps_from_csv.py`, `plot_jnr_width_per_class_heatmaps_from_csv.py`: plotting utilities.

## What is not included

The following files are excluded from the GitHub-ready release:

- generated Parquet datasets;
- trained checkpoints and tensor dumps;
- full MATLAB radar jamming simulation scripts;
- local `.git` history;
- IDE settings and Python cache files;
- logs, PDFs, PNGs, and paper figure outputs;
- scratch scripts such as playground/test notebooks.

The full simulation code and generated datasets are withheld from the initial public release due to institutional and dual-use considerations. A sanitized synthetic data-generation example may be added later if release is approved.

## Data format

Training scripts expect a dataset directory containing domain files such as:

```text
train1.parquet
train2.parquet
val.parquet
test.parquet
wvd_axes.parquet
```

Each sample file is expected to contain at least:

- `wvd_amplitude`: flattened WVD/STFT amplitude array;
- `jamming_flags`: one-hot class vector;
- attribute columns such as `JNR_causal_dB` and `A_width` when CACM constraints are used.

## Quick start

Create an environment and install dependencies:

```bash
pip install -r requirements.txt
```

Place an approved dataset under a local path such as:

```text
jamm_dataset/Main_SNR_-15_TestCorr_0.1
```

Run a small ERM/CACM experiment:

```bash
python batch_experiments.py \
  --data_dir jamm_dataset/Main_SNR_-15_TestCorr_0.1 \
  --output_dir outputs/models \
  --runs_per_config 1 \
  --num_workers 1 \
  --gpu_ids 0
```

For CPU-only debugging, reduce `--batch_size`, `--load_n`, and set `--gpu_ids -1`.

## License

The released source code is licensed under the Apache License 2.0. See `LICENSE` for details.

## Citation

If you use this code, please cite the associated paper:

```bibtex
@article{zhu2026cacm,
  title   = {Causality-Aware Constraint Minimization for Robust Radar Jamming Recognition Under Multi-Attribute Distribution Shifts},
  author  = {Zhu, Baiyu and others},
  journal = {IEEE Transactions on Aerospace and Electronic Systems},
  year    = {2026},
  note    = {Under review}
}
```
