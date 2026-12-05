# Sb2S3 phase-state-multiplexed diffractive neural network

Algorithm code for the numerical study **"Accuracy and robustness trade-offs in nonvolatile phase-state-multiplexed Sb2S3 diffractive neural networks."**

The repository implements a two-layer transmissive diffractive deep neural network (D2NN) with one shared Sb2S3 pillar geometry. MNIST is evaluated with the amorphous-state response and FashionMNIST with the crystalline-state response. The workflow combines rigorous coupled-wave analysis (RCWA), differentiable angular-spectrum propagation, Gaussian soft lookup, nearest-diameter hard lookup, multi-task optimization, and frozen-model robustness tests.

This is a numerical simulation codebase. It does not claim a fabricated-device experiment.

## Release v2 - corrected finite-window physics (2026-12)

The initial release used direct discrete Fourier transforms of the 84 x 84
device grid for angular-spectrum propagation (periodic boundary conditions,
500 um segments), which produces wrap-around artifacts. Release v2 adds the
corrected propagation model and all training/evaluation scripts used for the
revised manuscript:

- Angular-spectrum propagation on a zero-padded window (4x device aperture)
  with 100 um segments (`train_single_padded.py`, `train_joint_padded.py`,
  `train_joint_wavelength.py`). Window-convergence checks (2x-8x) are included
  in the manuscript.
- Dual-wavelength shared-geometry configuration (MNIST at 1550 nm, FashionMNIST
  at 1310 nm; `train_joint_wavelength.py`, `build_library_1310.py`).
- Task-specific linear readout fitted after freezing (`readout_linear.py`).
- Frozen-model robustness evaluation: diameter error, index-contrast sweep,
  hard lookup (`robustness_padded.py`), and the two-step nearest-phase
  baseline (`two_step_padded.py`).

### Reproduction pipeline (V36 manuscript numbers)

```bash
# 1. unit-cell libraries (1550 nm production library; ~1 h each on CPU)
python src/unit_cell_v6.py
python src/build_library_1310.py

# 2. single-task baselines (defaults: 54000/6000/10000 split, free-phase
#    80 epochs, diameter 40 epochs, 100 um, 4x padded window)
#    -> results/padding_full_single_{mnist,fashion}_v1/
python src/train_single_padded.py --task mnist --state am
python src/train_single_padded.py --task fashion --state cr \
    --output results/padding_full_single_fashion_v1

# 3. joint dual-task training (80 epochs, lr 3e-3; repeat --seed 36/37/38 for
#    the multi-seed repeats reported in the manuscript)
python src/train_joint_padded.py --scheme shared_equal          --epochs 80 --lr 0.003 --seed 36
python src/train_joint_padded.py --scheme shared_pcgrad_dynamic --epochs 80 --lr 0.003 --seed 36
python src/train_joint_padded.py --scheme independent_equal     --epochs 80 --lr 0.003 --seed 36
python src/train_joint_wavelength.py --scheme shared_equal      --epochs 80 --lr 0.003 --seed 36

# 4. task-specific linear readout
python src/readout_linear.py --schemes shared_equal shared_pcgrad_dynamic independent_equal
python src/readout_linear.py --schemes shared_equal shared_pcgrad_dynamic \
    --base results/padding_dual_wavelength_v1 --wavelength

# 5. frozen-model robustness and two-step baseline
python src/robustness_padded.py
python src/two_step_padded.py
```

The legacy V6 pipeline (pillar-height scans, RCWA convergence spot checks, and
the original periodic-boundary training/robustness scripts) is unchanged by the
correction and is described under "Legacy V6 pipeline" below. The Delta-n
regularization experiments of the initial release are superseded and were not
re-run under the corrected propagation model.

## Included

- RCWA unit-cell response libraries for Sb2S3 pillars embedded in fused silica
- Pillar-height scans and RCWA convergence spot checks
- Differentiable angular-spectrum propagation (periodic and zero-padded finite-window variants)
- Free-phase and diameter-constrained D2NN models
- Fixed MNIST/FashionMNIST train-validation splits with the official test sets held out
- Two-step nearest-phase mapping and end-to-end diameter optimization
- Independent-geometry, shared equal-weight, and shared PCGrad joint training
- Task-specific linear readout fitted on frozen models
- Dual-wavelength shared-geometry joint training
- Nearest-diameter hard lookup and diameter/material perturbation tests
- Numerical result aggregation and focused correctness tests

## Excluded intentionally

No plotting, figure-generation, manuscript, submission, dataset, trained model,
checkpoint, or generated result files are included. MNIST and FashionMNIST are
downloaded by `torchvision` when training or evaluation starts.

## Reference environment

The manuscript reports Python 3.12.13, PyTorch 2.11.0, grcwa 0.1.2, float32 precision, and batch size 64. The dependency pins in `requirements.txt` use the matching torchvision 0.26.0 release.

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For a CPU-only PyTorch installation, follow the official PyTorch installation instructions for your platform. The code selects CUDA when available and otherwise uses CPU.

## Repository layout

```text
Sb2S3-D2NN/
├── src/
│   ├── unit_cell_v6.py             # RCWA unit cells and response libraries
│   ├── build_library_1310.py       # 1310-nm library for dual-wavelength training
│   ├── diffraction.py              # Differentiable angular-spectrum propagation
│   ├── model_v6.py                 # D2NN models, soft/hard lookup, detector logits
│   ├── data_v6.py                  # Dataset download and leakage-free fixed splits
│   ├── train_single_padded.py      # v2 single-task training (100 um, 4x padding)
│   ├── train_joint_padded.py       # v2 joint training (shared/PCGrad/independent)
│   ├── train_joint_wavelength.py   # v2 dual-wavelength shared-geometry training
│   ├── readout_linear.py           # v2 task-specific linear readout
│   ├── robustness_padded.py        # v2 frozen-model robustness evaluation
│   ├── two_step_padded.py          # v2 two-step nearest-phase baseline
│   ├── height_scan_v6.py           # Pillar-height scans and phase-coverage metrics
│   ├── convergence_v6.py           # RCWA production/reference spot checks
│   └── summarize_v6.py             # Aggregate JSON results and sample statistics
├── config/
│   └── height_selection.json       # Reported 1250-nm design-selection record
├── requirements.txt
└── README.md
```

Generated datasets and results are written to `data/` and `results/` under the
repository root. Both directories are excluded by `.gitignore`.

## Evaluation protocol

- Each task uses 54,000 training samples, 6,000 validation samples, and the official 10,000-sample test set.
- Partition seed 36 defines the fixed train-validation split.
- Checkpoints are selected using validation data only; test data are evaluated after model freezing.
- RCWA power transmittance is converted to field amplitude using `sqrt(T)`.
- Soft lookup interpolates complex-amplitude responses; hard lookup selects the actual nearest library diameter.
- Diameter perturbation streams use seeds 66-70.
- Multi-seed repeats share the single-task initialization; only joint-stage data order changes between seeds 36/37/38.

## Physical scope

The model assumes an ideal two-state material, a periodic-unit RCWA
approximation, homogeneous fused-silica unit-cell and propagation backgrounds,
and scalar angular-spectrum propagation on a zero-padded window. Partial
crystallization, thermal gradients, interlayer supports, dispersion (except the
two fixed wavelengths of the dual-wavelength configuration), switching energy,
and fabricated-device measurements are outside this codebase.

## Legacy V6 pipeline

The pillar-height scans and RCWA convergence checks of the initial release are
unchanged by the propagation correction:

```bash
python src/height_scan_v6.py --height 1250 --step 10
python src/height_scan_v6.py --height 1500 --step 10
python src/convergence_v6.py
```

The original periodic-boundary training and robustness scripts (`phase9_v6.py`,
`combined_robustness_v23.py`, `test_v6.py`) are retained in the packaged release
`Sb2S3-D2NN.zip` for reference; their propagation model is superseded by the
release-v2 scripts above.
