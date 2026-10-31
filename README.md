# Sb2S3 phase-state-multiplexed diffractive neural network

Algorithm code for the numerical study **“Accuracy and robustness trade-offs in nonvolatile phase-state-multiplexed Sb₂S₃ diffractive neural networks.”**

The repository implements a two-layer transmissive diffractive deep neural network (D²NN) with one shared Sb₂S₃ pillar geometry. MNIST is evaluated with the amorphous-state response and FashionMNIST with the crystalline-state response. The workflow combines rigorous coupled-wave analysis (RCWA), differentiable angular-spectrum propagation, Gaussian soft lookup, nearest-diameter hard lookup, multi-task optimization, and frozen-model robustness tests.

This is a numerical simulation codebase. It does not claim a fabricated-device experiment.

## Included

- RCWA unit-cell response libraries for Sb₂S₃ pillars embedded in fused silica
- Pillar-height scans and RCWA convergence spot checks
- Differentiable angular-spectrum propagation
- Free-phase and diameter-constrained D²NN models
- Fixed MNIST/FashionMNIST train-validation splits with the official test sets held out
- Two-step nearest-phase mapping and end-to-end diameter optimization
- Independent-geometry, shared equal-weight, and shared PCGrad joint training
- Inverse-loss dynamic weighting and Δn regularization
- Nearest-diameter hard lookup and diameter/material perturbation tests
- Combined Δn and diameter perturbations
- Numerical result aggregation and focused correctness tests

## Excluded intentionally

No plotting, figure-generation, manuscript, submission, legacy experiment, dataset, trained model, checkpoint, or generated result files are included. MNIST and FashionMNIST are downloaded by `torchvision` when training or evaluation starts.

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

For a CPU-only PyTorch installation, follow the official PyTorch installation instructions for your platform. The code selects CUDA when available and otherwise uses CPU. Set the environment variable `V6_DEVICE=cpu` to force CPU execution.

## Repository layout

```text
Sb2S3-D2NN/
├── src/
│   ├── unit_cell_v6.py             # RCWA unit cells and response libraries
│   ├── diffraction.py              # Differentiable angular-spectrum propagation
│   ├── model_v6.py                 # D²NN models, soft/hard lookup, detector logits
│   ├── data_v6.py                  # Dataset download and leakage-free fixed splits
│   ├── phase9_v6.py                # Training, joint optimization, robustness evaluation
│   ├── height_scan_v6.py           # Pillar-height scans and phase-coverage metrics
│   ├── convergence_v6.py           # RCWA production/reference spot checks
│   ├── combined_robustness_v23.py  # Combined material and diameter perturbations
│   ├── summarize_v6.py             # Aggregate JSON results and sample statistics
│   └── test_v6.py                  # Focused physics/data-protocol tests
├── config/
│   └── height_selection.json       # Reported 1250-nm design-selection record
├── requirements.txt
└── README.md
```

Generated datasets and results are written to `data/` and `results/v6/` under the repository root. Both directories are excluded by `.gitignore`.

## Quick correctness check

```bash
python src/test_v6.py
```

The test covers power-to-field-amplitude conversion, soft/hard lookup, forward output shapes, train-validation separation, and the medium-wavelength convention. It does not retrain the networks or recalculate the full RCWA libraries.

## Reproduce the numerical workflow

Run commands from the repository root. The RCWA library calculations and full multi-seed training are computationally expensive; `--resume` reuses compatible checkpoints and partial libraries.

### 1. Build the nominal and Δn response libraries

```bash
python src/phase9_v6.py --phase libraries
```

This builds the 77-point diameter library from 100 to 860 nm in 10-nm increments and the five crystalline-index perturbation libraries. Production RCWA settings are `nG=65` and a `384 × 384` real-space grid.

Optional height scans and convergence checks:

```bash
python src/height_scan_v6.py --height 1250 --step 10
python src/height_scan_v6.py --height 1500 --step 10
python src/convergence_v6.py
```

Additional coarse height scans can be run with `--step 20`.

### 2. Train the seed-36 single-task models

```bash
python src/phase9_v6.py --phase single --seed 36 --resume
```

This trains the free-phase references, performs two-step nearest-phase mapping, and then trains the end-to-end diameter models.

### 3. Run the three joint-optimization repeats

Run the following schemes for each seed `36`, `37`, and `38`:

```bash
python src/phase9_v6.py --phase joint --scheme independent_equal --seed 36 --init-seed 36 --resume
python src/phase9_v6.py --phase joint --scheme shared_equal --seed 36 --init-seed 36 --resume
python src/phase9_v6.py --phase joint --scheme shared_pcgrad_dynamic --seed 36 --init-seed 36 --resume
```

Repeat the commands with `--seed 37` and `--seed 38`. All repeats use the same seed-36 single-task initialization; only joint-stage data order changes. Their statistics therefore describe joint-optimization variability, not variability across fully independent initializations of the complete workflow.

### 4. Train the material-regularization comparison

After the seed-36 shared PCGrad model exists:

```bash
python src/phase9_v6.py --phase dnreg --seed 36 --resume
```

This trains both `nominal_continue` and `dnreg` for the same number of additional epochs.

### 5. Evaluate frozen models

For each of seeds 36, 37, and 38, evaluate the three main schemes:

```bash
python src/phase9_v6.py --phase robust --scheme independent_equal --seed 36
python src/phase9_v6.py --phase robust --scheme shared_equal --seed 36
python src/phase9_v6.py --phase robust --scheme shared_pcgrad_dynamic --seed 36
```

Repeat with seeds 37 and 38. Then evaluate the two additional seed-36 controls:

```bash
python src/phase9_v6.py --phase robust --scheme nominal_continue --seed 36
python src/phase9_v6.py --phase robust --scheme dnreg --seed 36
```

Combined material-index and diameter perturbations:

```bash
python src/combined_robustness_v23.py
```

### 6. Aggregate the numerical results

```bash
python src/summarize_v6.py
```

The summary is written to `results/v6/summary.json`. Aggregation requires the corresponding run JSON files, height-selection record, and RCWA convergence output.

## Evaluation protocol

- Each task uses 54,000 training samples, 6,000 validation samples, and the official 10,000-sample test set.
- Partition seed 36 defines the fixed train-validation split.
- Checkpoints are selected using validation data only; test data are evaluated after model freezing.
- RCWA power transmittance is converted to field amplitude using `sqrt(T)`.
- Soft lookup interpolates complex-amplitude responses; hard lookup selects the actual nearest library diameter.
- Diameter perturbation streams use seeds 66–70; combined robustness uses seeds 66–68.
- Δn regularization and its training-matched control are targeted seed-36 comparisons, not multi-seed training statistics.

## Physical scope

The model assumes an ideal two-state material, a periodic-unit RCWA approximation, homogeneous fused-silica unit-cell and propagation backgrounds, and scalar angular-spectrum propagation. Partial crystallization, thermal gradients, interlayer supports, dispersion, switching energy, and fabricated-device measurements are outside this codebase.
