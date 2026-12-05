"""Task-specific linear readout optimization on frozen dual-task models.

The geometry (pillar diameters) stays untouched. For each task we fit a
10x10 linear classifier (weights + bias) on top of the frozen model's
detector logits, trained on a train-split subset and selected on the
validation split. The original argmax readout is the baseline.

Usage:
  python src/readout_linear.py --schemes shared_equal shared_pcgrad_dynamic independent_equal
"""
import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import data_v6
from model_v6 import load_lib
import train_single_padded as single
import train_joint_padded as dual

data_v6.DATA = str(ROOT / "data")
BATCH = 256
DEVICE = torch.device("cpu")
TRAIN_SEED = 36
TRAIN_FIT_N = 10000


@torch.no_grad()
def extract_logits(model, loader, state, max_n=None):
    model.eval()
    xs, ys = [], []
    n = 0
    for x, y in loader:
        x = x.to(DEVICE).squeeze(1).to(torch.complex64)
        xs.append(model.logits(model.forward_field(x, state)).cpu())
        ys.append(y)
        n += y.numel()
        if max_n is not None and n >= max_n:
            break
    return torch.cat(xs)[:max_n], torch.cat(ys)[:max_n]


def fit_linear_readout(logits, targets, val_logits, val_targets,
                       epochs=2000, lr=0.05, l2=1e-4, seed=0):
    torch.manual_seed(seed)
    mu = logits.mean(0, keepdim=True)
    std = logits.std(0, keepdim=True).clamp(min=1e-8)
    z = (logits - mu) / std
    zval = (val_logits - mu) / std
    w = torch.zeros(10, 10, requires_grad=True)
    b = torch.zeros(10, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=lr)
    for _ in range(epochs):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(z @ w.T + b, targets) \
            + l2 * (w ** 2).sum()
        loss.backward()
        opt.step()
    with torch.no_grad():
        val_acc = ((zval @ w.T + b).argmax(1) == val_targets).double().mean().item()
    return (w.detach(), b.detach(), mu, std), val_acc


@torch.no_grad()
def acc_with_readout(logits, targets, readout):
    w, b, mu, std = readout
    z = (logits - mu) / std
    return ((z @ w.T + b).argmax(1) == targets).double().mean().item()


def build_model(scheme, wavelength):
    if wavelength:
        import train_joint_wavelength as wl
        model = wl.initialize_model()
        return model, {"mnist": "mnist", "fashion": "fashion"}
    lib = load_lib(str(dual.LIB_PATH))
    return dual.initialize_model(scheme, lib), {"mnist": "am", "fashion": "cr"}


def optimize_scheme(scheme, base, wavelength=False):
    model, states = build_model(scheme, wavelength)
    ckpt = torch.load(base / scheme / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    loaders = {t: data_v6.make_loaders(t, seed=TRAIN_SEED, batch_size=BATCH)
               for t in ("mnist", "fashion")}

    out = {"scheme": scheme, "checkpoint_best_epoch": ckpt["best_epoch"],
           "readout": {}, "baseline_argmax": {}}
    for task, state in states.items():
        tr_logits, tr_y = extract_logits(model, loaders[task]["train"], state,
                                         max_n=TRAIN_FIT_N)
        va_logits, va_y = extract_logits(model, loaders[task]["validation"], state)
        te_logits, te_y = extract_logits(model, loaders[task]["test"], state)
        base_test = (te_logits.argmax(1) == te_y).double().mean().item()

        readout, val_acc = fit_linear_readout(tr_logits, tr_y, va_logits, va_y)
        test_acc = acc_with_readout(te_logits, te_y, readout)
        out["baseline_argmax"][f"{task}_{state}"] = base_test
        out["readout"][f"{task}_{state}"] = {
            "val": val_acc, "test": test_acc,
            "w": readout[0].tolist(), "b": readout[1].tolist(),
            "mu": readout[2].tolist(), "std": readout[3].tolist()}
        print(f"{scheme} {task}: argmax test={base_test*100:.2f}% -> "
              f"linear readout test={test_acc*100:.2f}% (val={val_acc*100:.2f}%)",
              flush=True)

    outdir = base / scheme
    (outdir / "readout_opt.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--schemes", nargs="+",
                    default=["shared_equal", "shared_pcgrad_dynamic", "independent_equal"])
    ap.add_argument("--base", type=Path, default=ROOT / "results/padding_dual_full80")
    ap.add_argument("--wavelength", action="store_true")
    args = ap.parse_args()
    single.Z = dual.DISTANCE_UM * 1000.0
    summary = {}
    for scheme in args.schemes:
        summary[scheme] = optimize_scheme(scheme, args.base, wavelength=args.wavelength)
    (args.base / "readout_opt_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
