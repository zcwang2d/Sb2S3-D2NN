"""From-scratch single-task training under zero-padded angular-spectrum propagation.

Trains the free-phase reference and the end-to-end diameter model for one task
under the corrected finite-window propagation model (100 um segments,
configurable zero-padding factor). Also evaluates each frozen model at
padding factors 1-4 to document window convergence. Does not overwrite any
legacy V6 artifacts.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))
import data_v6
import diffraction
from model_v6 import D2NN, load_lib, cross_entropy_from_logits

data_v6.DATA = str(ROOT / "data")
N = 84
PIXEL = 900.0
LAMBDA_M = 1550.0 / 1.444
Z = 5e5
BATCH = 64
POWER = 50.0
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TASK = "mnist"
STATE = "am"


class PaddedD2NN(D2NN):
    def __init__(self, lib, mode="pillar", padding_factor=4):
        super().__init__(lib, mode=mode)
        self.padding_factor = padding_factor

    def forward_field(self, input_field, state):
        factor = self.padding_factor
        if factor == 1:
            return super().forward_field(input_field, state)
        m = N * factor
        lo = (m - N) // 2
        hi = lo + N
        u = torch.zeros((input_field.shape[0], m, m), dtype=torch.complex64,
                        device=input_field.device)
        u[:, lo:hi, lo:hi] = input_field
        for layer in (1, 2):
            u = diffraction.angular_spectrum_propagate(u, LAMBDA_M, Z, PIXEL)
            t = self.transmittance(layer, state)
            mask = torch.ones((m, m), dtype=torch.complex64, device=u.device)
            mask[lo:hi, lo:hi] = t
            u = u * mask
        u = diffraction.angular_spectrum_propagate(u, LAMBDA_M, Z, PIXEL)
        return u[:, lo:hi, lo:hi]


def cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def make_subset(train_samples, val_samples, test_samples):
    train_idx, val_idx = data_v6.split_indices(TASK, seed=36)
    train_val = data_v6._dataset(TASK, train=True)
    base_train = Subset(train_val, train_idx)
    base_val = Subset(train_val, val_idx)
    test = data_v6._dataset(TASK, train=False)
    rng = np.random.default_rng(20261201)
    tr_pos = np.sort(rng.choice(len(base_train), train_samples, replace=False)).tolist()
    va_pos = np.sort(rng.choice(len(base_val), val_samples, replace=False)).tolist()
    te_pos = np.sort(rng.choice(len(test), test_samples, replace=False)).tolist()
    return {
        "train": Subset(base_train, tr_pos),
        "validation": Subset(base_val, va_pos),
        "test": Subset(test, te_pos),
        "positions": {"train": tr_pos, "validation": va_pos, "test": te_pos},
    }


def train_loader(dataset, epoch):
    generator = torch.Generator().manual_seed(36 + 10007 * epoch)
    return DataLoader(dataset, batch_size=BATCH, shuffle=True,
                      generator=generator, num_workers=0)


def eval_loader(dataset):
    return DataLoader(dataset, batch_size=BATCH, shuffle=False, num_workers=0)


@torch.no_grad()
def accuracy(model, loader, factor):
    model.eval()
    model.padding_factor = factor
    correct = total = 0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        pred = model(x.squeeze(1).to(torch.complex64), STATE).argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.numel()
    return correct / total


def train(mode, model, train_set, val_set, lr, epochs, label, outdir, factor):
    if mode == "free":
        params = [model.phi1, model.phi2]
    else:
        params = model.diameter_parameters()
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.01)
    best_val, best_state, best_epoch = -1.0, None, None
    history = []
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        model.padding_factor = factor
        losses = []
        for x, y in train_loader(train_set, ep):
            x, y = x.to(DEVICE), y.to(DEVICE)
            loss = cross_entropy_from_logits(
                model(x.squeeze(1).to(torch.complex64), STATE), y, power=POWER)
            opt.zero_grad()
            loss.backward()
            if mode != "free":
                torch.nn.utils.clip_grad_norm_(params, max_norm=10.0)
            opt.step()
            if mode != "free":
                model.clamp_diameters()
            losses.append(loss.item())
        sched.step()
        val = accuracy(model, eval_loader(val_set), factor)
        if val > best_val:
            best_val = val
            best_state = cpu_state(model)
            best_epoch = ep + 1
        record = {"epoch": ep + 1, "train_loss": float(np.mean(losses)),
                  "validation": val, "best_validation": best_val,
                  "elapsed_seconds": time.time() - t0}
        history.append(record)
        (outdir / f"{label}_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        torch.save(best_state, outdir / f"{label}_best.pt")
        print(f"{label}: epoch={ep+1}/{epochs} loss={record['train_loss']:.4f} "
              f"val={val*100:.2f}% best={best_val*100:.2f}% "
              f"elapsed={record['elapsed_seconds']:.0f}s", flush=True)
    model.load_state_dict(best_state)
    return {"best_epoch": best_epoch, "best_validation": best_val,
            "state_path": str(outdir / f"{label}_best.pt")}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-samples", type=int, default=54000)
    parser.add_argument("--val-samples", type=int, default=6000)
    parser.add_argument("--test-samples", type=int, default=10000)
    parser.add_argument("--free-epochs", type=int, default=80)
    parser.add_argument("--pillar-epochs", type=int, default=40)
    parser.add_argument("--free-lr", type=float, default=1e-3)
    parser.add_argument("--pillar-lr", type=float, default=1e-2)
    parser.add_argument("--padding-factor", type=int, default=4)
    parser.add_argument("--distance-um", type=float, default=100.0)
    parser.add_argument("--task", choices=("mnist", "fashion"), default="mnist")
    parser.add_argument("--state", choices=("am", "cr"), default="am")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results/padding_full_single_mnist_v1")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    global Z, TASK, STATE
    Z = args.distance_um * 1000.0
    TASK = args.task
    STATE = args.state
    torch.manual_seed(36)
    np.random.seed(36)

    lib_path = ROOT / "results/v6/libraries/h1250_ncr3.3080_step10_nG65_grid384.npz"
    lib = load_lib(str(lib_path))
    subsets = make_subset(args.train_samples, args.val_samples, args.test_samples)
    config = {
        "purpose": f"from-scratch zero-padding single-task (production) {TASK} experiment",
        "device": str(DEVICE), "task": TASK, "state": STATE, "seed": 36,
        "library": str(lib_path), "training_padding_factor": args.padding_factor,
        "distance_um": args.distance_um,
        "train_samples": args.train_samples, "validation_samples": args.val_samples,
        "test_samples": args.test_samples, "batch_size": BATCH,
        "free_epochs": args.free_epochs, "free_lr": args.free_lr,
        "pillar_epochs": args.pillar_epochs, "pillar_lr": args.pillar_lr,
        "selection": "best validation accuracy only; test evaluated after training",
        "subset_positions": subsets["positions"],
    }
    (args.output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    free = PaddedD2NN(lib, mode="free", padding_factor=args.padding_factor).to(DEVICE)
    free_info = train("free", free, subsets["train"], subsets["validation"],
                      args.free_lr, args.free_epochs, "free", args.output,
                      args.padding_factor)
    print(f"free training completed: {free_info}", flush=True)

    free_state = cpu_state(free)
    pillar = PaddedD2NN(lib, mode="pillar", padding_factor=args.padding_factor).to(DEVICE)
    # Map validation-selected padded free phases to nearest unit-cell diameters
    # to provide a warm-start initialization for end-to-end diameter optimization.
    with torch.no_grad():
        phi_lib = lib[f"phi_{STATE}"].to(DEVICE)
        wrapped_lib = torch.remainder(phi_lib + np.pi, 2 * np.pi) - np.pi
        diameters = lib["d"].to(DEVICE)
        for key, parameter in (("phi1", pillar.w1), ("phi2", pillar.w2)):
            phi = free_state[key].to(DEVICE)
            diff = torch.abs(phi[..., None] - wrapped_lib)
            diff = torch.minimum(diff, 2 * np.pi - diff)
            parameter.copy_(diameters[diff.argmin(dim=-1)])
    pillar_info = train("pillar", pillar, subsets["train"], subsets["validation"],
                        args.pillar_lr, args.pillar_epochs, "pillar", args.output,
                        args.padding_factor)
    print(f"pillar training completed: {pillar_info}", flush=True)

    result = {"free": free_info, "pillar": pillar_info}
    for factor in (1, 2, 3, 4):
        result[f"padded_free_factor{factor}"] = accuracy(
            free, eval_loader(subsets["test"]), factor)
        result[f"padded_pillar_factor{factor}"] = accuracy(
            pillar, eval_loader(subsets["test"]), factor)

    (args.output / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
