"""Full dual-task joint training under the corrected finite-window model.

Shared-geometry (equal-weight or PCGrad) and independent-geometry dual-task
optimization on the zero-padded window (100 um segments, 4x aperture), using
the corrected single-task pillar models as initialization. Saves results in a
separate directory and never overwrites the original V6 results. Supports
warm-start resume via --resume and per-run joint shuffle seeds for the
multi-seed repeats reported in the manuscript (data split stays seed 36).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import data_v6
from model_v6 import D2NNDual, cross_entropy_from_logits, load_lib
import train_single_padded as single

data_v6.DATA = str(ROOT / "data")
BATCH = 64
POWER = 50.0
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TRAIN_SEED = 36
DISTANCE_UM = 100.0
PADDING_FACTOR = 4
LIB_PATH = ROOT / "results/v6/libraries/h1250_ncr3.3080_step10_nG65_grid384.npz"
MNIST_INIT = ROOT / "results/padding_full_single_mnist_v1/pillar_best.pt"
FASHION_INIT = ROOT / "results/padding_full_single_fashion_v1/pillar_best.pt"


class PaddedD2NNDual(D2NNDual):
    def __init__(self, lib, padding_factor=PADDING_FACTOR):
        super().__init__(lib)
        self.padding_factor = padding_factor

    def forward_field(self, input_field, state):
        factor = self.padding_factor
        if factor == 1:
            return super().forward_field(input_field, state)
        m = single.N * factor
        lo = (m - single.N) // 2
        hi = lo + single.N
        u = torch.zeros((input_field.shape[0], m, m), dtype=torch.complex64,
                        device=input_field.device)
        u[:, lo:hi, lo:hi] = input_field
        for layer in (1, 2):
            u = single.diffraction.angular_spectrum_propagate(
                u, single.LAMBDA_M, single.Z, single.PIXEL)
            t = self.transmittance(layer, state)
            mask = torch.ones((m, m), dtype=torch.complex64, device=u.device)
            mask[lo:hi, lo:hi] = t
            u = u * mask
        u = single.diffraction.angular_spectrum_propagate(
            u, single.LAMBDA_M, single.Z, single.PIXEL)
        return u[:, lo:hi, lo:hi]


def cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def initialize_model(scheme, lib):
    shared = scheme != "independent_equal"
    model = (single.PaddedD2NN(lib, mode="pillar", padding_factor=PADDING_FACTOR)
             if shared else PaddedD2NNDual(lib, padding_factor=PADDING_FACTOR)).to(DEVICE)
    sd_m = torch.load(MNIST_INIT, map_location="cpu", weights_only=False)
    sd_f = torch.load(FASHION_INIT, map_location="cpu", weights_only=False)
    with torch.no_grad():
        if shared:
            # high-transmittance per-pixel selection between the two task inits
            d = lib["d"]
            amp_am = torch.sqrt(torch.clamp(lib["T_am"], min=0.0))
            amp_cr = torch.sqrt(torch.clamp(lib["T_cr"], min=0.0))
            for parameter, mnist_key, fashion_key in (
                (model.w1, "w1", "w1"), (model.w2, "w2", "w2")):
                idx_m = torch.argmin(torch.abs(sd_m[mnist_key].unsqueeze(-1) - d), dim=-1)
                idx_f = torch.argmin(torch.abs(sd_f[fashion_key].unsqueeze(-1) - d), dim=-1)
                choose_mnist = amp_am[idx_m] >= amp_cr[idx_f]
                parameter.copy_(torch.where(choose_mnist, sd_m[mnist_key], sd_f[fashion_key]))
        else:
            model.w1_m.copy_(sd_m["w1"])
            model.w2_m.copy_(sd_m["w2"])
            model.w1_f.copy_(sd_f["w1"])
            model.w2_f.copy_(sd_f["w2"])
    return model


def epoch_loader(task, epoch, seed):
    return data_v6.make_epoch_train_loader(task, seed=seed, epoch=epoch, batch_size=BATCH)


@torch.no_grad()
def accuracy(model, loader, state):
    model.eval()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        pred = model(x.squeeze(1).to(torch.complex64), state).argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.numel()
    return correct / total


def evaluate_test(model, outdir):
    loaders = {task: data_v6.make_loaders(task, seed=TRAIN_SEED, batch_size=BATCH)
               for task in ("mnist", "fashion")}
    model.eval()
    soft = {
        "mnist_am": accuracy(model, loaders["mnist"]["test"], "am"),
        "fashion_cr": accuracy(model, loaders["fashion"]["test"], "cr"),
    }
    old = model.hard_lookup
    model.hard_lookup = True
    hard = {
        "mnist_am": accuracy(model, loaders["mnist"]["test"], "am"),
        "fashion_cr": accuracy(model, loaders["fashion"]["test"], "cr"),
    }
    model.hard_lookup = old
    return {"soft_lookup": soft, "hard_lookup": hard}


def train_joint(scheme, lib, epochs, lr, outdir, resume=False, joint_seed=TRAIN_SEED):
    outdir.mkdir(parents=True, exist_ok=True)
    ckpt_path = outdir / "best.pt"
    hist_path = outdir / "history.json"
    done_epochs = 0
    best_joint = 0.0
    best_epoch = 0
    history = []
    if resume and ckpt_path.exists() and hist_path.exists():
        history = json.loads(hist_path.read_text(encoding="utf-8"))
        done_epochs = history[-1]["epoch"]
        best_joint = max(e["validation_joint"] for e in history)
        best_epoch = max(range(len(history)),
                         key=lambda i: history[i]["validation_joint"])
        if done_epochs >= epochs:
            print(f"already done {done_epochs}/{epochs}, skipping", flush=True)
            return json.loads((outdir / "results.json").read_text(encoding="utf-8"))
    model = initialize_model(scheme, lib)
    if resume and ckpt_path.exists():
        model.load_state_dict(torch.load(ckpt_path, map_location="cpu",
                                         weights_only=False)["model"])
        print(f"warm-started from {ckpt_path} (epoch {done_epochs}, "
              f"best val_joint={best_joint:.4f})", flush=True)
    dynamic = scheme == "shared_pcgrad_dynamic"
    params = model.diameter_parameters()
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.01)
    loaders = {task: data_v6.make_loaders(task, seed=TRAIN_SEED, batch_size=BATCH)
               for task in ("mnist", "fashion")}
    if not history:
        initial_val_m = accuracy(model, loaders["mnist"]["validation"], "am")
        initial_val_f = accuracy(model, loaders["fashion"]["validation"], "cr")
        best_joint = 0.5 * (initial_val_m + initial_val_f)
        best_state = cpu_state(model)
        best_epoch = 0
        history = [{
            "epoch": 0,
            "train_loss": None,
            "validation_mnist": initial_val_m,
            "validation_fashion": initial_val_f,
            "validation_joint": best_joint,
            "best_validation_joint": best_joint,
            "conflict_batch_pct": 0.0,
            "elapsed_seconds": 0.0,
        }]
    else:
        best_state = cpu_state(model)
    ema_lm = ema_lf = None
    t0 = time.time()
    for ep in range(done_epochs, epochs):
        model.train()
        tr_m = epoch_loader("mnist", ep, joint_seed)
        tr_f = epoch_loader("fashion", ep, joint_seed)
        losses, conflicts, batches = [], 0, 0
        for (xm, ym), (xf, yf) in zip(tr_m, tr_f):
            xm, ym = xm.to(DEVICE), ym.to(DEVICE)
            xf, yf = xf.to(DEVICE), yf.to(DEVICE)
            lm = cross_entropy_from_logits(
                model(xm.squeeze(1).to(torch.complex64), "am"), ym, power=POWER)
            lf = cross_entropy_from_logits(
                model(xf.squeeze(1).to(torch.complex64), "cr"), yf, power=POWER)
            if not (torch.isfinite(lm) and torch.isfinite(lf)):
                continue
            if dynamic:
                if ema_lm is None:
                    ema_lm, ema_lf = lm.item(), lf.item()
                else:
                    ema_lm = 0.9 * ema_lm + 0.1 * lm.item()
                    ema_lf = 0.9 * ema_lf + 0.1 * lf.item()
                wm = ema_lf / (ema_lm + ema_lf + 1e-8)
                wf = ema_lm / (ema_lm + ema_lf + 1e-8)
            else:
                wm = wf = 0.5
            if dynamic:
                gm = list(torch.autograd.grad(lm, params, retain_graph=True))
                gf = list(torch.autograd.grad(lf, params, retain_graph=False))
                dot = sum((a * b).sum() for a, b in zip(gm, gf))
                if dot < 0:
                    nm2 = sum((a * a).sum() for a in gm) + 1e-12
                    nf2 = sum((b * b).sum() for b in gf) + 1e-12
                    gm_p = [a - dot / nf2 * b for a, b in zip(gm, gf)]
                    gf_p = [b - dot / nm2 * a for a, b in zip(gf, gm)]
                    combined = [wm * a + wf * b for a, b in zip(gm_p, gf_p)]
                    conflicts += 1
                else:
                    combined = [wm * a + wf * b for a, b in zip(gm, gf)]
                opt.zero_grad()
                for p, g in zip(params, combined):
                    p.grad = g
                batches += 1
            else:
                opt.zero_grad()
                (wm * lm + wf * lf).backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=10.0)
            opt.step()
            model.clamp_diameters()
            losses.append((wm * lm + wf * lf).item())
        sched.step()
        val_m = accuracy(model, loaders["mnist"]["validation"], "am")
        val_f = accuracy(model, loaders["fashion"]["validation"], "cr")
        joint = 0.5 * (val_m + val_f)
        if joint > best_joint:
            best_joint = joint
            best_state = cpu_state(model)
            best_epoch = ep + 1
        record = {
            "epoch": ep + 1,
            "train_loss": float(np.mean(losses)),
            "validation_mnist": val_m,
            "validation_fashion": val_f,
            "validation_joint": joint,
            "best_validation_joint": best_joint,
            "conflict_batch_pct": 100.0 * conflicts / max(batches, 1),
            "elapsed_seconds": time.time() - t0,
        }
        history.append(record)
        (outdir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        torch.save({"model": best_state, "best_epoch": best_epoch,
                    "best_validation_joint": best_joint},
                   outdir / "best.pt")
        print(f"{scheme}: epoch={ep+1}/{epochs} loss={record['train_loss']:.4f} "
              f"valM={val_m*100:.2f}% valF={val_f*100:.2f}% "
              f"best={best_joint*100:.2f}% elapsed={record['elapsed_seconds']:.0f}s", flush=True)
    model.load_state_dict(best_state)
    result = {
        "scheme": scheme,
        "seed": TRAIN_SEED,
        "joint_seed": joint_seed,
        "initialization_seed": 36,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "best_validation_joint": best_joint,
        "params": 2 * 84 * 84 if scheme != "independent_equal" else 4 * 84 * 84,
    }
    result.update(evaluate_test(model, outdir))
    (outdir / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scheme", choices=("independent_equal", "shared_equal",
                                             "shared_pcgrad_dynamic"), required=True)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results/padding_full_joint_seed36_v1")
    parser.add_argument("--seed", type=int, default=TRAIN_SEED,
                        help="joint-training shuffle seed (split stays seed 36)")
    parser.add_argument("--resume", action="store_true",
                        help="warm-start from existing best.pt/history in the output dir")
    args = parser.parse_args()
    single.Z = DISTANCE_UM * 1000.0
    lib = load_lib(str(LIB_PATH))
    config = {
        "purpose": "full dual-task rerun under corrected finite-window propagation",
        "scheme": args.scheme, "seed": TRAIN_SEED, "initialization_seed": 36,
        "distance_um": DISTANCE_UM, "padding_factor": PADDING_FACTOR,
        "epochs": args.epochs, "learning_rate": args.lr, "batch_size": BATCH,
        "selection": "best mean validation accuracy; test only after training",
        "mnist_initialization": str(MNIST_INIT),
        "fashion_initialization": str(FASHION_INIT),
        "library": str(LIB_PATH),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    train_joint(args.scheme, lib, args.epochs, args.lr, args.output / args.scheme,
                resume=args.resume, joint_seed=args.seed)


if __name__ == "__main__":
    main()
