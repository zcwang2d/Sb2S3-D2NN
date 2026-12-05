"""Dual-wavelength shared-geometry dual-task training.

MNIST is illuminated at 1550 nm (amorphous lookup), FashionMNIST at 1310 nm
(crystalline lookup); both tasks share the same pillar geometry w1/w2.
Same padded-window propagation as train_joint_padded.py (100 um, 4x window).
Material dispersion is neglected in the two-wavelength model, and both
wavelengths remain above the single-diffraction-order cutoff n*L ~ 1300 nm of
the 900-nm lattice in fused silica.

Schemes: shared_equal, shared_pcgrad_dynamic (independent is trivial here).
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
from model_v6 import D2NN, cross_entropy_from_logits, load_lib
import train_single_padded as single
import train_joint_padded as dual

data_v6.DATA = str(ROOT / "data")
BATCH = 64
POWER = 50.0
DEVICE = torch.device("cpu")
TRAIN_SEED = 36
DISTANCE_UM = 100.0
PADDING_FACTOR = 4
LIB_1550 = ROOT / "results/v6/libraries/h1250_ncr3.3080_step10_nG65_grid384.npz"
LIB_1310 = ROOT / "results/v6/libraries/h1250_w1310_ncr3.3080_step10_nG65_grid384.npz"
LAMBDA_M_1550 = 1550.0 / 1.444
LAMBDA_M_1310 = 1310.0 / 1.444
MNIST_INIT = ROOT / "results/padding_full_single_mnist_v1/pillar_best.pt"
FASHION_INIT = ROOT / "results/padding_full_single_fashion_v1/pillar_best.pt"
# task -> (lambda in medium, lib path)
TASK_CONFIG = {
    "mnist": (LAMBDA_M_1550, LIB_1550, "am"),
    "fashion": (LAMBDA_M_1310, LIB_1310, "cr"),
}


class WavelengthSharedD2NN(D2NN):
    """Shared pillar geometry; per-task wavelength and material library."""

    def __init__(self, libs=None, padding_factor=PADDING_FACTOR):
        lib0 = load_lib(str(TASK_CONFIG["mnist"][1]))
        super().__init__({"d": lib0["d"]}, mode="pillar")
        self.padding_factor = padding_factor
        self.task_libs = {}
        for task, (_, path, state) in TASK_CONFIG.items():
            lib = load_lib(str(path))
            self.task_libs[task] = {
                "lambda_m": TASK_CONFIG[task][0],
                "T": lib[f"T_{state}"],
                "phi": lib[f"phi_{state}"],
            }

    def _lookup_task(self, w, task):
        lib = self.task_libs[task]
        phi, T, d = lib["phi"], lib["T"], self.lib_d
        complex_lib = ((T.clamp(min=0.0).sqrt()) * torch.exp(1j * phi)).to(torch.complex64)
        if self.hard_lookup:
            idx = torch.argmin(torch.abs(w.unsqueeze(-1) - d), dim=-1)
            return complex_lib[idx]
        diff = w.unsqueeze(-1) - d
        weights = torch.exp(-(diff ** 2) / (2.0 * self.lookup_sigma ** 2))
        weights = weights / torch.clamp(weights.sum(dim=-1, keepdim=True), min=1e-30)
        return torch.sum(weights.to(torch.complex64) * complex_lib, dim=-1)

    def forward_field(self, input_field, task):
        factor = self.padding_factor
        m = single.N * factor
        lo = (m - single.N) // 2
        hi = lo + single.N
        u = torch.zeros((input_field.shape[0], m, m), dtype=torch.complex64,
                        device=input_field.device)
        u[:, lo:hi, lo:hi] = input_field
        lam = self.task_libs[task]["lambda_m"]
        for layer in (1, 2):
            u = single.diffraction.angular_spectrum_propagate(u, lam, single.Z, single.PIXEL)
            t = self._lookup_task(self.w1 if layer == 1 else self.w2, task)
            mask = torch.ones((m, m), dtype=torch.complex64, device=u.device)
            mask[lo:hi, lo:hi] = t
            u = u * mask
        u = single.diffraction.angular_spectrum_propagate(u, lam, single.Z, single.PIXEL)
        return u[:, lo:hi, lo:hi]

    def forward(self, input_field, task):
        return self.logits(self.forward_field(input_field, task))

    def diameter_parameters(self):
        return [self.w1, self.w2]


def initialize_model():
    model = WavelengthSharedD2NN(None)
    sd_m = torch.load(MNIST_INIT, map_location="cpu", weights_only=False)
    sd_f = torch.load(FASHION_INIT, map_location="cpu", weights_only=False)
    d = model.lib_d
    with torch.no_grad():
        # high-transmittance pick, but compare each task under ITS OWN wavelength
        amp_m = torch.sqrt(torch.clamp(model.task_libs["mnist"]["T"], min=0.0))
        amp_f = torch.sqrt(torch.clamp(model.task_libs["fashion"]["T"], min=0.0))
        for parameter, key in ((model.w1, "w1"), (model.w2, "w2")):
            idx_m = torch.argmin(torch.abs(sd_m[key].unsqueeze(-1) - d), dim=-1)
            idx_f = torch.argmin(torch.abs(sd_f[key].unsqueeze(-1) - d), dim=-1)
            choose_mnist = amp_m[idx_m] >= amp_f[idx_f]
            parameter.copy_(torch.where(choose_mnist, sd_m[key], sd_f[key]))
    return model


@torch.no_grad()
def accuracy(model, loader, task):
    model.eval()
    correct = total = 0
    for x, y in loader:
        x = x.to(DEVICE).squeeze(1).to(torch.complex64)
        pred = model(x, task).argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.numel()
    return correct / total


@torch.no_grad()
def evaluate_test(model, loaders):
    model.eval()
    soft = {"mnist_am": accuracy(model, loaders["mnist"]["test"], "mnist"),
            "fashion_cr": accuracy(model, loaders["fashion"]["test"], "fashion")}
    old = model.hard_lookup
    model.hard_lookup = True
    hard = {"mnist_am": accuracy(model, loaders["mnist"]["test"], "mnist"),
            "fashion_cr": accuracy(model, loaders["fashion"]["test"], "fashion")}
    model.hard_lookup = old
    return {"soft_lookup": soft, "hard_lookup": hard}


def train(scheme, epochs, lr, outdir, resume=False, joint_seed=TRAIN_SEED):
    outdir.mkdir(parents=True, exist_ok=True)
    ckpt_path = outdir / "best.pt"
    hist_path = outdir / "history.json"
    done_epochs, best_joint, best_epoch, history = 0, 0.0, 0, []
    if resume and ckpt_path.exists() and hist_path.exists():
        history = json.loads(hist_path.read_text(encoding="utf-8"))
        done_epochs = history[-1]["epoch"]
        best_joint = max(e["validation_joint"] for e in history)
        best_epoch = max(range(len(history)),
                         key=lambda i: history[i]["validation_joint"])
        if done_epochs >= epochs:
            print(f"already done {done_epochs}/{epochs}, skipping", flush=True)
            return json.loads((outdir / "results.json").read_text(encoding="utf-8"))
    model = initialize_model()
    if resume and ckpt_path.exists():
        model.load_state_dict(torch.load(ckpt_path, map_location="cpu",
                                         weights_only=False)["model"])
        print(f"warm-started from epoch {done_epochs} (best {best_joint:.4f})", flush=True)
    dynamic = scheme == "shared_pcgrad_dynamic"
    params = model.diameter_parameters()
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.01)
    loaders = {t: data_v6.make_loaders(t, seed=TRAIN_SEED, batch_size=BATCH)
               for t in ("mnist", "fashion")}
    if not history:
        vm = accuracy(model, loaders["mnist"]["validation"], "mnist")
        vf = accuracy(model, loaders["fashion"]["validation"], "fashion")
        best_joint = 0.5 * (vm + vf)
        history = [{"epoch": 0, "train_loss": None, "validation_mnist": vm,
                    "validation_fashion": vf, "validation_joint": best_joint,
                    "best_validation_joint": best_joint,
                    "conflict_batch_pct": 0.0, "elapsed_seconds": 0.0}]
    best_state = dual.cpu_state(model)
    ema_lm = ema_lf = None
    t0 = time.time()
    for ep in range(done_epochs, epochs):
        model.train()
        tr_m = dual.epoch_loader("mnist", ep, joint_seed)
        tr_f = dual.epoch_loader("fashion", ep, joint_seed)
        losses, conflicts, batches = [], 0, 0
        for (xm, ym), (xf, yf) in zip(tr_m, tr_f):
            xm = xm.to(DEVICE).squeeze(1).to(torch.complex64)
            xf = xf.to(DEVICE).squeeze(1).to(torch.complex64)
            ym, yf = ym.to(DEVICE), yf.to(DEVICE)
            lm = cross_entropy_from_logits(model(xm, "mnist"), ym, power=POWER)
            lf = cross_entropy_from_logits(model(xf, "fashion"), yf, power=POWER)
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
        vm = accuracy(model, loaders["mnist"]["validation"], "mnist")
        vf = accuracy(model, loaders["fashion"]["validation"], "fashion")
        joint = 0.5 * (vm + vf)
        if joint > best_joint:
            best_joint = joint
            best_state = dual.cpu_state(model)
            best_epoch = ep + 1
        history.append({"epoch": ep + 1, "train_loss": float(np.mean(losses)),
                        "validation_mnist": vm, "validation_fashion": vf,
                        "validation_joint": joint,
                        "best_validation_joint": best_joint,
                        "conflict_batch_pct": 100.0 * conflicts / max(batches, 1),
                        "elapsed_seconds": time.time() - t0})
        hist_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
        torch.save({"model": best_state, "best_epoch": best_epoch,
                    "best_validation_joint": best_joint}, ckpt_path)
        print(f"{scheme}: epoch={ep+1}/{epochs} loss={history[-1]['train_loss']:.4f} "
              f"valM={vm*100:.2f}% valF={vf*100:.2f}% best={best_joint*100:.2f}%",
              flush=True)
    model.load_state_dict(best_state)
    result = {"scheme": scheme, "wavelengths_nm": {"mnist": 1550, "fashion": 1310},
              "seed": TRAIN_SEED, "joint_seed": joint_seed, "epochs": epochs, "best_epoch": best_epoch,
              "best_validation_joint": best_joint, "params": 2 * 84 * 84}
    result.update(evaluate_test(model, loaders))
    (outdir / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scheme", choices=("shared_equal", "shared_pcgrad_dynamic"),
                    required=True)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--lr", type=float, default=0.003)
    ap.add_argument("--output", type=Path,
                    default=ROOT / "results/padding_dual_wavelength_v1")
    ap.add_argument("--seed", type=int, default=TRAIN_SEED)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    single.Z = DISTANCE_UM * 1000.0
    config = {"purpose": "dual-wavelength shared-geometry dual-task",
              "scheme": args.scheme, "distance_um": DISTANCE_UM,
              "padding_factor": PADDING_FACTOR, "epochs": args.epochs,
              "learning_rate": args.lr, "library_1550": str(LIB_1550),
              "library_1310": str(LIB_1310)}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "config.json").write_text(json.dumps(config, indent=2),
                                             encoding="utf-8")
    train(args.scheme, args.epochs, args.lr, args.output / args.scheme,
          resume=args.resume, joint_seed=args.seed)


if __name__ == "__main__":
    main()
