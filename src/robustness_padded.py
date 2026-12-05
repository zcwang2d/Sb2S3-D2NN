"""Robustness experiments for the corrected finite-window models.

Mirrors the V6 protocol on the 100-um / 4x-padding physics:
  - diameter fabrication error: Gaussian sigma in {10, 20, 40} nm, 5 trials
    (seeds 66-70), diameters clamped to [100, 860] nm
  - delta_n sweep of the crystalline index contrast (cr-state phase scaled by
    dn/dn_nominal, a linear approximation of regenerating the library at each
    index contrast; used only for perturbation analysis, not during training);
    am-state tasks unaffected, as in V6
  - hard lookup (nearest library diameter) versus soft Gaussian lookup
Both argmax and the frozen task-specific linear readout are reported; the
manuscript summarizes robustness with argmax because the readout was fitted on
unperturbed logits.

Configs: wavelength_shared_equal (headline), single-wavelength shared_equal,
independent_equal (baseline). Output: results/robustness_v1/<config>.json
"""
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import data_v6
from model_v6 import load_lib
import train_single_padded as single
import train_joint_padded as dual

data_v6.DATA = str(ROOT / "data")
DEVICE = torch.device("cpu")
BATCH = 256
TRAIN_SEED = 36
DIAMETER_SEEDS = [66, 67, 68, 69, 70]
SIGMAS = [10.0, 20.0, 40.0]
DELTA_NS = [0.35, 0.4875, 0.625, 0.7625, 0.9]
DN_NOMINAL = 3.308 - 2.712

CONFIGS = {
    "wavelength_shared_equal": {
        "base": ROOT / "results/padding_dual_wavelength_v1",
        "wavelength": True, "scheme": "shared_equal",
        "readout": ROOT / "results/padding_dual_wavelength_v1/shared_equal/readout_opt.json",
    },
    "shared_equal": {
        "base": ROOT / "results/padding_dual_full80",
        "wavelength": False, "scheme": "shared_equal",
        "readout": ROOT / "results/padding_dual_full80/shared_equal/readout_opt.json",
    },
    "independent_equal": {
        "base": ROOT / "results/padding_dual_full80",
        "wavelength": False, "scheme": "independent_equal",
        "readout": ROOT / "results/padding_dual_full80/independent_equal/readout_opt.json",
    },
}


def build(cfg):
    if cfg["wavelength"]:
        import train_joint_wavelength as wl
        model = wl.initialize_model()
        states = {"mnist": "mnist", "fashion": "fashion"}
    else:
        lib = load_lib(str(dual.LIB_PATH))
        model = dual.initialize_model(cfg["scheme"], lib)
        states = {"mnist": "am", "fashion": "cr"}
    ckpt = torch.load(cfg["base"] / cfg["scheme"] / "best.pt",
                      map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    readout = json.loads(Path(cfg["readout"]).read_text(encoding="utf-8"))["readout"]
    return model, states, readout


@torch.no_grad()
def task_accuracy(model, loader, state, readout_key, readout):
    model.eval()
    correct_a = correct_r = total = 0
    r = readout[readout_key]
    w = torch.as_tensor(r["w"], dtype=torch.float32)
    b = torch.as_tensor(r["b"], dtype=torch.float32)
    mu = torch.as_tensor(r["mu"], dtype=torch.float32)
    std = torch.as_tensor(r["std"], dtype=torch.float32)
    for x, y in loader:
        x = x.to(DEVICE).squeeze(1).to(torch.complex64)
        logits = model.logits(model.forward_field(x, state)).cpu()
        z = (logits - mu) / std
        correct_a += (logits.argmax(1) == y).sum().item()
        correct_r += ((z @ w.T + b).argmax(1) == y).sum().item()
        total += y.numel()
    return correct_a / total, correct_r / total


def run_config(name, cfg):
    single.Z = 100.0 * 1000.0
    model, states, readout = build(cfg)
    loaders = {t: data_v6.make_loaders(t, seed=TRAIN_SEED, batch_size=BATCH)
               for t in ("mnist", "fashion")}
    out = {"config": name, "protocol": "100um propagation, 4x zero-padding window"}

    def eval_all(tag):
        res = {}
        for task, state in states.items():
            key = f"{task}_{state}"
            a, r = task_accuracy(model, loaders[task]["test"], state, key, readout)
            res[key] = {"argmax": a, "readout": r}
        out[tag] = res
        print(f"{name} {tag}: " + json.dumps({k: round(v['argmax'], 4) for k, v in res.items()}),
              flush=True)

    # pristine baseline
    eval_all("baseline")
    # hard lookup
    model.hard_lookup = True
    eval_all("hard_lookup")
    model.hard_lookup = False
    # diameter fabrication error (perturb every diameter parameter)
    dparams = model.diameter_parameters()
    saved_w = [p.detach().clone() for p in dparams]
    for sigma in SIGMAS:
        trials = {f"{t}_{s}": {"argmax": [], "readout": []} for t, s in states.items()}
        for seed in DIAMETER_SEEDS:
            g = torch.Generator().manual_seed(seed)
            with torch.no_grad():
                for p0, p in zip(saved_w, dparams):
                    p.copy_((p0 + torch.randn(p0.shape, generator=g) * sigma)
                            .clamp(100.0, 860.0))
            for task, state in states.items():
                key = f"{task}_{state}"
                a, r = task_accuracy(model, loaders[task]["test"], state, key, readout)
                trials[key]["argmax"].append(a)
                trials[key]["readout"].append(r)
        with torch.no_grad():
            for p0, p in zip(saved_w, dparams):
                p.copy_(p0)
        entry = {}
        for key, v in trials.items():
            import numpy as np
            entry[key] = {
                "argmax_mean": float(np.mean(v["argmax"])),
                "argmax_std": float(np.std(v["argmax"])),
                "readout_mean": float(np.mean(v["readout"])),
                "readout_std": float(np.std(v["readout"])),
                "trials_argmax": v["argmax"],
            }
        out[f"diameter_sigma_{sigma}"] = entry
        print(f"{name} sigma={sigma}: done", flush=True)
    # delta_n sweep: scale crystalline phase (cr-state tasks only)
    if cfg["wavelength"]:
        phi_cr = model.task_libs["fashion"]["phi"]
    else:
        phi_cr = model.lib_phi_cr
    for dn in DELTA_NS:
        factor = dn / DN_NOMINAL
        with torch.no_grad():
            saved = phi_cr.clone()
            phi_cr.mul_(factor)
        eval_all(f"delta_n_{dn}")
        with torch.no_grad():
            phi_cr.copy_(saved)
    return out


def main():
    outdir = ROOT / "results" / "robustness_v1"
    outdir.mkdir(parents=True, exist_ok=True)
    only = sys.argv[1:] or list(CONFIGS)
    for name in only:
        t0 = time.time()
        result = run_config(name, CONFIGS[name])
        (outdir / f"{name}.json").write_text(json.dumps(result, indent=2),
                                             encoding="utf-8")
        print(f"{name} finished in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
