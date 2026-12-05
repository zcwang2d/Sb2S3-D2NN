"""Two-step baseline under the corrected physics (100 um, 4x padding).

Protocol (same as V6): take the validation-selected free-phase single-task
model, map each pixel/layer phase to the nearest wrapped library phase, then
evaluate the resulting pillar device on the test set without retraining.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import data_v6
from model_v6 import load_lib
import train_single_padded as single

data_v6.DATA = str(ROOT / "data")
DEVICE = torch.device("cpu")
BATCH = 256
FREE = {"mnist": ROOT / "results/padding_full_single_mnist_v1/free_best.pt",
        "fashion": ROOT / "results/padding_full_single_fashion_v1/free_best.pt"}
STATE = {"mnist": "am", "fashion": "cr"}


@torch.no_grad()
def test_accuracy(model, loader, state):
    model.eval()
    correct = total = 0
    for x, y in loader:
        x = x.to(DEVICE).squeeze(1).to(torch.complex64)
        pred = model.logits(model.forward_field(x, state)).argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.numel()
    return correct / total


def main():
    single.Z = 100.0 * 1000.0
    lib = load_lib(str(ROOT / "results/v6/libraries/h1250_ncr3.3080_step10_nG65_grid384.npz"))
    out = {"protocol": "nearest wrapped-phase mapping of free model; no retraining",
           "distance_um": 100.0, "padding_factor": 4}
    for task in ("mnist", "fashion"):
        state = STATE[task]
        free_sd = torch.load(FREE[task], map_location="cpu", weights_only=False)
        pillar = single.PaddedD2NN(lib, mode="pillar", padding_factor=4).to(DEVICE)
        phi_lib = lib[f"phi_{state}"]
        wrapped_lib = torch.remainder(phi_lib + np.pi, 2 * np.pi) - np.pi
        diameters = lib["d"]
        with torch.no_grad():
            for key, parameter in (("phi1", pillar.w1), ("phi2", pillar.w2)):
                phi = free_sd[key]
                diff = torch.abs(phi[..., None] - wrapped_lib)
                diff = torch.minimum(diff, 2 * np.pi - diff)
                parameter.copy_(diameters[diff.argmin(dim=-1)])
        loader = data_v6.make_loaders(task, seed=36, batch_size=BATCH)["test"]
        acc = test_accuracy(pillar, loader, state)
        out[f"{task}_{state}"] = acc
        print(f"two-step {task}_{state}: {acc*100:.2f}%", flush=True)
    (ROOT / "results" / "two_step_v1.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
