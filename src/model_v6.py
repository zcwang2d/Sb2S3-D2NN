"""V6 D2NN models: power-to-amplitude correction and true hard lookup."""
import os

import numpy as np
import torch
from torch import nn

import diffraction

SIZE = 84
LAMBDA0 = 1550.0
N_MEDIUM = 1.444
WAVELENGTH_MEDIUM = LAMBDA0 / N_MEDIUM
PIXEL = 900.0
Z = (5e5, 5e5, 5e5)
DTYPE = torch.float32


def load_lib(path):
    with np.load(path) as data:
        return {k: torch.tensor(data[k], dtype=DTYPE)
                for k in ("d", "phi_am", "T_am", "phi_cr", "T_cr")}


def _complex_library(phi, T):
    """RCWA T is power transmittance; propagation requires field amplitude."""
    return torch.sqrt(torch.clamp(T, min=0.0)) * torch.exp(1j * phi)


class D2NN(nn.Module):
    def __init__(self, lib, mode="pillar", lookup_sigma=15.0):
        super().__init__()
        self.mode = mode
        self.lookup_sigma = lookup_sigma
        self.hard_lookup = False
        if mode == "free":
            self.phi1 = nn.Parameter(torch.zeros(SIZE, SIZE, dtype=DTYPE))
            self.phi2 = nn.Parameter(torch.zeros(SIZE, SIZE, dtype=DTYPE))
        elif mode == "pillar":
            self.w1 = nn.Parameter(torch.full((SIZE, SIZE), 480.0, dtype=DTYPE))
            self.w2 = nn.Parameter(torch.full((SIZE, SIZE), 480.0, dtype=DTYPE))
            for key, value in lib.items():
                self.register_buffer(f"lib_{key}", value)
        else:
            raise ValueError(mode)

    def _lookup(self, w, state):
        phi = self.lib_phi_am if state == "am" else self.lib_phi_cr
        T = self.lib_T_am if state == "am" else self.lib_T_cr
        complex_lib = _complex_library(phi, T).to(torch.complex64)
        if self.hard_lookup:
            idx = torch.argmin(torch.abs(w.unsqueeze(-1) - self.lib_d), dim=-1)
            return complex_lib[idx]
        diff = w.unsqueeze(-1) - self.lib_d
        weights = torch.exp(-(diff ** 2) / (2.0 * self.lookup_sigma ** 2))
        weights = weights / torch.clamp(weights.sum(dim=-1, keepdim=True), min=1e-30)
        return torch.sum(weights.to(torch.complex64) * complex_lib, dim=-1)

    def transmittance(self, layer, state):
        if self.mode == "free":
            phi = self.phi1 if layer == 1 else self.phi2
            return torch.exp(1j * phi)
        return self._lookup(self.w1 if layer == 1 else self.w2, state)

    def forward_field(self, input_field, state):
        u = diffraction.angular_spectrum_propagate(
            input_field, WAVELENGTH_MEDIUM, Z[0], PIXEL)
        u = u * self.transmittance(1, state)
        u = diffraction.angular_spectrum_propagate(u, WAVELENGTH_MEDIUM, Z[1], PIXEL)
        u = u * self.transmittance(2, state)
        return diffraction.angular_spectrum_propagate(u, WAVELENGTH_MEDIUM, Z[2], PIXEL)

    @staticmethod
    def logits(out_field):
        intensity = out_field.abs() ** 2
        band = intensity[:, 21:63, 2:82]
        return band.reshape(band.shape[0], 42, 10, 8).mean(dim=(-1, -3))

    def forward(self, input_field, state):
        return self.logits(self.forward_field(input_field, state))

    def clamp_diameters(self):
        if self.mode == "pillar":
            with torch.no_grad():
                self.w1.clamp_(100.0, 860.0)
                self.w2.clamp_(100.0, 860.0)

    def diameter_parameters(self):
        return [self.w1, self.w2]


class D2NNDual(nn.Module):
    """Independent geometries with exactly the same V6 response as D2NN.

    Note: D2NNDual.forward_field inherits the periodic (unpadded) V6
    propagation. The release-v2 scripts use padded variants; see
    train_joint_padded.py and train_joint_wavelength.py.
    """
    def __init__(self, lib, lookup_sigma=15.0):
        super().__init__()
        self.lookup_sigma = lookup_sigma
        self.hard_lookup = False
        self.w1_m = nn.Parameter(torch.full((SIZE, SIZE), 480.0, dtype=DTYPE))
        self.w2_m = nn.Parameter(torch.full((SIZE, SIZE), 480.0, dtype=DTYPE))
        self.w1_f = nn.Parameter(torch.full((SIZE, SIZE), 480.0, dtype=DTYPE))
        self.w2_f = nn.Parameter(torch.full((SIZE, SIZE), 480.0, dtype=DTYPE))
        for key, value in lib.items():
            self.register_buffer(f"lib_{key}", value)

    def _lookup(self, w, state):
        phi = self.lib_phi_am if state == "am" else self.lib_phi_cr
        T = self.lib_T_am if state == "am" else self.lib_T_cr
        complex_lib = _complex_library(phi, T).to(torch.complex64)
        if self.hard_lookup:
            idx = torch.argmin(torch.abs(w.unsqueeze(-1) - self.lib_d), dim=-1)
            return complex_lib[idx]
        diff = w.unsqueeze(-1) - self.lib_d
        weights = torch.exp(-(diff ** 2) / (2.0 * self.lookup_sigma ** 2))
        weights = weights / torch.clamp(weights.sum(dim=-1, keepdim=True), min=1e-30)
        return torch.sum(weights.to(torch.complex64) * complex_lib, dim=-1)

    def transmittance(self, layer, state):
        if state == "am":
            w = self.w1_m if layer == 1 else self.w2_m
        else:
            w = self.w1_f if layer == 1 else self.w2_f
        return self._lookup(w, state)

    forward_field = D2NN.forward_field
    logits = staticmethod(D2NN.logits)
    forward = D2NN.forward

    def clamp_diameters(self):
        with torch.no_grad():
            for p in self.diameter_parameters():
                p.clamp_(100.0, 860.0)

    def diameter_parameters(self):
        return [self.w1_m, self.w2_m, self.w1_f, self.w2_f]


def cross_entropy_from_logits(logits, target, power=50.0):
    return nn.functional.cross_entropy(logits * power, target)


@torch.no_grad()
def accuracy(model, loader, state, power=50.0):
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    correct, total = 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(to_complex(x), state)
        correct += ((logits * power).argmax(dim=1) == y).sum().item()
        total += y.numel()
    if was_training:
        model.train()
    return correct / total


def to_complex(x):
    return x.squeeze(1).to(torch.complex64)


@torch.no_grad()
def evaluate_hard_lookup(model, loaders):
    """Evaluate a frozen model after true nearest-neighbor diameter quantization."""
    old = model.hard_lookup
    model.hard_lookup = True
    result = {task: accuracy(model, loaders[task]["test"], state)
              for task, state in (("mnist", "am"), ("fashion", "cr"))}
    model.hard_lookup = old
    return result
