"""Leakage-free MNIST/FashionMNIST train/validation/test pipelines for V6."""
import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
V6 = os.path.join(ROOT, "results", "v6")
os.makedirs(V6, exist_ok=True)
SIZE = 84


def _dataset(task, train):
    cls = datasets.MNIST if task == "mnist" else datasets.FashionMNIST
    tf = transforms.Compose([transforms.Resize((SIZE, SIZE)), transforms.ToTensor()])
    return cls(DATA, train=train, download=True, transform=tf)


def split_indices(task, seed=36, n_val=6000):
    """Create or load a fixed train/validation split; test is never split or used here."""
    path = os.path.join(V6, f"split_{task}_seed{seed}.json")
    n_train = 60000
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            obj = json.load(f)
        train_idx, val_idx = obj["train"], obj["validation"]
    else:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n_train).tolist()
        val_idx, train_idx = perm[:n_val], perm[n_val:]
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"task": task, "seed": seed, "n_val": n_val,
                       "train": train_idx, "validation": val_idx}, f)
    assert len(train_idx) == n_train - n_val and len(val_idx) == n_val
    assert not set(train_idx).intersection(val_idx)
    return train_idx, val_idx


def make_loaders(task, seed=36, batch_size=64):
    train_idx, val_idx = split_indices(task, seed=36)
    train_val = _dataset(task, train=True)
    subsets = {
        "train": Subset(train_val, train_idx),
        "validation": Subset(train_val, val_idx),
        "test": _dataset(task, train=False),
    }
    loaders = {}
    for split, dataset in subsets.items():
        generator = torch.Generator().manual_seed(seed)
        loaders[split] = DataLoader(
            dataset, batch_size=batch_size, shuffle=(split == "train"),
            generator=generator, num_workers=0, drop_last=False)
    return loaders


def make_epoch_train_loader(task, seed, epoch, batch_size=64):
    """Deterministic per-epoch shuffle makes interrupted/resumed runs reproducible."""
    train_idx, _ = split_indices(task, seed=36)
    dataset = Subset(_dataset(task, train=True), train_idx)
    generator = torch.Generator().manual_seed(seed + 10007 * epoch)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True,
                      generator=generator, num_workers=0, drop_last=False)


def to_input_field(x):
    return x.squeeze(1).to(torch.complex64)
