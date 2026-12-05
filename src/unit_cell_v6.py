"""V6 RCWA libraries with a homogeneous fused-silica background.

The unit-cell background and the ASM propagation medium are both fused silica,
so the V6 device is an Sb2S3 pillar array embedded in fused silica.  RT_Solve
returns power transmittance T; field-amplitude magnitude is therefore sqrt(T).
At 1550 nm and a 900 nm period only the zeroth order propagates in this medium.
"""
import argparse
import json
import os

import numpy as np
import grcwa

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V6 = os.path.join(ROOT, "results", "v6")
LIBRARIES = os.path.join(V6, "libraries")
os.makedirs(LIBRARIES, exist_ok=True)

LAMBDA0 = 1550.0
PERIOD = 900.0
N_MEDIUM = 1.444
N_AM = 2.712
N_CR = 3.308
D_MIN, D_MAX = 100.0, 860.0


def simulate_cell(d_nm, n_pillar, h=1250.0, n_medium=N_MEDIUM,
                  wavelength=LAMBDA0, period=PERIOD, nG=65, Ngrid=384):
    """Return zeroth-order power transmittance and its phase (radians)."""
    # grcwa uses vacuum frequency; the medium enters through epsilon = n^2.
    freq = 1.0 / wavelength
    obj = grcwa.obj(nG, [period, 0.0], [0.0, period], freq, 0.0, 0.0, verbose=0)
    obj.Add_LayerUniform(0.0, n_medium ** 2)
    obj.Add_LayerGrid(h, Ngrid, Ngrid)
    obj.Add_LayerUniform(0.0, n_medium ** 2)
    obj.Init_Setup()

    x = np.linspace(-period / 2, period / 2, Ngrid, endpoint=False)
    y = np.linspace(-period / 2, period / 2, Ngrid, endpoint=False)
    X, Y = np.meshgrid(x, y, indexing="ij")
    radius = d_nm / 2.0
    eps = np.where(X ** 2 + Y ** 2 <= radius ** 2,
                   n_pillar ** 2, n_medium ** 2)
    obj.GridLayer_geteps(eps)
    obj.MakeExcitationPlanewave(0.0, 0.0, 1.0, 0.0,
                                order=0, direction="forward")
    _, T = obj.RT_Solve(normalize=1)
    ai, _ = obj.GetAmplitudes(obj.Layer_N - 1, 0.0)
    ai = np.asarray(ai).reshape(-1)
    G = np.asarray(obj.G)
    idx0 = int(np.argmin(np.abs(G[:, 0]) + np.abs(G[:, 1])))
    return float(T), float(np.angle(ai[idx0]))


def build_library(h=1250.0, n_cr=N_CR, step=10.0, nG=65, Ngrid=384,
                  tag=None, verbose=True, reuse_am_from=None):
    d = np.arange(D_MIN, D_MAX + 1e-6, step, dtype=np.float64)
    tag = tag or f"h{int(round(h))}_ncr{n_cr:.4f}_step{step:g}_nG{nG}_grid{Ngrid}"
    path = os.path.join(LIBRARIES, f"{tag}.npz")
    values = {"am": ([], []), "cr": ([], [])}
    states = [("cr", n_cr)] if reuse_am_from else [("am", N_AM), ("cr", n_cr)]
    for state, n in states:
        partial = path + f".{state}.partial.npz"
        if os.path.exists(partial):
            with np.load(partial) as saved:
                if not np.allclose(saved["d"], d[:len(saved["d"])]):
                    raise ValueError(f"incompatible partial library: {partial}")
                values[state] = (saved["T"].tolist(), saved["phi"].tolist())
        start = len(values[state][0])
        if verbose and start:
            print(f"[v6-library] resume {state} at {start}/{len(d)}", flush=True)
        for diameter in d[start:]:
            T, phi = simulate_cell(diameter, n, h=h, nG=nG, Ngrid=Ngrid)
            values[state][0].append(T)
            values[state][1].append(phi)
            np.savez(partial, d=d[:len(values[state][0])],
                     T=np.asarray(values[state][0]), phi=np.asarray(values[state][1]))
        os.remove(partial)
        if verbose:
            print(f"[v6-library] h={h:g} n_cr={n_cr:.4f} {state} done", flush=True)

    out = {"d": d}
    for state in ("am", "cr"):
        if state == "am" and reuse_am_from:
            with np.load(reuse_am_from) as previous:
                if not np.allclose(previous["d"], d):
                    raise ValueError("reused amorphous library has a different diameter grid")
                out["T_am"] = previous["T_am"].copy()
                out["phi_am"] = previous["phi_am"].copy()
            continue
        T = np.asarray(values[state][0])
        phi = np.unwrap(np.asarray(values[state][1]))
        phi -= phi[0]
        out[f"T_{state}"] = T
        out[f"phi_{state}"] = phi

    np.savez(path, **out)
    metadata = {
        "device": "Sb2S3 pillars embedded in homogeneous fused silica",
        "lambda0_nm": LAMBDA0, "n_medium": n_medium_global(),
        "period_nm": PERIOD, "height_nm": h, "n_am": N_AM, "n_cr": n_cr,
        "delta_n": n_cr - N_AM, "diameter_min_nm": D_MIN,
        "diameter_max_nm": D_MAX, "diameter_step_nm": step,
        "n_points": len(d), "nG": nG, "real_space_grid": Ngrid,
        "amplitude_convention": "t = sqrt(T) * exp(1j * phi)",
        "file": os.path.basename(path),
    }
    with open(os.path.join(LIBRARIES, f"{tag}.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    if verbose:
        for state in ("am", "cr"):
            T, phi = out[f"T_{state}"], out[f"phi_{state}"]
            print(f"[v6-library] {state}: N={len(d)}, span={np.ptp(phi):.4f}, "
                  f"T>=0.5={int(np.sum(T >= 0.5))}, "
                  f"T>=0.8={int(np.sum(T >= 0.8))}", flush=True)
        print(f"[v6-library] saved {path}", flush=True)
    return path


def n_medium_global():
    return N_MEDIUM


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--height", type=float, default=1250.0)
    parser.add_argument("--n-cr", type=float, default=N_CR)
    parser.add_argument("--step", type=float, default=10.0)
    parser.add_argument("--nG", type=int, default=65)
    parser.add_argument("--grid", type=int, default=384)
    parser.add_argument("--tag")
    args = parser.parse_args()
    build_library(h=args.height, n_cr=args.n_cr, step=args.step,
                  nG=args.nG, Ngrid=args.grid, tag=args.tag)
