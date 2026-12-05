"""Build a 1310-nm Sb2S3 pillar library in the same format as the V6 1550-nm one.

Same fused-silica background, 900 nm period, 1250 nm height, diameter grid
100-860 nm step 10 nm, nG=65, grid 384. Used for the dual-wavelength
shared-geometry experiment. Dispersion of Sb2S3 is neglected (refractive
indices fixed at the V6 values), which is stated as an assumption in the
manuscript.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, os.path.join(ROOT, "src"))
from unit_cell_v6 import simulate_cell, N_AM, N_CR

WAVELENGTH_NM = 1310.0
HEIGHT_NM = 1250.0
D_MIN, D_MAX, STEP = 100.0, 860.0, 10.0
NG, NGRID = 65, 384
OUTDIR = os.path.join(ROOT, "results", "v6", "libraries")
os.makedirs(OUTDIR, exist_ok=True)
TAG = f"h{int(HEIGHT_NM)}_w{int(WAVELENGTH_NM)}_ncr{N_CR:.4f}_step{STEP:g}_nG{NG}_grid{NGRID}"
PATH = os.path.join(OUTDIR, TAG + ".npz")


def main():
    d = np.arange(D_MIN, D_MAX + 1e-6, STEP, dtype=np.float64)
    out = {"d": d}
    for state, n in (("am", N_AM), ("cr", N_CR)):
        partial = PATH + f".{state}.partial.npz"
        Ts, phis = [], []
        if os.path.exists(partial):
            with np.load(partial) as saved:
                Ts = saved["T"].tolist()
                phis = saved["phi"].tolist()
        t0 = time.time()
        for diameter in d[len(Ts):]:
            T, phi = simulate_cell(diameter, n, h=HEIGHT_NM, wavelength=WAVELENGTH_NM,
                                   nG=NG, Ngrid=NGRID)
            Ts.append(T)
            phis.append(phi)
            if len(Ts) % 10 == 0:
                np.savez(partial, d=d[:len(Ts)], T=np.asarray(Ts),
                         phi=np.asarray(phis))
                print(f"[{state}] {len(Ts)}/{len(d)} "
                      f"({(time.time()-t0)/len(Ts):.1f}s/cell)", flush=True)
        np.savez(partial, d=d, T=np.asarray(Ts), phi=np.asarray(phis))
        T = np.asarray(Ts)
        phi = np.unwrap(np.asarray(phis))
        phi -= phi[0]
        out[f"T_{state}"] = T
        out[f"phi_{state}"] = phi
        os.remove(partial)
        print(f"[{state}] done: span={np.ptp(phi):.4f} rad, "
              f"T>=0.8: {int(np.sum(T >= 0.8))}/{len(d)}", flush=True)
    np.savez(PATH, **out)
    meta = {
        "device": "Sb2S3 pillars in fused silica (V6 geometry)",
        "lambda0_nm": WAVELENGTH_NM, "n_am": N_AM, "n_cr": N_CR,
        "dispersion_assumption": "refractive indices fixed at V6 values",
        "height_nm": HEIGHT_NM, "period_nm": 900.0, "nG": NG, "grid": NGRID,
        "diameter_min_nm": D_MIN, "diameter_max_nm": D_MAX,
        "diameter_step_nm": STEP, "n_points": len(d),
        "amplitude_convention": "t = sqrt(T) * exp(1j * phi)",
    }
    with open(os.path.join(OUTDIR, TAG + ".json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print("saved", PATH, flush=True)


if __name__ == "__main__":
    main()
