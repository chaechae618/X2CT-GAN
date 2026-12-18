"""Evaluation helpers for CT reconstruction, added in the 2026 write-up.

The notebooks compute PSNR, MAE and a simplified global SSIM, but every
dataset in them (train, validation and test) is built from the same single
patient. The scores they print are therefore training fit.

This module provides what a real evaluation needs:
  patient_split   train / val / test split by patient, never by slice
  mae, psnr       on volumes scaled to [0, 1]
  ssim3d          local 3D SSIM with a Gaussian window (not one global value)
  mean_baseline   the average training CT, the bar any model must clear

Run `python eval/volume_metrics.py` for a self-check on synthetic volumes
(numpy and scipy only).
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter


def patient_split(patient_ids, val=0.1, test=0.1, seed=0):
    ids = sorted(set(patient_ids))
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    n_test, n_val = round(len(ids) * test), round(len(ids) * val)
    return ids[n_test + n_val:], ids[n_test:n_test + n_val], ids[:n_test]


def mae(pred, target):
    return float(np.mean(np.abs(pred - target)))


def psnr(pred, target, data_range=1.0):
    mse = float(np.mean((pred - target) ** 2))
    return float("inf") if mse == 0 else 10 * np.log10(data_range ** 2 / mse)


def ssim3d(pred, target, data_range=1.0, sigma=1.5):
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    mu_x, mu_y = gaussian_filter(pred, sigma), gaussian_filter(target, sigma)
    sxx = gaussian_filter(pred * pred, sigma) - mu_x ** 2
    syy = gaussian_filter(target * target, sigma) - mu_y ** 2
    sxy = gaussian_filter(pred * target, sigma) - mu_x * mu_y
    s = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sxx + syy + c2))
    return float(s.mean())


def mean_baseline(train_volumes):
    return np.mean(np.stack(train_volumes), axis=0)


def report(pred, target):
    return {"MAE": mae(pred, target), "PSNR": psnr(pred, target), "SSIM": ssim3d(pred, target)}


def _synthetic_patient(rng, n=48):
    """A smooth body-like volume: an ellipsoid with a few random inner blobs."""
    z, y, x = np.mgrid[:n, :n, :n] / n - 0.5
    vol = (x ** 2 / 0.16 + y ** 2 / 0.09 + z ** 2 / 0.2 < 1).astype(float) * 0.3
    for _ in range(4):
        c = rng.uniform(-0.2, 0.2, 3)
        r = rng.uniform(0.05, 0.12)
        vol += 0.5 * (((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2) < r ** 2)
    return np.clip(gaussian_filter(vol, 1.0), 0, 1)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    patients = {f"P{i:03d}": _synthetic_patient(rng) for i in range(20)}
    train, val, test = patient_split(patients, seed=0)
    print(f"split by patient: {len(train)} train, {len(val)} val, {len(test)} test")
    base = mean_baseline([patients[p] for p in train])
    t = patients[test[0]]
    rows = {
        "scored on its own training volume": t,
        "held-out, small reconstruction noise": np.clip(t + rng.normal(0, 0.03, t.shape), 0, 1),
        "held-out, mean-of-training baseline": base,
    }
    for name, pred in rows.items():
        r = report(pred, t)
        print(f"{name:<40} MAE {r['MAE']:.4f}  PSNR {r['PSNR']:6.2f} dB  SSIM {r['SSIM']:.3f}")
