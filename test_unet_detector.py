#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tests de l'option de détection U-Net 1D.

Le test est **conditionnel** : si PyTorch ou le dépôt ``RF_ML_detection``
n'est pas disponible dans l'environnement courant, il s'arrête avec un
message ``SKIP`` et un code retour 0.  Cela permet à la suite CFAR de
continuer à tourner dans l'environnement minimal du projet.

Pour exécuter réellement l'inférence, utiliser l'environnement du dépôt
U-Net avec ``PYTHONPATH`` pointant vers les dépendances du projet ::

    PYTHONPATH=$PWD/.venv/lib/python3.14/site-packages \\
    ../RF_ML_detection/.venv/bin/python test_unet_detector.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

import unet_detector


ROOT = Path(__file__).resolve().parent


def _skip(reason: str) -> bool:
    print(f"  SKIP    {reason}")
    return True


def check_refine_intervals() -> bool:
    """Vérifie l'affinage des fronts PSD sur un plateau synthétique."""

    print("\n=== Affinage des fronts PSD ===")
    freq = np.linspace(-1.0e6, 1.0e6, 401)
    psd = np.full(freq.size, -10.0)
    psd[(freq > -300.0e3) & (freq < 300.0e3)] = 20.0
    raw = np.asarray([[-400.0e3, 400.0e3]])
    refined = unet_detector.refine_intervals_with_psd(freq, psd, raw)
    ok = (
        refined.shape == (1, 2)
        and refined[0, 0] > raw[0, 0]
        and refined[0, 1] < raw[0, 1]
        and abs(refined[0, 0] + 300.0e3) < 10.0e3
        and abs(refined[0, 1] - 300.0e3) < 10.0e3
    )
    print(
        f"  {'OK' if ok else 'ÉCHEC'}    brut={raw[0]} "
        f"affiné={refined[0] if refined.size else '∅'}"
    )
    return ok


def check_simulated_sample(repo: Path, checkpoint: Path) -> bool:
    """Compare le U-Net à la vérité terrain d'une vue simulée."""

    print("\n=== Évaluation sur une vue simulée ===")
    sample = repo / "data" / "simulated_2500" / "spectra" / "sample_000000.npz"
    if not sample.is_file():
        return _skip(f"vue absente : {sample}")
    with np.load(sample) as data:
        freq = np.asarray(data["freq_hz"], dtype=np.float64)
        psd_db = np.asarray(data["psd_db"], dtype=np.float64)
        truth = np.asarray(data["intervals_hz"], dtype=np.float64)
        bandwidth = float(
            data["transponder_end_hz"] - data["transponder_start_hz"]
        )

    payload, _, intervals = unet_detector.detect_unet_psd(
        freq,
        psd_db,
        {
            "sample_rate_hz": 80.0e6,
            "transponder": {"bandwidth_hz": bandwidth},
            "f0_hz": 0.0,
        },
        bandwidth_hz=bandwidth,
        checkpoint=str(checkpoint),
        device="cpu",
        # Évaluation du réseau seul : on conserve les intervalles de faible
        # SNR pour les comparer à la vérité terrain.
        min_snr_db=-1.0e9,
    )

    matched = 0
    for true_interval in truth:
        for predicted in intervals:
            intersection = max(
                0.0,
                float(
                    min(true_interval[1], predicted[1])
                    - max(true_interval[0], predicted[0])
                ),
            )
            union = float(
                max(true_interval[1], predicted[1])
                - min(true_interval[0], predicted[0])
            )
            if union > 0.0 and intersection / union >= 0.5:
                matched += 1
                break

    ok = (
        payload.get("detector") == "unet1d"
        and int(payload.get("n_carriers", 0)) == len(intervals)
        and len(truth) > 0
        and matched >= int(0.8 * len(truth))
        and np.all(intervals[:, 0] >= -0.5 * bandwidth - 1.0)
        and np.all(intervals[:, 1] <= 0.5 * bandwidth + 1.0)
    )
    print(
        f"  {'OK' if ok else 'ÉCHEC'}    vérité={len(truth)} "
        f"prédit={len(intervals)} IoU≥0.5={matched}"
    )
    return ok


def check_cuda(repo: Path, checkpoint: Path) -> bool:
    """Vérifie que l'inférence U-Net utilise réellement le GPU."""

    print("\n=== Inférence GPU CUDA ===")
    try:
        import torch
    except Exception as exc:
        return _skip(f"torch indisponible : {exc}")
    if not torch.cuda.is_available():
        return _skip("CUDA indisponible")

    sample = repo / "data" / "simulated_2500" / "spectra" / "sample_000000.npz"
    if not sample.is_file():
        return _skip(f"vue absente : {sample}")
    with np.load(sample) as data:
        freq = np.asarray(data["freq_hz"], dtype=np.float64)
        psd_db = np.asarray(data["psd_db"], dtype=np.float64)
        bandwidth = float(
            data["transponder_end_hz"] - data["transponder_start_hz"]
        )

    payload, _, intervals = unet_detector.detect_unet_psd(
        freq,
        psd_db,
        {
            "sample_rate_hz": 80.0e6,
            "transponder": {"bandwidth_hz": bandwidth},
            "f0_hz": 0.0,
        },
        bandwidth_hz=bandwidth,
        checkpoint=str(checkpoint),
        device="cuda",
        min_snr_db=-1.0e9,
    )
    device_name = str(payload.get("unet", {}).get("device", ""))
    ok = device_name.startswith("cuda") and len(intervals) > 0
    print(
        f"  {'OK' if ok else 'ÉCHEC'}    device={device_name} "
        f"gpu={torch.cuda.get_device_name(0)} "
        f"intervalles={len(intervals)}"
    )
    return ok


def check_real_capture(checkpoint: Path) -> bool:
    """Vérifie la compatibilité aval sur la capture 32APSK réelle."""

    print("\n=== Capture réelle 32APSK 11/15 ===")
    signal = ROOT / "real_signals" / (
        "capture_32APSK_11_15_no_pilot_20261211_180320.iq"
    )
    descriptor = ROOT / "real_signals" / (
        "capture_32APSK_11_15_no_pilot_20261211_180320.iq.json"
    )
    if not signal.is_file() or not descriptor.is_file():
        return _skip("capture réelle absente")

    try:
        import detect
    except Exception as exc:
        return _skip(f"detect.py indisponible : {exc}")

    x, params = detect.load_signal(str(signal), str(descriptor))
    payload, _, _, _ = unet_detector.detect_unet_payload(
        x,
        params,
        checkpoint=str(checkpoint),
        device="cpu",
        signal_path=str(signal),
        params_path=str(descriptor),
        refine_edges=True,
    )
    carriers = payload.get("carriers", [])
    ok = len(carriers) == 1
    if ok:
        carrier = carriers[0]
        bandwidth = float(carrier.get("bandwidth_hz", 0.0))
        noise_db = float(carrier.get("noise_psd_db", 0.0))
        raw_band = carrier.get("unet_raw_occupied_band_hz")
        ok = (
            carrier.get("support_refinement") == "psd_edge"
            and 1.05e6 <= bandwidth <= 1.25e6
            and noise_db < -50.0
            and raw_band is not None
            and float(raw_band[1] - raw_band[0]) >= bandwidth
        )
        print(
            f"  {'OK' if ok else 'ÉCHEC'}    n={len(carriers)} "
            f"B={bandwidth/1e6:.4f} MHz brut={float(raw_band[1]-raw_band[0])/1e6:.4f} "
            f"plancher={noise_db:.2f} dB"
        )
    else:
        print(f"  ÉCHEC    {len(carriers)} porteuse(s) au lieu de 1")
    return ok


def main() -> int:
    print("=" * 74)
    print("test_unet_detector.py — détection U-Net 1D (optionnelle)")
    print("=" * 74)

    checks: list[tuple[str, bool]] = []
    checks.append(("affinage PSD", check_refine_intervals()))

    try:
        repo = unet_detector.resolve_unet_repo(None)
    except Exception as exc:
        print(f"\n=== Dépôt U-Net ===\n  SKIP    {exc}")
        checks.append(("dépôt U-Net", True))
        failures = [name for name, ok in checks if not ok]
        return 0 if not failures else 1

    print(f"\n=== Dépôt U-Net ===\n  OK      {repo}")
    checks.append(("dépôt U-Net", True))

    try:
        unet_detector.load_unet_modules(repo)
    except Exception as exc:
        print(f"\n=== PyTorch ===\n  SKIP    {exc}")
        checks.append(("PyTorch", True))
        failures = [name for name, ok in checks if not ok]
        return 0 if not failures else 1

    try:
        checkpoint = unet_detector.resolve_checkpoint(repo, None)
    except Exception as exc:
        print(f"\n=== Checkpoint ===\n  SKIP    {exc}")
        checks.append(("checkpoint", True))
        failures = [name for name, ok in checks if not ok]
        return 0 if not failures else 1

    print(f"\n=== Checkpoint ===\n  OK      {checkpoint}")
    checks.append(("checkpoint", True))

    checks.append(
        ("vue simulée", check_simulated_sample(repo, checkpoint))
    )
    checks.append(("GPU CUDA", check_cuda(repo, checkpoint)))
    checks.append(("capture réelle", check_real_capture(checkpoint)))

    failures = [name for name, ok in checks if not ok]
    print("\n" + "=" * 74)
    if failures:
        print(f"RÉSULTAT : {len(failures)} échec(s) — {', '.join(failures)}")
        return 1
    print("RÉSULTAT : intégration U-Net conforme.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
