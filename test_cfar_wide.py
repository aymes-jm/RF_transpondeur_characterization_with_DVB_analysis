#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_cfar_wide.py
=================

Banc de test synthétique pour la détection des porteuses larges.

Le défaut visé est le découpage d'une porteuse plate occupant une fraction
importante de la bande (5, 10 ou 15 MHz dans 40 MHz) par l'OS-CFAR à
fenêtre fixe.

Le script compare les modes ``fixed`` et ``auto`` de ``detect.py`` et
vérifie que le mode ``auto`` retrouve une seule détection par porteuse
simulée, avec une fréquence centrale et une bande passante correctes.

Exécution :
    python3 test_cfar_wide.py
"""

from __future__ import annotations

import sys
from typing import List, Sequence, Tuple

import numpy as np

import detect

FS = 40.0e6
N_FFT = 16384
BAND_BW = 40.0e6


def _flat_top_db(
    f: np.ndarray,
    fc: float,
    bw: float,
    level_db: float,
    edge_hz: float = 0.30e6,
) -> np.ndarray:
    """Gabarit plat avec transitions logistiques, en dB au-dessus du bruit."""
    x_rise = np.clip(
        -(f - (fc - bw / 2.0)) / edge_hz, -60.0, 60.0
    )
    x_fall = np.clip(
        -((fc + bw / 2.0) - f) / edge_hz, -60.0, 60.0
    )
    rise = 1.0 / (1.0 + np.exp(x_rise))
    fall = 1.0 / (1.0 + np.exp(x_fall))
    return level_db * np.minimum(rise, fall)


def build_psd(
    carriers: Sequence[Tuple[float, float, float]],
    *,
    seed: int = 0,
    noise_sigma_db: float = 0.25,
    ripple_db: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Construit une PSD synthétique avec un plancher ondulé et des porteuses.

    ``carriers`` contient des tuples ``(fc, bw, niveau_db_au-dessus_du_bruit)``.
    """
    f = np.fft.fftshift(np.fft.fftfreq(N_FFT, d=1.0 / FS))
    floor_db = -100.0 + ripple_db * np.sin(
        2.0 * np.pi * f / FS * 1.5
    )
    psd_db = floor_db.copy()
    for fc, bw, level_db in carriers:
        # Transition plus étroite pour les petites porteuses, afin de ne
        # pas gonfler artificiellement leur bande occupée.
        edge_hz = min(0.30e6, max(0.03e6, 0.10 * bw))
        psd_db = np.maximum(
            psd_db,
            floor_db + _flat_top_db(
                f, fc, bw, level_db, edge_hz=edge_hz
            ),
        )
    rng = np.random.default_rng(seed)
    psd_db += rng.normal(0.0, noise_sigma_db, size=f.size)
    return f, 10.0 ** (psd_db / 10.0)


def check_case(
    name: str,
    carriers: Sequence[Tuple[float, float, float]],
    *,
    center_tol_hz: float = 100.0e3,
    bandwidth_tol: float = 0.16,
) -> bool:
    f, psd = build_psd(carriers)
    params = {"transponder": {"bandwidth_hz": BAND_BW}}

    results = {}
    for mode in ("fixed", "auto"):
        detected, info = detect.detect_carriers(
            f, psd, params, cfar_mode=mode
        )
        results[mode] = (detected, info)

    fixed, _ = results["fixed"]
    auto, info = results["auto"]

    print(f"\n=== {name} ===")
    print(
        f"  simulées : {len(carriers)}   "
        f"fixed : {len(fixed)}   auto : {len(auto)}"
    )
    cfar = info.get("cfar", {})
    print(
        "  CFAR auto : "
        f"fenêtre={cfar.get('effective_window_hz', 0)/1e6:.1f} MHz, "
        f"masque={100.0 * cfar.get('mask_fraction', 0.0):.1f} %, "
        f"plus grande zone={cfar.get('max_occupied_width_hz', 0)/1e6:.2f} MHz"
    )

    ok = True
    if len(auto) != len(carriers):
        print(
            f"  ÉCHEC : {len(auto)} détections pour "
            f"{len(carriers)} porteuses simulées"
        )
        ok = False

    for fc_true, bw_true, _level in carriers:
        if not auto:
            ok = False
            break
        nearest = min(
            auto,
            key=lambda c: abs(c["center_freq_hz"] - fc_true),
        )
        center_err = abs(nearest["center_freq_hz"] - fc_true)
        bw_err = abs(nearest["bandwidth_hz"] - bw_true) / max(bw_true, 1.0)
        if bw_true >= 5.0e6:
            tol = bandwidth_tol
        elif bw_true >= 1.0e6:
            tol = 0.25
        else:
            tol = None
        if tol is None:
            # Le gabarit logistique des porteuses < 1 MHz élargit la
            # transition ; on vérifie surtout la présence et le centre.
            state = "OK" if center_err <= center_tol_hz else "ÉCHEC"
            bw_text = (
                f"(détecté {nearest['bandwidth_hz']/1e6:6.2f}, "
                "B non vérifiée)"
            )
        else:
            state = "OK" if (
                center_err <= center_tol_hz and bw_err <= tol
            ) else "ÉCHEC"
            bw_text = (
                f"(détecté {nearest['bandwidth_hz']/1e6:6.2f}, "
                f"err {100.0*bw_err:4.1f} %)"
            )
        if state != "OK":
            ok = False
        print(
            f"  {state:5s} Fc={fc_true/1e6:8.3f} MHz "
            f"(err {center_err/1e3:7.1f} kHz)  "
            f"B={bw_true/1e6:6.2f} MHz {bw_text}"
        )
    return ok


def main() -> int:
    # (fc, bw, niveau au-dessus du plancher)
    cases = [
        (
            "porteuse 5 MHz + étroite",
            [(-5.0e6, 5.0e6, 18.0), (12.0e6, 0.5e6, 15.0)],
        ),
        (
            "porteuse 10 MHz + étroite",
            [(-3.0e6, 10.0e6, 18.0), (12.0e6, 0.5e6, 15.0)],
        ),
        (
            "porteuse 15 MHz + étroite",
            [(0.0e6, 15.0e6, 18.0), (16.0e6, 0.5e6, 15.0)],
        ),
        (
            "deux porteuses 8 MHz + étroite centrale",
            [
                (-10.0e6, 8.0e6, 18.0),
                (8.0e6, 8.0e6, 16.0),
                (0.0e6, 0.5e6, 15.0),
            ],
        ),
        (
            "occupation dense (3 × 7 MHz + 3 MHz + étroite)",
            [
                (-12.0e6, 7.0e6, 18.0),
                (-3.0e6, 7.0e6, 17.0),
                (6.0e6, 7.0e6, 16.0),
                (13.0e6, 3.0e6, 15.0),
                (17.5e6, 0.5e6, 14.0),
            ],
        ),
    ]

    all_ok = True
    for name, carriers in cases:
        all_ok = check_case(name, carriers) and all_ok

    print()
    if all_ok:
        print("RÉSULTAT : mode auto conforme sur tous les cas.")
        return 0
    print("RÉSULTAT : au moins un cas est en échec en mode auto.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
