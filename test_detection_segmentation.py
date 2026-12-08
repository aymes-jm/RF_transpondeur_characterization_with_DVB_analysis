#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_detection_segmentation.py
==============================

Banc de test de la segmentation et de l'association des porteuses dans
``detect.py``.

Deux défauts historiques sont couverts :

* une même porteuse faible, dont les ondulations de bruit créent plusieurs
  maxima séparés par un creux peu profond, était découpée en autant de
  tronçons ;
* plusieurs porteuses voisines fortes, dont les flancs de roll-off se
  recouvrent dans la bande de garde, étaient fusionnées en une seule parce
  que leurs supports se touchaient.

La décision de fusion repose désormais sur la profondeur du creux **sous le
plus fort des deux pics** (critère relatif), et les supports voisins sont
découpés au minimum de la statistique pour interdire tout recouvrement.

Exécution :
    python3 test_detection_segmentation.py
"""

from __future__ import annotations

import sys
from typing import List, Sequence, Tuple

import numpy as np

import detect

FS = 40.0e6
N_FFT = 16384


# ---------------------------------------------------------------------------
# Outils synthétiques
# ---------------------------------------------------------------------------

def _statistic_from_anchors(
    size: int,
    anchors: Sequence[Tuple[int, float]],
) -> np.ndarray:
    """Statistique CFAR interpolée linéairement entre des points d'ancrage."""
    xs = [float(a[0]) for a in anchors]
    ys = [float(a[1]) for a in anchors]
    return np.interp(np.arange(size, dtype=float), xs, ys)


def _noise_floor_db(f: np.ndarray) -> np.ndarray:
    return -100.0 + 0.5 * np.sin(2.0 * np.pi * f / FS * 1.3)


def _add_carrier(
    psd_lin: np.ndarray,
    floor_lin: np.ndarray,
    f: np.ndarray,
    fc: float,
    bw: float,
    level_db: float,
    edge_half_hz: float = 0.058e6,
) -> np.ndarray:
    """Ajoute une porteuse à flancs en cosinus surélevé centrés sur ±B/2.

    Les flancs débordent légèrement au-delà de la bande occupée, ce qui
    reproduit le recouvrement des roll-off de deux porteuses voisines dans
    une garde étroite.
    """
    d = np.abs(f - fc)
    edge = bw / 2.0
    gain = np.zeros_like(f)
    gain[d <= edge - edge_half_hz] = 1.0
    transition = (d > edge - edge_half_hz) & (d < edge + edge_half_hz)
    x = (d[transition] - (edge - edge_half_hz)) / (2.0 * edge_half_hz)
    gain[transition] = 0.5 * (1.0 + np.cos(np.pi * x))
    return psd_lin + floor_lin * gain * (10.0 ** (level_db / 10.0) - 1.0)


def _detect(
    psd_lin: np.ndarray,
    f: np.ndarray,
) -> List[dict]:
    params = {"transponder": {"bandwidth_hz": FS}}
    carriers, _info = detect.detect_carriers(
        f,
        psd_lin,
        params,
        threshold_db=detect.DEFAULT_THRESHOLD_DB,
        cfar_mode="auto",
    )
    return carriers


def _merge(
    statistic: np.ndarray,
    peaks: Sequence[int],
    supports: Sequence[Tuple[int, int]],
    *,
    df: float,
) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
    return detect.merge_supports(
        np.asarray(peaks, dtype=int),
        list(supports),
        statistic,
        df=df,
        threshold_db=detect.DEFAULT_THRESHOLD_DB,
        merge_dip_db=detect.DEFAULT_MERGE_DIP_DB,
        merge_relative=detect.DEFAULT_MERGE_RELATIVE,
        merge_max_gap_ratio=detect.DEFAULT_MERGE_MAX_GAP_RATIO,
    )


# ---------------------------------------------------------------------------
# Cas unitaires de fusion
# ---------------------------------------------------------------------------

def check_split_repair() -> bool:
    """Deux maxima d'une même porteuse faible doivent être réunis."""
    print("\n=== Réparation d'une porteuse faible découpée ===")
    df = 10.0e3
    size = 300
    # Deux bosses à 2,5 et 2,4 dB, creux à 0,4 dB (peu profond sous les pics).
    statistic = _statistic_from_anchors(
        size,
        [(0, -6.0), (90, 2.5), (135, 0.4), (180, 2.4), (299, -6.0)],
    )
    peaks = [90, 180]
    supports = [(75, 110), (160, 200)]
    merged_peaks, merged_supports = _merge(
        statistic, peaks, supports, df=df
    )
    ok = (
        len(merged_peaks) == 1
        and int(merged_peaks[0]) == 90
        and merged_supports == [(75, 200)]
    )
    print(
        f"  {'OK' if ok else 'ÉCHEC'}    pics {peaks} -> "
        f"{merged_peaks.tolist()}, supports {merged_supports}"
    )
    return ok


def check_neighbour_separation() -> bool:
    """Quatre porteuses voisines aux supports qui se touchent restent 4."""
    print("\n=== Séparation de porteuses voisines aux supports recouvrants ===")
    df = 10.0e3
    size = 400
    peaks = [70, 130, 190, 250]
    heights = [15.0, 14.0, 15.0, 13.0]
    valleys = [1.8, 2.1, 1.9]
    anchors = [(0, -6.0)]
    for k, (peak, height) in enumerate(zip(peaks, heights)):
        anchors.append((peak, height))
        if k < len(valleys):
            anchors.append(((peak + peaks[k + 1]) // 2, valleys[k]))
    anchors.append((size - 1, -6.0))
    statistic = _statistic_from_anchors(size, anchors)

    # Supports volontairement recouvrants (comme avant la correction).
    supports = [(40, 140), (100, 200), (160, 260), (220, 320)]
    merged_peaks, merged_supports = _merge(
        statistic, peaks, supports, df=df
    )

    ok = len(merged_peaks) == 4
    for k, peak in enumerate(peaks):
        low, high = merged_supports[k]
        inside = low <= peak <= high
        disjoint = (
            k == 0 or merged_supports[k - 1][1] < merged_supports[k][0]
        )
        ok = ok and inside and disjoint
    # Les frontières doivent tomber sur les minima des creux.
    expected = [(40, 100), (101, 160), (161, 220), (221, 320)]
    boundaries_ok = merged_supports == expected
    ok = ok and boundaries_ok

    print(
        f"  {'OK' if ok else 'ÉCHEC'}    supports -> {merged_supports}"
    )
    if not boundaries_ok:
        print(f"         attendu : {expected}")
    return ok


def check_disjoint_stable() -> bool:
    """Des supports déjà disjoints et séparés par un creux profond ne bougent pas."""
    print("\n=== Stabilité de supports déjà disjoints ===")
    df = 10.0e3
    size = 300
    statistic = _statistic_from_anchors(
        size,
        [(0, -6.0), (80, 12.0), (150, -1.0), (220, 11.0), (299, -6.0)],
    )
    peaks = [80, 220]
    supports = [(60, 110), (190, 240)]
    merged_peaks, merged_supports = _merge(
        statistic, peaks, supports, df=df
    )
    ok = (
        list(merged_peaks) == peaks and merged_supports == supports
    )
    print(
        f"  {'OK' if ok else 'ÉCHEC'}    pics {peaks} -> "
        f"{merged_peaks.tolist()}, supports {merged_supports}"
    )
    return ok


def check_deep_notch_three_carriers() -> bool:
    """Trois porteuses séparées par un creux proche du plancher restent 3.

    Le creux reste au-dessus du seuil CFAR (donc la clause historique le
    voyait comme un plateau continu), mais il redescend à moins de
    ``2 × merge_dip_db`` du seuil : c'est un vrai intervalle entre trois
    porteuses, comme la première détection du cas réel test4.
    """
    print("\n=== Trois porteuses séparées par un creux bas ===")
    df = 10.0e3
    size = 500
    statistic = _statistic_from_anchors(
        size,
        [
            (0, -6.0),
            (90, 9.0),
            (170, 4.5),
            (250, 9.5),
            (330, 4.3),
            (410, 9.0),
            (499, -6.0),
        ],
    )
    peaks = [90, 250, 410]
    # Supports qui se recouvrent, comme les flancs de roll-off réels.
    supports = [(40, 190), (180, 350), (330, 470)]
    merged_peaks, merged_supports = _merge(
        statistic, peaks, supports, df=df
    )
    ok = len(merged_peaks) == 3
    if ok:
        for k in range(2):
            ok = ok and merged_supports[k][1] < merged_supports[k + 1][0]
    print(
        f"  {'OK' if ok else 'ÉCHEC'}    pics {peaks} -> "
        f"{merged_peaks.tolist()}, supports {merged_supports}"
    )
    return ok


def check_high_valley_stays_merged() -> bool:
    """Un plateau ondulé dont le creux reste haut au-dessus du bruit fusionne."""
    print("\n=== Plateau ondulé à creux haut : fusion conservée ===")
    df = 10.0e3
    size = 300
    statistic = _statistic_from_anchors(
        size,
        [(0, -6.0), (90, 20.0), (150, 14.0), (210, 19.0), (299, -6.0)],
    )
    peaks = [90, 210]
    supports = [(60, 160), (140, 240)]
    merged_peaks, merged_supports = _merge(
        statistic, peaks, supports, df=df
    )
    ok = len(merged_peaks) == 1 and merged_supports == [(60, 240)]
    print(
        f"  {'OK' if ok else 'ÉCHEC'}    pics {peaks} -> "
        f"{merged_peaks.tolist()}, supports {merged_supports}"
    )
    return ok


# ---------------------------------------------------------------------------
# Cas d'intégration : détection complète
# ---------------------------------------------------------------------------

def check_adjacent_carriers() -> bool:
    """Quatre porteuses voisines à fort SNR ne doivent pas être fusionnées."""
    print("\n=== Intégration : quatre porteuses voisines ===")
    f = np.fft.fftshift(np.fft.fftfreq(N_FFT, d=1.0 / FS))
    floor_db = _noise_floor_db(f)
    floor_lin = 10.0 ** (floor_db / 10.0)

    centers = (-6.0e6, -4.6e6, -3.2e6, -1.8e6)
    psd_lin = floor_lin.copy()
    for fc in centers:
        psd_lin = _add_carrier(
            psd_lin, floor_lin, f, fc, 1.2964e6, 15.0
        )

    rng = np.random.default_rng(1)
    psd_db = 10.0 * np.log10(psd_lin)
    psd_db += rng.normal(0.0, 0.30, size=f.size)
    psd_lin = 10.0 ** (psd_db / 10.0)

    carriers = _detect(psd_lin, f)
    ok = len(carriers) == len(centers)
    for expected, carrier in zip(centers, carriers):
        center_err = abs(carrier["center_freq_hz"] - expected)
        if center_err > 150.0e3:
            ok = False
    # Aucune bande occupée ne doit en recouvrir une autre.
    for k in range(len(carriers) - 1):
        if (
            carriers[k]["occupied_band_hz"][1]
            > carriers[k + 1]["occupied_band_hz"][0]
        ):
            ok = False

    print(
        f"  {'OK' if ok else 'ÉCHEC'}    {len(carriers)} détections "
        f"pour {len(centers)} porteuses"
    )
    for carrier in carriers:
        print(
            f"         Fc={carrier['center_freq_hz']/1e6:8.3f} MHz  "
            f"B={carrier['bandwidth_hz']/1e6:6.3f} MHz"
        )
    return ok


def check_wide_carrier() -> bool:
    """Une porteuse large unique ne doit pas être sur-découpée."""
    print("\n=== Intégration : porteuse large unique ===")
    f = np.fft.fftshift(np.fft.fftfreq(N_FFT, d=1.0 / FS))
    floor_db = _noise_floor_db(f)
    floor_lin = 10.0 ** (floor_db / 10.0)
    psd_lin = _add_carrier(
        psd_lin=floor_lin.copy(),
        floor_lin=floor_lin,
        f=f,
        fc=0.0,
        bw=8.0e6,
        level_db=15.0,
        edge_half_hz=0.15e6,
    )
    carriers = _detect(psd_lin, f)
    ok = len(carriers) == 1
    if ok:
        center_err = abs(carriers[0]["center_freq_hz"])
        bw_err = abs(carriers[0]["bandwidth_hz"] - 8.0e6) / 8.0e6
        ok = center_err <= 150.0e3 and bw_err <= 0.20
        print(
            f"  {'OK' if ok else 'ÉCHEC'}    Fc={carriers[0]['center_freq_hz']/1e6:8.3f} "
            f"MHz  B={carriers[0]['bandwidth_hz']/1e6:6.3f} MHz"
        )
    else:
        print(
            f"  ÉCHEC    {len(carriers)} détections pour une seule porteuse"
        )
    return ok


def main() -> int:
    checks = [
        check_split_repair,
        check_neighbour_separation,
        check_disjoint_stable,
        check_deep_notch_three_carriers,
        check_high_valley_stays_merged,
        check_adjacent_carriers,
        check_wide_carrier,
    ]
    results = [check() for check in checks]
    print()
    if all(results):
        print("RÉSULTAT : segmentation et association des porteuses conformes.")
        return 0
    print("RÉSULTAT : au moins un cas de segmentation est en échec.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
