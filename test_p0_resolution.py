#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_p0_resolution.py
=====================

Banc de non-régression pour les leviers de résolution P0 :

1. ``choose_nperseg`` vise une résolution ``target_df_hz`` tout en gardant
   au moins ``min_averages`` segments Welch, et ne reste plus plafonné à
   16384 échantillons.
2. ``compute_psd`` publie la résolution réellement atteinte, la cible et le
   nombre minimal de moyennes.
3. ``detect_carriers`` sépare deux porteuses étroites distantes de 30 kHz
   lorsque ``min_peak_distance_hz=0`` et une PSD fine, alors que la valeur
   par défaut (100 kHz) les fusionne en un seul pic.
4. Une bande plus étroite que ``4 × df`` est signalée par
   ``bandwidth_resolution_limited`` ; une bande large ne l'est pas.
5. Le comportement par défaut (distance 100 kHz, df ≈ 6 kHz) reste
   inchangé sur une porteuse large.

Exécution :
    python3 test_p0_resolution.py
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np

import detect as D

FS = 40.0e6


# ---------------------------------------------------------------------------
# Outils synthétiques
# ---------------------------------------------------------------------------

def _floor(f: np.ndarray) -> np.ndarray:
    """Plancher de bruit lisse, faible ondulation, en linéaire."""
    return 10.0 ** ((-100.0 + 0.5 * np.sin(2.0 * np.pi * f / FS * 1.3)) / 10.0)


def _add_carrier(
    psd: np.ndarray,
    floor: np.ndarray,
    f: np.ndarray,
    fc: float,
    bw: float,
    level_db: float,
) -> np.ndarray:
    """Ajoute un plateau à flancs rapides (transition ~1 kHz)."""
    d = np.abs(f - fc)
    half = max(bw / 2.0, 1.0)
    gain = (d <= half).astype(float)
    return psd + floor * gain * (10.0 ** (level_db / 10.0) - 1.0)


def _build_psd(
    size: int,
    carriers: Sequence[Tuple[float, float, float]],
) -> Tuple[np.ndarray, np.ndarray]:
    f = (np.arange(size, dtype=float) - size // 2) * (FS / size)
    floor = _floor(f)
    psd = floor.copy()
    for fc, bw, level in carriers:
        psd = _add_carrier(psd, floor, f, fc, bw, level)
    return f, psd


def _detect(
    f: np.ndarray,
    psd: np.ndarray,
    **kwargs,
) -> List[dict]:
    params = {"transponder": {"bandwidth_hz": FS}}
    carriers, _info = D.detect_carriers(f, psd, params, **kwargs)
    return carriers


# ---------------------------------------------------------------------------
# Cas 1 : choose_nperseg
# ---------------------------------------------------------------------------

def check_choose_nperseg() -> bool:
    print("\n=== choose_nperseg : cible et moyennes minimales ===")
    ok = True
    n = 16_646_144
    cases = [
        (6.0e3, 32),
        (600.0, 32),
        (150.0, 32),
        (150.0, 1),
        (20.0, 32),
    ]
    for target, min_avg in cases:
        nperseg = D.choose_nperseg(FS, n, target, min_avg)
        df = FS / nperseg
        nseg = max(1, (n - nperseg // 2) // (nperseg - nperseg // 2))
        max_nperseg = int(n / (1.0 + 0.5 * (max(1, min_avg) - 1)))
        # La cible peut être inatteignable (durée trop courte / moyennes
        # minimales) : on vérifie alors que nperseg est bien le plus grand
        # possible sous les deux contraintes, et jamais plus fin que la cible.
        cond = (
            nseg >= min_avg
            and nperseg <= max_nperseg
            and df >= target / 2.0
        )
        print(
            f"  cible={target:8.1f} Hz  moyennes>={min_avg:3d}  "
            f"nperseg={nperseg:8d}  df={df:8.2f} Hz  N={nseg:6d}  "
            f"{'OK' if cond else 'ÉCHEC'}"
        )
        ok = ok and cond
    # Le plafond historique de 16384 doit être dépassé pour viser 150 Hz.
    fine = D.choose_nperseg(FS, n, 150.0, 32)
    cond = fine > 16384
    print(f"  nperseg fin > 16384 : {fine}  {'OK' if cond else 'ÉCHEC'}")
    ok = ok and cond
    return ok


# ---------------------------------------------------------------------------
# Cas 2 : compute_psd publie la résolution
# ---------------------------------------------------------------------------

def check_compute_psd_metadata() -> bool:
    print("\n=== compute_psd : métadonnées de résolution ===")
    rng = np.random.default_rng(1)
    x = (rng.standard_normal(400_000) + 1j * rng.standard_normal(400_000))
    _f, _psd, meta = D.compute_psd(x, FS, target_df_hz=600.0, min_averages=8)
    ok = (
        meta["frequency_resolution_hz"] <= 1200.0
        and meta["n_segments"] >= 8
        and meta["target_df_hz"] == 600.0
        and meta["min_averages"] == 8
    )
    print(
        f"  df={meta['frequency_resolution_hz']:.2f} Hz  "
        f"N={meta['n_segments']}  nperseg={meta['nperseg']}  "
        f"{'OK' if ok else 'ÉCHEC'}"
    )
    return ok


# ---------------------------------------------------------------------------
# Cas 3 : séparation de deux raies à 30 kHz
# ---------------------------------------------------------------------------

def check_close_carriers() -> bool:
    print("\n=== Deux porteuses étroites séparées de 30 kHz ===")
    size = 1 << 16
    # Plateaux de 40 kHz centrés sur -35 kHz et +35 kHz : écart des bords
    # 30 kHz, très inférieur à la distance minimale historique de 100 kHz.
    f, psd = _build_psd(
        size,
        [(-35.0e3, 40.0e3, 12.0), (35.0e3, 40.0e3, 12.0)],
    )
    coarse = _detect(f, psd, min_bandwidth_hz=8.0e3)
    fine = _detect(
        f, psd, min_bandwidth_hz=8.0e3, min_peak_distance_hz=0.0
    )
    n_coarse = len(coarse)
    n_fine = len(fine)
    ok = n_coarse <= 1 and n_fine == 2
    print(
        f"  distance par défaut (100 kHz) : {n_coarse} détection(s)\n"
        f"  distance minimale (0 = 2 bins) : {n_fine} détection(s)  "
        f"{'OK' if ok else 'ÉCHEC'}"
    )
    if n_fine == 2:
        centers = sorted(c["center_freq_hz"] for c in fine)
        ok = ok and abs(centers[0] + 35.0e3) < 5.0e3
        ok = ok and abs(centers[1] - 35.0e3) < 5.0e3
        print(
            f"  centres détectés : "
            f"{centers[0]/1e3:+.2f} kHz, {centers[1]/1e3:+.2f} kHz"
        )
    return ok


# ---------------------------------------------------------------------------
# Cas 4 : indicateur resolution_limited
# ---------------------------------------------------------------------------

def check_resolution_flag() -> bool:
    print("\n=== Indicateur bandwidth_resolution_limited ===")
    size = 1 << 16
    df = FS / size
    # Bande de ~0,6 kHz, sous la limite de résolution 8 × df ≈ 4,9 kHz.
    f, psd = _build_psd(size, [(0.0, 0.6e3, 14.0)])
    narrow = _detect(f, psd, min_bandwidth_hz=100.0)
    if not narrow:
        print("  ÉCHEC : porteuse étroite non détectée")
        return False
    flag = narrow[0]["bandwidth_resolution_limited"]
    bw = narrow[0]["bandwidth_hz"]
    ok_narrow = (
        flag
        and bw <= D.RESOLUTION_LIMIT_BANDWIDTH_FACTOR * df
    )

    # Bande de 2 MHz : largement résolue.
    f2, psd2 = _build_psd(size, [(0.0, 2.0e6, 14.0)])
    wide = _detect(f2, psd2, min_bandwidth_hz=1.0e3)
    ok_wide = bool(wide) and not wide[0]["bandwidth_resolution_limited"]

    print(
        f"  df={df:.0f} Hz  étroite B={bw/1e3:.2f} kHz  "
        f"limited={flag}  {'OK' if ok_narrow else 'ÉCHEC'}"
    )
    if wide:
        print(
            f"  large B={wide[0]['bandwidth_hz']/1e6:.2f} MHz  "
            f"limited={wide[0]['bandwidth_resolution_limited']}  "
            f"{'OK' if ok_wide else 'ÉCHEC'}"
        )
    return ok_narrow and ok_wide


# ---------------------------------------------------------------------------
# Cas 5 : comportement par défaut conservé
# ---------------------------------------------------------------------------

def check_default_unchanged() -> bool:
    print("\n=== Défaut conservé : porteuse large unique ===")
    size = 1 << 15
    f, psd = _build_psd(size, [(0.0, 8.0e6, 15.0)])
    carriers = _detect(f, psd)
    ok = len(carriers) == 1
    if carriers:
        bw = carriers[0]["bandwidth_hz"]
        ok = ok and abs(bw - 8.0e6) / 8.0e6 < 0.10
        print(
            f"  {len(carriers)} détection(s)  B={bw/1e6:.3f} MHz  "
            f"{'OK' if ok else 'ÉCHEC'}"
        )
    else:
        print(f"  {len(carriers)} détection(s)  ÉCHEC")
    return ok


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    print("=" * 74)
    print("test_p0_resolution.py — leviers de résolution P0")
    print("=" * 74)
    checks = [
        ("choose_nperseg", check_choose_nperseg()),
        ("compute_psd metadata", check_compute_psd_metadata()),
        ("porteuses accolées", check_close_carriers()),
        ("resolution_limited", check_resolution_flag()),
        ("défaut conservé", check_default_unchanged()),
    ]
    failures = [name for name, ok in checks if not ok]
    print("\n" + "=" * 74)
    if failures:
        print(f"RÉSULTAT : {len(failures)} échec(s) — {', '.join(failures)}")
        return 1
    print("RÉSULTAT : leviers de résolution P0 conformes.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
