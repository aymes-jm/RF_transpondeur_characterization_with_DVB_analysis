#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
detect.py
=========

Détection des porteuses présentes dans un signal de transpondeur satellite.

Le script :

  1. lit le signal I/Q entrelacé décrit par le descripteur : ``int16_le``
     (entiers signés 16 bits) ou ``float32_le`` (flottants 32 bits),
     toujours little-endian ;
  2. lit le descripteur d'acquisition ``acquisition.json`` (``F0``, ``Fs``,
     nom du fichier I/Q et format) ou, à défaut, ``signal_params.json``.
     ``F0`` sert à exprimer les fréquences en RF absolu ; ``Fs``
     dimensionne la PSD et la bande d'analyse ;
  3. reconstruit une densité spectrale de puissance (PSD) moyennée par la
     méthode de Welch ;
  4. estime le plancher de bruit avec une méthode CFAR à statistique
     d'ordre (OS-CFAR) : filtre glissant de percentile, puis raffinement
     du plancher par interpolation dans les zones occupées par les
     porteuses ;
  5. détecte les maxima du rapport signal/bruit spectral, délimite le
     support fréquentiel de chaque porteuse et estime sa fréquence
     centrale, sa bande passante occupée et son SNR ;
  6. affiche le spectre avec les porteuses identifiées ;
  7. enregistre les caractéristiques dans ``carriers.json``.

En mode ``--detector unet``, les étapes 4 et 5 sont remplacées par
l'inférence du U-Net 1D du dépôt ``RF_ML_detection``, suivie d'un
affinage optionnel des fronts sur la PSD.

Exemple
-------
    python3 detect.py
    python3 detect.py --signal signal.bin --descriptor acquisition.json
    python3 detect.py --no-show --threshold-db 1.0
    python3 detect.py --detector unet \\
        --unet-checkpoint ../RF_ML_detection/runs/unet_2500/best.pt

Le mode ``--detector unet`` est optionnel : il réutilise le U-Net 1D du
dépôt ``RF_ML_detection`` (PyTorch requis) et produit le même
``carriers.json`` que le détecteur CFAR.

Le module peut aussi être importé :

    from detect import load_signal, compute_psd, detect_carriers
    x, params = load_signal("signal.bin", "acquisition.json")
    f, psd, meta = compute_psd(x, params["sample_rate_hz"])
    carriers, info = detect_carriers(f, psd, params)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import (
    binary_closing,
    binary_dilation,
    gaussian_filter1d,
    percentile_filter,
)
from scipy.signal import find_peaks, welch

from acquisition import (
    DEFAULT_DESCRIPTOR,
    DEFAULT_FULL_SCALE,
    DEFAULT_SIGNAL_FILE,
    enforce_declared_samples,
    load_acquisition,
    normalize_format,
    read_iq_file,
)

# ---------------------------------------------------------------------------
# Constantes et valeurs par défaut
# ---------------------------------------------------------------------------

VERSION = "1.0"

DEFAULT_SIGNAL = "signal.bin"
DEFAULT_PARAMS = "signal_params.json"
DEFAULT_OUTPUT = "carriers.json"
DEFAULT_PLOT = "detection.png"

# Résolution fréquentielle visée pour la PSD de Welch.
TARGET_DF_HZ = 6.0e3
# Nombre minimal de segments Welch (moyennes) pour stabiliser le plancher.
# La résolution peut être affinée au-delà de la valeur par défaut, mais le
# nombre de moyennes ne descend pas sous cette borne (recouvrement 50 %).
DEFAULT_PSD_MIN_AVERAGES = 32
# Distance minimale entre deux pics, en Hz.  Une valeur <= 0 laisse la
# séparation descendre jusqu'à la limite de résolution (2 bins).
DEFAULT_MIN_PEAK_DISTANCE_HZ = 0.1e6
# Une bande plus étroite que ce facteur × df est déclarée non résolue.
# Une fenêtre de Hann étale un delta sur ~4 bins (lobe principal) ; on prend
# deux lobes principaux comme marge pour ne pas présenter comme « mesurée »
# une largeur qui n'est que la réponse de la fenêtre.
RESOLUTION_LIMIT_BANDWIDTH_FACTOR = 8.0

# Paramètres du CFAR.
DEFAULT_CFAR_PERCENTILE = 20.0       # percentile du filtre OS-CFAR
DEFAULT_CFAR_WINDOW_HZ = 8.0e6       # fenêtre de référence glissante
DEFAULT_CFAR_MODE = "auto"           # "auto" (masqué) ou "fixed"
DEFAULT_COARSE_THRESHOLD_DB = 4.0    # seuil de la passe d'occupation
DEFAULT_COARSE_PERCENTILE = 10.0     # percentile de la passe grossière
DEFAULT_COARSE_WINDOW_FRACTION = 0.50
DEFAULT_MAX_WINDOW_FRACTION = 0.75
DEFAULT_MASK_CLOSING_HZ = 0.50e6     # fermeture des trous dans une porteuse
DEFAULT_MASK_GUARD_HZ = 0.25e6       # garde autour du masque d'occupation
DEFAULT_MERGE_DIP_DB = 3.0           # fusion si creux ≤ 3 dB sous le plus fort pic
DEFAULT_MERGE_RELATIVE = 0.40        # ou creux > 40 % du plus petit pic...
DEFAULT_MERGE_MAX_GAP_RATIO = 0.30   # ... et creux < 30 % de la largeur min
# La clause de continuité (« plateau très au-dessus du bruit ») n'est
# appliquée que si le creux reste au moins ce facteur × merge_dip_db
# au-dessus du seuil.  Un creux qui redescend près du plancher sépare deux
# porteuses réelles, même s'il reste au-dessus du seuil CFAR.
MERGE_SECONDARY_VALLEY_FACTOR = 2.0
DEFAULT_MERGE_MAX_HOLE_HZ = 1.5e6    # trou sous le seuil franchissable dans un plateau
# Radiomètre multi-échelles (porteuses très larges et/ou faibles SNR).
DEFAULT_RADIOMETER_SIGMA = 8.0
DEFAULT_RADIOMETER_MIN_SNR_DB = 0.0
DEFAULT_RADIOMETER_MAX_BW_FRACTION = 0.90
DEFAULT_RADIOMETER_BW_STEPS = 48
DEFAULT_RADIOMETER_QUANTILE = 0.10
DEFAULT_RADIOMETER_POLY_DEGREE = 2
DEFAULT_PSD_SEGMENTS = 100
DEFAULT_THRESHOLD_DB = 1.0           # seuil CFAR (au-dessus du plancher)
DEFAULT_PROMINENCE_DB = 1.0          # proéminence minimale d'un pic
DEFAULT_EDGE_DROP_DB = 15.0          # descente sous le pic pour les bords
DEFAULT_EDGE_FLOOR_DB = 1.25         # niveau minimal des bords (au-dessus bruit)
DEFAULT_EDGE_GUARD_HZ = 0.25e6       # garde vis-à-vis des bords de bande
DEFAULT_NOISE_GUARD_HZ = 0.50e6      # garde pour l'estimation du plancher
DEFAULT_REFINE_GUARD_HZ = 0.15e6     # dilatation du masque des porteuses
DEFAULT_MIN_BANDWIDTH_HZ = 20.0e3    # largeur minimale d'une détection

EPS = 1e-30


# ---------------------------------------------------------------------------
# Lecture du signal et des paramètres
# ---------------------------------------------------------------------------

def resolve_signal_path(
    signal_path: Optional[str],
    params_path: str,
) -> Optional[str]:
    """Résout un nom de fichier I/Q relativement au descripteur si besoin."""
    if not signal_path:
        return signal_path
    if os.path.isabs(signal_path) or os.path.isfile(signal_path):
        return signal_path
    candidate = os.path.join(
        os.path.dirname(os.path.abspath(params_path)), signal_path
    )
    if os.path.isfile(candidate):
        return candidate
    return signal_path


def load_signal(
    signal_path: Optional[str] = None,
    params_path: str = DEFAULT_PARAMS,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Charge le signal I/Q et les paramètres d'acquisition.

    ``params_path`` peut être un descripteur ``acquisition.json`` (F0, Fs,
    fichier et format I/Q) ou un ancien ``signal_params.json`` de
    simulation.  Si ``signal_path`` est ``None``, le nom du fichier est pris
    dans le descripteur.

    Retourne ``(x, params)`` où ``x`` est le signal complexe normalisé par
    le facteur d'échelle enregistré dans le descripteur (pleine échelle
    int16 ou ``1.0`` pour les flottants).

    La fenêtre analysée est limitée à ``n_samples`` lorsqu'il est déclaré :
    un fichier plus long est tronqué (avec avertissement), un fichier plus
    court lève une erreur.  Voir
    :func:`acquisition.enforce_declared_samples`.
    """
    params = load_acquisition(params_path)

    fs = float(params.get("sample_rate_hz", 0.0))
    if fs <= 0.0:
        raise ValueError("sample_rate_hz absent ou invalide dans le descripteur.")

    transponder = params.get("transponder", {})
    band_bw = float(transponder.get("bandwidth_hz", 0.0))
    if band_bw <= 0.0:
        raise ValueError("transponder.bandwidth_hz absent ou invalide dans le JSON.")
    if band_bw > fs:
        raise ValueError(
            f"Bande du transpondeur ({band_bw/1e6:.3f} MHz) supérieure à Fs "
            f"({fs/1e6:.3f} MHz)."
        )

    output = params.get("output", {})
    fmt = normalize_format(
        output.get("format") or params.get("format")
    )
    scale = output.get("scale", output.get("full_scale"))
    if scale is None:
        scale = DEFAULT_FULL_SCALE
    full_scale = output.get("full_scale")

    if signal_path is None:
        signal_path = (
            params.get("signal_file")
            or output.get("file")
            or DEFAULT_SIGNAL_FILE
        )
    signal_path = resolve_signal_path(signal_path, params_path)
    if not os.path.isfile(signal_path):
        raise FileNotFoundError(f"Fichier signal introuvable : {signal_path}")

    x = read_iq_file(signal_path, fmt, scale=scale, full_scale=full_scale)

    x, sample_note = enforce_declared_samples(
        x,
        params.get("n_samples"),
        source=os.path.basename(signal_path),
    )
    if sample_note:
        print(f"[avertissement] {sample_note}", file=sys.stderr)

    return x, params


# ---------------------------------------------------------------------------
# PSD de Welch
# ---------------------------------------------------------------------------

def choose_nperseg(
    fs: float,
    n_samples: int,
    target_df_hz: float = TARGET_DF_HZ,
    min_averages: int = DEFAULT_PSD_MIN_AVERAGES,
) -> int:
    """Choisit une longueur de segment de Welch donnant ~``target_df_hz``.

    La longueur est arrondie à une puissance de deux, puis bornée par le
    nombre minimal de segments Welch ``min_averages`` (recouvrement 50 %).
    Ce plafond remplace l'ancienne limite fixe de 16384 échantillons, qui
    interdisait toute résolution meilleure que Fs/16384.
    """
    if n_samples < 256:
        return max(16, n_samples)
    target = max(float(target_df_hz), 1.0)
    ideal = max(256.0, fs / target)
    nperseg = int(2 ** round(np.log2(ideal)))

    min_avg = max(1, int(min_averages))
    # N = 1 + (n_samples - nperseg) / (nperseg / 2) >= min_avg
    max_nperseg = int(n_samples / (1.0 + 0.5 * (min_avg - 1)))
    nperseg = min(nperseg, max_nperseg, n_samples)
    # Redescend à la puissance de deux immédiatement inférieure pour garder
    # une FFT efficace sans violer la borne de moyennes.
    nperseg = int(2 ** int(np.floor(np.log2(max(16, nperseg)))))
    return max(16, min(nperseg, n_samples))


def compute_psd(
    x: np.ndarray,
    fs: float,
    nperseg: Optional[int] = None,
    *,
    target_df_hz: float = TARGET_DF_HZ,
    min_averages: int = DEFAULT_PSD_MIN_AVERAGES,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Calcule la PSD moyennée (Welch) sur deux bandes latérales.

    Retourne ``(f, psd, meta)`` avec les fréquences triées par ordre
    croissant et une PSD en densité (unité²/Hz).  Si ``nperseg`` est omis,
    il est choisi pour viser ``target_df_hz`` tout en conservant au moins
    ``min_averages`` segments.
    """
    n_samples = int(x.size)
    auto_nperseg = nperseg is None
    if auto_nperseg:
        nperseg = choose_nperseg(
            fs, n_samples, target_df_hz, min_averages
        )
    nperseg = int(nperseg)
    if nperseg <= 0 or nperseg > n_samples:
        raise ValueError(
            f"nperseg invalide ({nperseg}) pour {n_samples} échantillons."
        )
    noverlap = nperseg // 2

    f, psd = welch(
        x,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        detrend=False,
        return_onesided=False,
        scaling="density",
    )

    order = np.argsort(f)
    f = f[order]
    psd = psd[order]
    psd = np.maximum(psd, EPS)

    n_segments = max(1, (n_samples - noverlap) // (nperseg - noverlap))
    meta = {
        "nperseg": nperseg,
        "noverlap": noverlap,
        "window": "hann",
        "n_segments": int(n_segments),
        "frequency_resolution_hz": float(fs / nperseg),
        "target_df_hz": float(target_df_hz),
        "min_averages": int(min_averages),
        "auto_nperseg": bool(auto_nperseg),
    }
    return f, psd, meta


# ---------------------------------------------------------------------------
# Estimation du plancher de bruit (CFAR)
# ---------------------------------------------------------------------------

def _extrapolate_linear(
    f: np.ndarray,
    f_valid: np.ndarray,
    values: np.ndarray,
) -> np.ndarray:
    """Interpole ``values`` sur ``f`` puis extrapole linéairement aux bords."""
    out = np.interp(f, f_valid, values)

    if f_valid.size >= 2:
        m = min(50, f_valid.size - 1)
        slope_left = (values[m] - values[0]) / (f_valid[m] - f_valid[0])
        slope_right = (values[-1] - values[-1 - m]) / (
            f_valid[-1] - f_valid[-1 - m]
        )
        left = f < f_valid[0]
        right = f > f_valid[-1]
        out[left] = values[0] + slope_left * (f[left] - f_valid[0])
        out[right] = values[-1] + slope_right * (f[right] - f_valid[-1])
    return out


def estimate_noise_floor(
    psd_db: np.ndarray,
    f: np.ndarray,
    df: float,
    valid: np.ndarray,
    window_hz: float,
    percentile: float,
    smooth_hz: float = 0.5e6,
) -> np.ndarray:
    """Estime le plancher de bruit par OS-CFAR glissant.

    Un filtre de percentile est appliqué sur une fenêtre de référence de
    ``window_hz``.  Le percentile bas (20 % par défaut) rejette les
    porteuses et suit les ondulations lentes du plancher.  Le résultat est
    lissé puis extrapolé aux bords de la bande.
    """
    values = psd_db[valid]
    f_valid = f[valid]
    if values.size == 0:
        raise ValueError("Aucune case fréquentielle valide pour le CFAR.")

    size = int(round(window_hz / df))
    size = max(3, size)
    if size % 2 == 0:
        size += 1
    if size > values.size:
        size = values.size if values.size % 2 else values.size - 1
        size = max(3, size)

    floor = percentile_filter(values, percentile=percentile, size=size, mode="nearest")

    sigma = max(1.0, smooth_hz / df)
    sigma = min(sigma, max(1.0, size / 4.0))
    floor = gaussian_filter1d(floor, sigma=sigma, mode="nearest")

    return _extrapolate_linear(f, f_valid, floor)


def refine_noise_floor(
    psd_db: np.ndarray,
    f: np.ndarray,
    df: float,
    valid: np.ndarray,
    floor: np.ndarray,
    supports: Sequence[Tuple[int, int]],
    guard_hz: float = DEFAULT_REFINE_GUARD_HZ,
    max_gap_hz: float = 6.0e6,
    smooth_hz: float = 0.2e6,
) -> np.ndarray:
    """Raffine le plancher en interpolant la PSD hors des porteuses.

    Les supports détectés sont masqués (avec une garde), puis la PSD des
    cases bruitées restantes est interpolée sur les zones masquées.  Si un
    trou entre deux cases bruitées est trop grand, on conserve le plancher
    CFAR initial pour éviter une extrapolation hasardeuse.
    """
    mask = np.zeros(f.size, dtype=bool)
    guard = max(1, int(round(guard_hz / df)))
    for lo, hi in supports:
        mask[max(0, lo - guard): min(mask.size, hi + guard + 1)] = True

    noise = valid & ~mask
    if int(noise.sum()) < 10:
        return floor

    f_noise = f[noise]
    p_noise = psd_db[noise]
    out = np.interp(f, f_noise, p_noise)

    # Distance au plus proche point bruité de part et d'autre.
    left = np.searchsorted(f_noise, f, side="right") - 1
    right = np.searchsorted(f_noise, f, side="left")
    left = np.clip(left, 0, f_noise.size - 1)
    right = np.clip(right, 0, f_noise.size - 1)
    dist = np.maximum(np.abs(f - f_noise[left]), np.abs(f - f_noise[right]))
    bad = dist > (max_gap_hz / 2.0)
    out[bad] = floor[bad]

    sigma = max(1.0, smooth_hz / df)
    out = gaussian_filter1d(out, sigma=sigma, mode="nearest")
    return out


def _mask_from_floor(
    psd_db: np.ndarray,
    floor: np.ndarray,
    valid: np.ndarray,
    df: float,
    threshold_db: float,
    closing_hz: float,
    guard_hz: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Construit le masque d'occupation et sa version dilatée."""
    statistic = psd_db - floor
    mask = (statistic > threshold_db) & valid

    size = max(1, int(round(closing_hz / df)))
    if size > 1 and size < mask.size:
        mask = binary_closing(mask, structure=np.ones(size, dtype=bool))
    mask &= valid

    guard = max(1, int(round(guard_hz / df)))
    if guard > 1:
        guarded = binary_dilation(
            mask, structure=np.ones(2 * guard + 1, dtype=bool)
        )
    else:
        guarded = mask.copy()
    return mask, guarded


def estimate_masked_floor(
    psd_db: np.ndarray,
    f: np.ndarray,
    df: float,
    valid: np.ndarray,
    guard: np.ndarray,
    fallback: np.ndarray,
    *,
    max_gap_hz: float,
    smooth_hz: float = 0.20e6,
) -> np.ndarray:
    """Estime le plancher uniquement sur les bins non masqués.

    Les bins masqués sont interpolés depuis les bins bruit ; si le trou est
    trop large, on reprend le plancher grossier (``fallback``).
    """
    noise = valid & ~guard
    if int(noise.sum()) < max(10, int(0.02 * valid.sum())):
        return fallback.copy()

    f_noise = f[noise]
    p_noise = psd_db[noise]
    out = np.interp(f, f_noise, p_noise)

    left = np.searchsorted(f_noise, f, side="right") - 1
    right = np.searchsorted(f_noise, f, side="left")
    left = np.clip(left, 0, f_noise.size - 1)
    right = np.clip(right, 0, f_noise.size - 1)
    dist = np.maximum(np.abs(f - f_noise[left]), np.abs(f - f_noise[right]))
    bad = dist > max_gap_hz / 2.0
    out[bad] = fallback[bad]

    sigma = max(1.0, smooth_hz / df)
    out = gaussian_filter1d(out, sigma=sigma, mode="nearest")
    return out


def estimate_global_floor(
    psd_db: np.ndarray,
    f: np.ndarray,
    valid: np.ndarray,
    band_bw: float,
    *,
    quantile: float = DEFAULT_RADIOMETER_QUANTILE,
    degree: int = DEFAULT_RADIOMETER_POLY_DEGREE,
    n_segments: int = DEFAULT_PSD_SEGMENTS,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Plancher global robuste pour forte occupation ou faible SNR.

    Le percentile bas est estimé sur toute la bande : si la porteuse occupe
    jusqu'à 80-90 % de la bande, les bins de bruit restent dans la queue
    basse de la distribution.  Un polynôme de faible degré ajuste ensuite
    les ondulations lentes du plancher.

    Le percentile ``q`` d'une PSD de Welch est décalé sous la médiane du
    bruit ; on compense ce biais à partir du nombre de segments moyennés.
    """
    values = psd_db[valid]
    if values.size == 0:
        raise ValueError("Aucune case valide pour le plancher global.")

    quantile = float(np.clip(quantile, 0.01, 0.45))
    level = float(np.quantile(values, quantile))
    noise_mask = valid & (psd_db <= level + 0.75)

    floor = np.full(psd_db.shape, level, dtype=float)
    if int(noise_mask.sum()) >= max(20, int(0.02 * values.size)):
        x = f[noise_mask] / max(band_bw, 1.0)
        y = psd_db[noise_mask]
        try:
            coeffs = np.polyfit(x, y, deg=min(max(1, degree), 3))
            fit = np.polyval(coeffs, f / max(band_bw, 1.0))
            floor = np.clip(fit, level - 2.5, level + 3.5)
        except Exception:  # pragma: no cover - garde-fou
            floor = np.full(psd_db.shape, level, dtype=float)

    # q-quantile -> médiane d'un bruit de Welch.
    nseg = max(1, int(n_segments))
    sigma_db = 4.343 / np.sqrt(float(nseg))
    z_q = 1.2816 if abs(quantile - 0.10) < 0.05 else 0.0
    offset = max(0.20, z_q * sigma_db)
    floor = floor + offset

    metadata = {
        "quantile": quantile,
        "level_db": level,
        "offset_db": float(offset),
        "constant_floor_db": float(level + offset),
        "noise_bins": int(noise_mask.sum()),
        "n_segments": nseg,
        "degree": int(min(max(1, degree), 3)),
    }
    return floor, metadata


def estimate_adaptive_floor(
    psd_db: np.ndarray,
    f: np.ndarray,
    df: float,
    valid: np.ndarray,
    band_bw: float,
    *,
    cfar_window_hz: Optional[float] = None,
    threshold_db: float = DEFAULT_THRESHOLD_DB,
    coarse_threshold_db: float = DEFAULT_COARSE_THRESHOLD_DB,
    coarse_percentile: float = DEFAULT_COARSE_PERCENTILE,
    coarse_window_fraction: float = DEFAULT_COARSE_WINDOW_FRACTION,
    closing_hz: float = DEFAULT_MASK_CLOSING_HZ,
    guard_hz: float = DEFAULT_MASK_GUARD_HZ,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Plancher multi-passes adapté aux porteuses larges.

    1. Passe grossière avec une grande fenêtre et un percentile bas.
    2. Masquage des zones occupées, puis estimation sur les bins bruit.
    3. Répétition une fois pour nettoyer le masque.

    Retourne ``(floor, metadata)``.
    """
    coarse_window = max(
        DEFAULT_CFAR_WINDOW_HZ,
        coarse_window_fraction * band_bw,
    )
    if cfar_window_hz is not None:
        coarse_window = max(coarse_window, float(cfar_window_hz))
    coarse_window = min(coarse_window, band_bw)

    coarse_floor = estimate_noise_floor(
        psd_db=psd_db,
        f=f,
        df=df,
        valid=valid,
        window_hz=coarse_window,
        percentile=coarse_percentile,
        smooth_hz=max(0.5e6, 0.02 * band_bw),
    )

    mask, guard = _mask_from_floor(
        psd_db, coarse_floor, valid, df,
        threshold_db=coarse_threshold_db,
        closing_hz=closing_hz,
        guard_hz=guard_hz,
    )
    floor = estimate_masked_floor(
        psd_db, f, df, valid, guard, coarse_floor,
        max_gap_hz=band_bw,
    )

    # Deuxième passe : le masque est recalculé avec le plancher nettoyé.
    mask, guard = _mask_from_floor(
        psd_db, floor, valid, df,
        threshold_db=coarse_threshold_db,
        closing_hz=closing_hz,
        guard_hz=guard_hz,
    )
    floor = estimate_masked_floor(
        psd_db, f, df, valid, guard, coarse_floor,
        max_gap_hz=band_bw,
    )

    # Fenêtre adaptative : au moins 2,5 fois la plus grande zone occupée.
    regions = _contiguous_regions(mask)
    max_width_hz = 0.0
    if regions:
        max_width_hz = max(
            (hi - lo + 1) * df for lo, hi in regions
        )
    effective_window = max(
        float(cfar_window_hz or DEFAULT_CFAR_WINDOW_HZ),
        2.5 * max_width_hz,
    )
    effective_window = min(
        max(effective_window, 1.0e6),
        DEFAULT_MAX_WINDOW_FRACTION * band_bw,
    )

    metadata = {
        "mode": "auto",
        "coarse_window_hz": float(coarse_window),
        "effective_window_hz": float(effective_window),
        "coarse_percentile": float(coarse_percentile),
        "coarse_threshold_db": float(coarse_threshold_db),
        "mask_fraction": float(mask.mean()) if mask.size else 0.0,
        "guard_fraction": float(guard.mean()) if guard.size else 0.0,
        "max_occupied_width_hz": float(max_width_hz),
    }
    return floor, metadata


def _contiguous_regions(mask: np.ndarray) -> List[Tuple[int, int]]:
    """Retourne les intervalles contigus où ``mask`` vaut True."""
    if not np.any(mask):
        return []
    idx = np.flatnonzero(mask)
    splits = np.where(np.diff(idx) > 1)[0] + 1
    return [
        (int(part[0]), int(part[-1]))
        for part in np.split(idx, splits)
    ]


# ---------------------------------------------------------------------------
# Détection et caractérisation des porteuses
# ---------------------------------------------------------------------------

def _support_edges(
    statistic: np.ndarray,
    peak: int,
    left_bound: int,
    right_bound: int,
    level: float,
) -> Tuple[int, int]:
    """Étend le support autour d'un pic tant que la statistique reste au-
    dessus du niveau ``level``, sans dépasser les bornes fournies."""
    lo = peak
    while lo > left_bound and statistic[lo - 1] >= level:
        lo -= 1
    hi = peak
    while hi < right_bound and statistic[hi + 1] >= level:
        hi += 1
    return lo, hi


def _peaks_and_supports(
    smooth_stat: np.ndarray,
    *,
    threshold_db: float,
    prominence_db: float,
    min_distance: int,
    edge_guard: int,
    edge_drop_db: float,
    edge_floor_db: float,
) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
    """Trouve les pics et leurs supports dans la statistique CFAR."""
    peaks, _ = find_peaks(
        smooth_stat,
        height=threshold_db,
        prominence=prominence_db,
        distance=min_distance,
    )
    supports: List[Tuple[int, int]] = []
    for j, peak in enumerate(peaks):
        left_bound = (
            0
            if j == 0
            else int(
                peaks[j - 1]
                + np.argmin(smooth_stat[peaks[j - 1]: peak + 1])
            )
        )
        right_bound = (
            smooth_stat.size - 1
            if j == len(peaks) - 1
            else int(
                peak
                + np.argmin(smooth_stat[peak: peaks[j + 1] + 1])
            )
        )
        left_bound = max(left_bound, edge_guard)
        right_bound = min(right_bound, smooth_stat.size - 1 - edge_guard)
        level = max(
            float(smooth_stat[peak]) - edge_drop_db,
            edge_floor_db,
        )
        supports.append(
            _support_edges(
                smooth_stat, int(peak), left_bound, right_bound, level
            )
        )
    return peaks, supports


def merge_supports(
    peaks: np.ndarray,
    supports: Sequence[Tuple[int, int]],
    smooth_stat: np.ndarray,
    *,
    df: float,
    threshold_db: float,
    merge_dip_db: float,
    merge_relative: float,
    merge_max_gap_ratio: float,
    merge_max_hole_hz: float = DEFAULT_MERGE_MAX_HOLE_HZ,
) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
    """Regroupe les pics d'un même plateau et sépare les porteuses voisines.

    Le creux entre deux pics est comparé au **plus fort** des deux pics, et
    non à un niveau absolu au-dessus du plancher.  Deux maxima séparés par un
    creux à moins de ``merge_dip_db`` sous le plus fort appartiennent au même
    plateau : c'est le cas des ondulations de bruit sur une porteuse faible,
    qui créaient auparavant plusieurs tronçons.  À l'inverse, deux porteuses
    voisines restent séparées par un creux profond sous la plus forte, même
    si le creux reste loin au-dessus du plancher à cause du recouvrement des
    flancs de roll-off.

    La clause historique (creux supérieur à ``merge_relative`` fois le plus
    petit pic) est conservée pour les plateaux continus très au-dessus du
    bruit, mais elle exige désormais un creux à au moins
    ``MERGE_SECONDARY_VALLEY_FACTOR × merge_dip_db`` au-dessus du seuil.
    Sans cette borne, un creux qui redescend à quelques dB du plancher
    fusionnait trois porteuses réellement distinctes (cas réel test4).

    Après regroupement, les supports voisins sont découpés au minimum de la
    statistique entre leurs pics les plus proches afin qu'aucune case ne soit
    revendiquée par deux porteuses.
    """
    if len(supports) <= 1:
        return np.asarray(peaks, dtype=int), list(supports)

    # Groupes de pics partageant un même plateau.
    groups: List[Dict[str, Any]] = []
    for peak, support in zip(peaks, supports):
        peak = int(peak)
        lo, hi = int(support[0]), int(support[1])
        height = float(smooth_stat[peak])
        if not groups:
            groups.append({
                "peaks": [peak],
                "max_peak": peak,
                "max_h": height,
                "lo": lo,
                "hi": hi,
            })
            continue

        group = groups[-1]
        left_peak = group["peaks"][-1]
        v_lo, v_hi = min(left_peak, peak), max(left_peak, peak)
        if v_hi > v_lo:
            valley = float(np.min(smooth_stat[v_lo: v_hi + 1]))
        else:
            valley = float(smooth_stat[peak])

        strong_peak = max(float(group["max_h"]), height)
        small_peak = max(min(float(group["max_h"]), height), EPS)
        depth_below_strong = strong_peak - valley
        relative = valley / small_peak if np.isfinite(valley) else 0.0

        # Largeur du creux réel : nulle dès que les supports se touchent ou
        # se recouvrent (le creux est alors continu au-dessus du niveau de
        # bord, ce qui plaide pour un même plateau).
        gap_width = max(0.0, float(lo - group["hi"]) * df)
        min_width = max(
            1.0,
            min(
                (group["hi"] - group["lo"] + 1) * df,
                (hi - lo + 1) * df,
            ),
        )
        gap_ok = gap_width <= max(
            0.20e6, merge_max_gap_ratio * min_width
        )

        # Un creux *sous le seuil* est un trou dans le plateau : il ne peut
        # relier deux tronçons que s'il reste étroit.  Sans cette borne, deux
        # fluctuations de bruit éloignées (creux au niveau du plancher) se
        # regrouperaient en une fausse porteuse large.
        peak_gap = float(v_hi - v_lo) * df
        same_plateau = depth_below_strong <= merge_dip_db
        if (
            same_plateau
            and valley <= threshold_db
            and peak_gap > merge_max_hole_hz
        ):
            same_plateau = False

        should_merge = (
            same_plateau
            or (
                gap_ok
                and valley > (
                    threshold_db
                    + MERGE_SECONDARY_VALLEY_FACTOR * merge_dip_db
                )
                and relative > merge_relative
            )
        )
        if should_merge:
            group["peaks"].append(peak)
            group["lo"] = min(group["lo"], lo)
            group["hi"] = max(group["hi"], hi)
            if height > group["max_h"]:
                group["max_h"] = height
                group["max_peak"] = peak
        else:
            groups.append({
                "peaks": [peak],
                "max_peak": peak,
                "max_h": height,
                "lo": lo,
                "hi": hi,
            })

    merged_peaks: List[int] = [int(g["max_peak"]) for g in groups]
    merged_supports: List[Tuple[int, int]] = [
        (int(g["lo"]), int(g["hi"])) for g in groups
    ]

    # Découpe au creux entre groupes voisins afin de supprimer tout
    # recouvrement des bandes occupées.
    for k in range(len(groups) - 1):
        left_peak = int(groups[k]["peaks"][-1])
        right_peak = int(groups[k + 1]["peaks"][0])
        v_lo, v_hi = min(left_peak, right_peak), max(left_peak, right_peak)
        if v_hi <= v_lo:
            continue
        valley_idx = v_lo + int(np.argmin(smooth_stat[v_lo: v_hi + 1]))
        lo_k, hi_k = merged_supports[k]
        lo_next, hi_next = merged_supports[k + 1]
        merged_supports[k] = (lo_k, min(hi_k, valley_idx))
        merged_supports[k + 1] = (max(lo_next, valley_idx + 1), hi_next)

    return np.asarray(merged_peaks, dtype=int), merged_supports


def detect_carriers_radiometer(
    f: np.ndarray,
    psd: np.ndarray,
    params: Dict[str, Any],
    *,
    threshold_db: float = DEFAULT_THRESHOLD_DB,
    min_bandwidth_hz: float = DEFAULT_MIN_BANDWIDTH_HZ,
    psd_segments: int = DEFAULT_PSD_SEGMENTS,
    radiometer_sigma: float = DEFAULT_RADIOMETER_SIGMA,
    radiometer_min_snr_db: float = DEFAULT_RADIOMETER_MIN_SNR_DB,
    radiometer_max_bw_fraction: float = DEFAULT_RADIOMETER_MAX_BW_FRACTION,
    radiometer_bw_steps: int = DEFAULT_RADIOMETER_BW_STEPS,
    radiometer_quantile: float = DEFAULT_RADIOMETER_QUANTILE,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Détection radiométrique multi-échelles.

    Adaptée aux cas difficiles :

      * plancher global robuste (bords de bande / queue basse) ;
      * intégration de l'énergie sur un banc de largeurs ;
      * score de signification tenant compte du nombre de segments Welch ;
      * suppression des détections redondantes.

    Ce mode complète ``auto`` pour les porteuses très larges (jusqu'à 80-90 %
    de la bande) et les faibles SNR.
    """
    f = np.asarray(f, dtype=np.float64)
    psd = np.maximum(np.asarray(psd, dtype=np.float64), EPS)

    transponder = params.get("transponder", {})
    band_bw = float(transponder.get("bandwidth_hz", 0.0))
    if band_bw <= 0.0:
        band_bw = float(f.max() - f.min())
    if band_bw <= 0.0:
        raise ValueError("Bande du transpondeur invalide.")

    df = float(f[1] - f[0])
    in_band = np.abs(f) <= band_bw / 2.0
    if int(in_band.sum()) < 8:
        raise ValueError("Pas assez de cases dans la bande du transpondeur.")

    fb = f[in_band]
    pb = psd[in_band]
    psd_db = 10.0 * np.log10(pb)

    noise_guard = min(DEFAULT_NOISE_GUARD_HZ, 0.05 * band_bw)
    valid = np.abs(fb) <= (band_bw / 2.0 - noise_guard)
    if int(valid.sum()) < 32:
        valid = np.abs(fb) <= 0.98 * band_bw / 2.0

    floor_global, floor_meta = estimate_global_floor(
        psd_db, fb, valid, band_bw,
        quantile=radiometer_quantile,
        n_segments=psd_segments,
    )
    floor_constant = np.full_like(
        psd_db, float(floor_meta["constant_floor_db"])
    )
    local_window = max(DEFAULT_CFAR_WINDOW_HZ, 0.5 * band_bw)
    floor_local = estimate_noise_floor(
        psd_db=psd_db,
        f=fb,
        df=df,
        valid=valid,
        window_hz=local_window,
        percentile=10.0,
        smooth_hz=0.5e6,
    )
    occupancy = float(
        np.mean((psd_db - floor_constant > 2.0) & valid)
    )
    if occupancy > 0.5:
        floor = floor_constant
        floor_source = "global_constant"
    else:
        floor = floor_local
        floor_source = "local_large_window"
    floor_meta["occupancy"] = occupancy
    floor_meta["floor_source"] = floor_source
    floor_meta["local_window_hz"] = float(local_window)

    floor_lin = 10.0 ** (floor / 10.0)
    excess = pb - floor_lin

    cumulative_excess = np.concatenate(([0.0], np.cumsum(excess)))
    cumulative_noise = np.concatenate(([0.0], np.cumsum(floor_lin)))

    n = int(fb.size)
    min_bw = max(float(min_bandwidth_hz), 4.0 * df)
    max_bw = min(
        float(band_bw) * float(radiometer_max_bw_fraction),
        float(band_bw),
    )
    if max_bw < min_bw:
        max_bw = min_bw
    bandwidths = np.geomspace(
        min_bw, max_bw, num=max(8, int(radiometer_bw_steps))
    )
    m_values = np.unique(np.round(bandwidths / df).astype(int))
    m_values = m_values[(m_values >= 2) & (m_values < n)]

    min_snr_lin = 10.0 ** (float(radiometer_min_snr_db) / 10.0)
    nseg = max(1, int(psd_segments))
    candidates: List[Tuple[float, int, int, float]] = []

    for m in m_values:
        signal_sum = cumulative_excess[m:] - cumulative_excess[:-m]
        noise_sum = cumulative_noise[m:] - cumulative_noise[:-m]
        if noise_sum.size == 0:
            continue
        # Écart-type du bruit intégré sur m bins Welch.
        sigma = noise_sum / np.sqrt(float(m) * float(nseg))
        score = signal_sum / np.maximum(sigma, EPS)
        snr_lin = signal_sum / np.maximum(noise_sum, EPS)
        peaks, _ = find_peaks(
            score,
            height=float(radiometer_sigma),
            distance=max(1, m // 4),
        )
        for p in peaks:
            if snr_lin[p] < min_snr_lin:
                continue
            center = int(p + m // 2)
            candidates.append((
                float(score[p]),
                center,
                int(m),
                float(10.0 * np.log10(max(float(snr_lin[p]), EPS))),
            ))

    candidates.sort(key=lambda item: item[0], reverse=True)
    chosen: List[Tuple[int, int, float, float]] = []
    used = np.zeros(n, dtype=bool)
    for score, center, m, snr_db in candidates:
        lo = max(0, center - m // 2)
        hi = min(n - 1, center + m // 2)
        if hi <= lo:
            continue
        if float(used[lo: hi + 1].mean()) > 0.5:
            continue

        statistic = psd_db - floor
        smooth_stat = gaussian_filter1d(
            statistic, sigma=2.0, mode="nearest"
        )
        level = max(
            0.5 * float(smooth_stat[center]),
            float(radiometer_min_snr_db),
            0.5,
        )
        lo2, hi2 = _support_edges(
            smooth_stat, center, lo, hi, level
        )
        if hi2 - lo2 + 1 < max(2, int(round(min_bandwidth_hz / df))):
            lo2, hi2 = lo, hi

        chosen.append((lo2, hi2, snr_db, score))
        used[lo2: hi2 + 1] = True

    # Consolidation des supports qui se chevauchent encore.
    chosen.sort(key=lambda item: item[0])
    merged: List[Tuple[int, int, float, float]] = []
    for lo, hi, snr_db, score in chosen:
        if merged and lo <= merged[-1][1]:
            plo, phi, psnr, pscore = merged[-1]
            merged[-1] = (
                min(plo, lo), max(phi, hi),
                max(psnr, snr_db), max(pscore, score),
            )
        else:
            merged.append((lo, hi, snr_db, score))

    # Absorbe les petits artefacts de bord dans un support nettement plus
    # large (cas d'une porteuse unique occupant presque toute la bande).
    guard_bins = max(
        1, int(round(max(0.5e6, 0.03 * band_bw) / df))
    )
    ordered = sorted(
        merged, key=lambda item: item[1] - item[0], reverse=True
    )
    kept: List[Tuple[int, int, float, float]] = []
    for candidate in ordered:
        lo, hi, _snr, _score = candidate
        width = hi - lo + 1
        absorbed = False
        for other in kept:
            olo, ohi, _osnr, _oscore = other
            if (
                (ohi - olo + 1) >= 2 * width
                and lo >= olo - guard_bins
                and hi <= ohi + guard_bins
            ):
                absorbed = True
                break
        if not absorbed:
            kept.append(candidate)
    merged = sorted(kept, key=lambda item: item[0])

    carriers: List[Dict[str, Any]] = []
    peaks: List[int] = []
    for lo, hi, _snr_db, _score in merged:
        bw = float(fb[hi] - fb[lo])
        if bw < min_bandwidth_hz:
            continue
        fc = 0.5 * (float(fb[lo]) + float(fb[hi]))
        noise_power = float(np.sum(floor_lin[lo: hi + 1]))
        excess_power = float(
            np.sum(pb[lo: hi + 1] - floor_lin[lo: hi + 1])
        )
        if noise_power <= 0.0:
            continue
        snr_db = 10.0 * np.log10(max(excess_power / noise_power, EPS))
        peak_psd_db = float(np.max(psd_db[lo: hi + 1]))
        mean_noise_db = float(
            10.0 * np.log10(np.mean(floor_lin[lo: hi + 1]))
        )
        peak = int(lo + np.argmax(psd_db[lo: hi + 1]))
        peaks.append(peak)
        carriers.append({
            "center_freq_hz": fc,
            "bandwidth_hz": bw,
            "occupied_band_hz": [float(fb[lo]), float(fb[hi])],
            "snr_db": float(snr_db),
            "peak_psd_db": peak_psd_db,
            "noise_psd_db": mean_noise_db,
            "cfar_margin_db": float(snr_db),
            "support_bins": int(hi - lo + 1),
        })

    carriers.sort(key=lambda c: c["center_freq_hz"])
    for idx, carrier in enumerate(carriers):
        carrier["id"] = idx

    statistic = psd_db - floor
    smooth_stat = gaussian_filter1d(
        statistic, sigma=2.0, mode="nearest"
    )
    floor_valid = floor[valid]
    info = {
        "frequency_resolution_hz": df,
        "n_bins_in_band": int(fb.size),
        "n_valid_noise_bins": int(valid.sum()),
        "noise_guard_hz": float(noise_guard),
        "edge_guard_hz": 0.0,
        "cfar": {
            "method": "Radiomètre multi-échelles",
            "mode": "radiometer",
            "window_hz": float(band_bw),
            "percentile": float(radiometer_quantile * 100.0),
            "threshold_db": float(radiometer_min_snr_db),
            "prominence_db": None,
            "edge_drop_db": None,
            "edge_floor_db": None,
            "refinement": False,
            "merge_dip_db": 0.0,
            "merge_max_gap_ratio": 0.0,
            "effective_window_hz": float(band_bw),
            "coarse_window_hz": float(band_bw),
            "coarse_percentile": float(radiometer_quantile * 100.0),
            "coarse_threshold_db": float(threshold_db),
            "mask_fraction": 0.0,
            "guard_fraction": 0.0,
            "max_occupied_width_hz": float(
                max((c["bandwidth_hz"] for c in carriers), default=0.0)
            ),
            "radiometer_sigma": float(radiometer_sigma),
            "radiometer_min_snr_db": float(radiometer_min_snr_db),
            "radiometer_max_bw_fraction": float(
                radiometer_max_bw_fraction
            ),
            "radiometer_bw_steps": int(len(m_values)),
            **floor_meta,
        },
        "noise_floor": {
            "median_psd_db": float(np.median(floor_valid)),
            "min_psd_db": float(np.min(floor_valid)),
            "max_psd_db": float(np.max(floor_valid)),
            "ripple_pp_db": float(
                np.max(floor_valid) - np.min(floor_valid)
            ),
        },
        "n_detected": len(carriers),
        "frequency_hz": fb,
        "psd_db": psd_db,
        "noise_floor_db": floor,
        "statistic_db": statistic,
        "smooth_statistic_db": smooth_stat,
        "peaks": np.asarray(peaks, dtype=int),
    }
    return carriers, info


def detect_carriers(
    f: np.ndarray,
    psd: np.ndarray,
    params: Dict[str, Any],
    *,
    threshold_db: float = DEFAULT_THRESHOLD_DB,
    cfar_mode: str = DEFAULT_CFAR_MODE,
    cfar_percentile: float = DEFAULT_CFAR_PERCENTILE,
    cfar_window_hz: Optional[float] = None,
    coarse_threshold_db: float = DEFAULT_COARSE_THRESHOLD_DB,
    merge_dip_db: float = DEFAULT_MERGE_DIP_DB,
    merge_max_gap_ratio: float = DEFAULT_MERGE_MAX_GAP_RATIO,
    prominence_db: float = DEFAULT_PROMINENCE_DB,
    edge_drop_db: float = DEFAULT_EDGE_DROP_DB,
    edge_floor_db: float = DEFAULT_EDGE_FLOOR_DB,
    refine: bool = True,
    min_bandwidth_hz: float = DEFAULT_MIN_BANDWIDTH_HZ,
    min_peak_distance_hz: float = DEFAULT_MIN_PEAK_DISTANCE_HZ,
    psd_segments: int = DEFAULT_PSD_SEGMENTS,
    radiometer_sigma: float = DEFAULT_RADIOMETER_SIGMA,
    radiometer_min_snr_db: float = DEFAULT_RADIOMETER_MIN_SNR_DB,
    radiometer_max_bw_fraction: float = DEFAULT_RADIOMETER_MAX_BW_FRACTION,
    radiometer_bw_steps: int = DEFAULT_RADIOMETER_BW_STEPS,
    radiometer_quantile: float = DEFAULT_RADIOMETER_QUANTILE,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Détecte les porteuses et estime leurs caractéristiques.

    Paramètres
    ----------
    f, psd
        Fréquences (Hz) et PSD (densité) issues de :func:`compute_psd`.
    params
        Dictionnaire des paramètres de simulation (utilisé pour ``BW``).
    threshold_db
        Seuil CFAR en dB au-dessus du plancher de bruit estimé.
    cfar_mode
        ``auto`` : masque d'occupation + plancher sur bins non masqués +
        fusion des supports (adapté aux porteuses larges).
        ``radiometer`` : plancher global + détection par intégration
        d'énergie multi-échelles (porteuses jusqu'à 80-90 % de la bande,
        faibles SNR).
        ``fixed`` : ancien OS-CFAR à fenêtre fixe.
    cfar_percentile
        Percentile du filtre glissant OS-CFAR.
    cfar_window_hz
        Fenêtre de référence du CFAR.  ``None`` choisit automatiquement
        ``min(8 MHz, 0.35 * BW)``.
    coarse_threshold_db
        Seuil de la passe grossière d'occupation en mode ``auto``.
    merge_dip_db
        Profondeur maximale du creux sous le plus fort des deux pics pour
        considérer qu'ils appartiennent au même plateau.
    merge_max_gap_ratio
        Largeur maximale du creux, en fraction de la plus petite largeur de
        support, pour autoriser une fusion.
    prominence_db
        Proéminence minimale d'un pic pour être retenu.
    edge_drop_db
        Descente sous le pic utilisée pour délimiter le support.
    edge_floor_db
        Niveau minimal du support au-dessus du plancher de bruit.
    refine
        Active le raffinement du plancher de bruit par interpolation.
    min_bandwidth_hz
        Largeur minimale d'une porteuse détectée.  La largeur effectivement
        appliquée est ``max(min_bandwidth_hz, 2 * df)`` : on ne publie pas
        une bande plus étroite que la résolution de la PSD.
    min_peak_distance_hz
        Distance minimale entre deux pics retenus.  ``0`` (ou une valeur
        négative) laisse la séparation descendre jusqu'à la limite de
        résolution (2 bins), ce qui est nécessaire pour des porteuses
        étroites accolées et une PSD fine.
    psd_segments
        Nombre de moyennes Welch ayant servi à la PSD (variance du CFAR).

    Retourne ``(carriers, info)``.
    """
    f = np.asarray(f, dtype=np.float64)
    psd = np.maximum(np.asarray(psd, dtype=np.float64), EPS)

    cfar_mode = str(cfar_mode).lower()
    if cfar_mode not in ("auto", "fixed", "radiometer"):
        raise ValueError(
            "cfar_mode doit valoir 'auto', 'fixed' ou 'radiometer'."
        )
    if cfar_mode == "radiometer":
        return detect_carriers_radiometer(
            f,
            psd,
            params,
            threshold_db=threshold_db,
            min_bandwidth_hz=min_bandwidth_hz,
            psd_segments=psd_segments,
            radiometer_sigma=radiometer_sigma,
            radiometer_min_snr_db=radiometer_min_snr_db,
            radiometer_max_bw_fraction=radiometer_max_bw_fraction,
            radiometer_bw_steps=radiometer_bw_steps,
            radiometer_quantile=radiometer_quantile,
        )

    transponder = params.get("transponder", {})
    band_bw = float(transponder.get("bandwidth_hz", 0.0))
    if band_bw <= 0.0:
        band_bw = float(f.max() - f.min())
    if band_bw <= 0.0:
        raise ValueError("Bande du transpondeur invalide.")

    df = float(f[1] - f[0])
    if df <= 0.0:
        raise ValueError("Grille fréquentielle invalide.")

    in_band = np.abs(f) <= band_bw / 2.0
    if int(in_band.sum()) < 8:
        raise ValueError("Pas assez de cases dans la bande du transpondeur.")

    fb = f[in_band]
    pb = psd[in_band]
    psd_db = 10.0 * np.log10(pb)

    # Zone d'estimation du plancher : on évite la transition de bord.
    noise_guard = min(DEFAULT_NOISE_GUARD_HZ, 0.05 * band_bw)
    valid = np.abs(fb) <= (band_bw / 2.0 - noise_guard)
    if int(valid.sum()) < 32:
        valid = np.abs(fb) <= 0.98 * band_bw / 2.0

    if cfar_window_hz is None:
        cfar_window_hz = min(DEFAULT_CFAR_WINDOW_HZ, 0.35 * band_bw)
    cfar_window_hz = float(max(1.0e6, cfar_window_hz))

    adaptive_meta: Dict[str, Any]
    if cfar_mode == "auto":
        floor, adaptive_meta = estimate_adaptive_floor(
            psd_db=psd_db,
            f=fb,
            df=df,
            valid=valid,
            band_bw=band_bw,
            cfar_window_hz=cfar_window_hz,
            threshold_db=threshold_db,
            coarse_threshold_db=coarse_threshold_db,
            coarse_percentile=min(
                float(cfar_percentile), DEFAULT_COARSE_PERCENTILE
            ),
            coarse_window_fraction=DEFAULT_COARSE_WINDOW_FRACTION,
            closing_hz=DEFAULT_MASK_CLOSING_HZ,
            guard_hz=DEFAULT_MASK_GUARD_HZ,
        )
    else:
        floor = estimate_noise_floor(
            psd_db=psd_db,
            f=fb,
            df=df,
            valid=valid,
            window_hz=cfar_window_hz,
            percentile=cfar_percentile,
        )
        adaptive_meta = {
            "mode": "fixed",
            "coarse_window_hz": None,
            "effective_window_hz": float(cfar_window_hz),
            "coarse_percentile": None,
            "coarse_threshold_db": None,
            "mask_fraction": 0.0,
            "guard_fraction": 0.0,
            "max_occupied_width_hz": None,
        }

    # Garde vis-à-vis des bords de bande pour la recherche des pics.
    edge_guard = max(
        1, int(round(min(DEFAULT_EDGE_GUARD_HZ, 0.02 * band_bw) / df))
    )
    # Distance minimale entre pics : paramétrable.  Une valeur nulle laisse
    # la séparation descendre à deux bins, soit la largeur du lobe principal
    # d'une fenêtre de Hann.
    if min_peak_distance_hz is None or float(min_peak_distance_hz) <= 0.0:
        min_distance = 2
    else:
        min_distance = max(1, int(round(float(min_peak_distance_hz) / df)))
    # Largeur minimale réellement applicable : la résolution ne permet pas
    # de publier une bande plus fine que deux bins.
    effective_min_bandwidth_hz = max(float(min_bandwidth_hz), 2.0 * df)
    resolution_limit_bandwidth_hz = (
        RESOLUTION_LIMIT_BANDWIDTH_FACTOR * df
    )
    smooth_sigma = 2.0

    def current_peaks(
        floor_curve: np.ndarray,
        merge: bool,
    ) -> Tuple[np.ndarray, List[Tuple[int, int]], np.ndarray]:
        statistic = psd_db - floor_curve
        smooth = gaussian_filter1d(
            statistic, sigma=smooth_sigma, mode="nearest"
        )
        p, s = _peaks_and_supports(
            smooth,
            threshold_db=threshold_db,
            prominence_db=prominence_db,
            min_distance=min_distance,
            edge_guard=edge_guard,
            edge_drop_db=edge_drop_db,
            edge_floor_db=edge_floor_db,
        )
        if merge:
            p, s = merge_supports(
                p, s, smooth,
                df=df,
                threshold_db=threshold_db,
                merge_dip_db=merge_dip_db,
                merge_relative=DEFAULT_MERGE_RELATIVE,
                merge_max_gap_ratio=merge_max_gap_ratio,
            )
        return p, s, smooth

    peaks, supports, smooth_stat = current_peaks(
        floor, merge=(cfar_mode == "auto")
    )

    # Deuxième passe : plancher raffiné avec les supports consolidés.
    if refine and supports:
        floor = refine_noise_floor(
            psd_db=psd_db,
            f=fb,
            df=df,
            valid=valid,
            floor=floor,
            supports=supports,
            max_gap_hz=band_bw,
        )
        peaks, supports, smooth_stat = current_peaks(
            floor, merge=(cfar_mode == "auto")
        )

    statistic = psd_db - floor

    # Caractérisation finale.
    statistic = psd_db - floor
    smooth_stat = gaussian_filter1d(statistic, sigma=smooth_sigma, mode="nearest")
    floor_lin = 10.0 ** (floor / 10.0)

    carriers: List[Dict[str, Any]] = []
    for j, peak in enumerate(peaks):
        lo, hi = supports[j]
        bw = float(fb[hi] - fb[lo])
        if bw < effective_min_bandwidth_hz:
            continue

        # Fréquence centrale : milieu du support détecté.
        fc = 0.5 * (fb[lo] + fb[hi])

        # SNR : puissance excédentaire / puissance de bruit sur le support.
        noise_power = float(np.sum(floor_lin[lo: hi + 1]))
        excess = float(np.sum(pb[lo: hi + 1] - floor_lin[lo: hi + 1]))
        if noise_power <= 0.0:
            continue
        # Un support qui contient moins de puissance que le seul bruit n'est
        # pas une porteuse : c'est une fluctuation du plancher.  On le rejette
        # explicitement au lieu de publier un SNR négatif trompeur.
        if excess <= 0.0:
            continue
        snr_db = 10.0 * np.log10(excess / noise_power)

        peak_psd_db = float(np.max(psd_db[lo: hi + 1]))
        mean_noise_db = float(10.0 * np.log10(np.mean(floor_lin[lo: hi + 1])))
        cfar_margin_db = float(smooth_stat[peak] - threshold_db)

        carriers.append({
            "center_freq_hz": fc,
            "bandwidth_hz": bw,
            "occupied_band_hz": [float(fb[lo]), float(fb[hi])],
            "snr_db": float(snr_db),
            "peak_psd_db": peak_psd_db,
            "noise_psd_db": mean_noise_db,
            "cfar_margin_db": cfar_margin_db,
            "support_bins": int(hi - lo + 1),
            "frequency_resolution_hz": float(df),
            "bandwidth_resolution_limited": bool(
                bw <= resolution_limit_bandwidth_hz
            ),
        })

    # Tri par fréquence croissante et renumérotation.
    carriers.sort(key=lambda c: c["center_freq_hz"])
    for idx, carrier in enumerate(carriers):
        carrier["id"] = idx

    # Statistiques du plancher sur la zone valide.
    floor_valid = floor[valid]
    info = {
        "frequency_resolution_hz": df,
        "n_bins_in_band": int(fb.size),
        "n_valid_noise_bins": int(valid.sum()),
        "noise_guard_hz": float(noise_guard),
        "edge_guard_hz": float(edge_guard * df),
        "cfar": {
            "method": (
                "OS-CFAR masqué multi-passes"
                if cfar_mode == "auto"
                else "OS-CFAR à fenêtre fixe"
            ),
            "window_hz": float(cfar_window_hz),
            "percentile": float(cfar_percentile),
            "threshold_db": float(threshold_db),
            "prominence_db": float(prominence_db),
            "edge_drop_db": float(edge_drop_db),
            "edge_floor_db": float(edge_floor_db),
            "refinement": bool(refine),
            "merge_dip_db": float(merge_dip_db),
            "merge_max_gap_ratio": float(merge_max_gap_ratio),
            "min_bandwidth_hz": float(min_bandwidth_hz),
            "effective_min_bandwidth_hz": float(
                effective_min_bandwidth_hz
            ),
            "min_peak_distance_hz": (
                float(min_peak_distance_hz)
                if min_peak_distance_hz is not None
                else 0.0
            ),
            "effective_min_peak_distance_hz": float(min_distance * df),
            "resolution_limit_bandwidth_hz": float(
                resolution_limit_bandwidth_hz
            ),
            "n_resolution_limited": int(
                sum(
                    1
                    for carrier in carriers
                    if carrier["bandwidth_resolution_limited"]
                )
            ),
            **adaptive_meta,
        },
        "noise_floor": {
            "median_psd_db": float(np.median(floor_valid)),
            "min_psd_db": float(np.min(floor_valid)),
            "max_psd_db": float(np.max(floor_valid)),
            "ripple_pp_db": float(np.max(floor_valid) - np.min(floor_valid)),
        },
        "n_detected": len(carriers),
        # Séries utiles pour la figure (non sérialisées dans le JSON).
        "frequency_hz": fb,
        "psd_db": psd_db,
        "noise_floor_db": floor,
        "statistic_db": statistic,
        "smooth_statistic_db": smooth_stat,
        "peaks": peaks,
    }

    # Repli automatique : si le CFAR local ne trouve rien (cas d'une
    # porteuse unique très large), tenter le radiomètre avant de conclure.
    if cfar_mode == "auto" and not carriers:
        radio_carriers, radio_info = detect_carriers_radiometer(
            f,
            psd,
            params,
            threshold_db=threshold_db,
            min_bandwidth_hz=min_bandwidth_hz,
            psd_segments=psd_segments,
            radiometer_sigma=radiometer_sigma,
            radiometer_min_snr_db=radiometer_min_snr_db,
            radiometer_max_bw_fraction=radiometer_max_bw_fraction,
            radiometer_bw_steps=radiometer_bw_steps,
            radiometer_quantile=radiometer_quantile,
        )
        if radio_carriers:
            radio_info["cfar"]["fallback_from"] = "auto"
            return radio_carriers, radio_info
    return carriers, info


# ---------------------------------------------------------------------------
# Sauvegarde et affichage
# ---------------------------------------------------------------------------

def _noise_floor_metadata(info: Dict[str, Any]) -> Dict[str, Any]:
    """Statistiques + courbe du plancher de bruit pour ``carriers.json``.

    La courbe est sous-échantillonnée à au plus 2048 points pour limiter la
    taille du JSON ; elle suit les ondulations lentes du plancher.
    """
    meta = dict(info.get("noise_floor", {}))
    f_nf = np.asarray(info.get("frequency_hz", []), dtype=float)
    level = np.asarray(info.get("noise_floor_db", []), dtype=float)
    if f_nf.size and f_nf.size == level.size:
        step = max(1, int(np.ceil(f_nf.size / 2048.0)))
        meta["frequency_hz"] = [float(v) for v in f_nf[::step]]
        meta["level_db"] = [float(v) for v in level[::step]]
        meta["n_points"] = int(len(meta["frequency_hz"]))
    return meta


def build_output(
    carriers: List[Dict[str, Any]],
    info: Dict[str, Any],
    params: Dict[str, Any],
    psd_meta: Dict[str, Any],
    signal_path: str,
    params_path: str,
) -> Dict[str, Any]:
    """Construit le contenu sérialisable de ``carriers.json``."""
    transponder = params.get("transponder", {})
    output = params.get("output", {})
    f0_hz = float(params.get("f0_hz", 0.0))
    iq_format = normalize_format(
        output.get("format") or params.get("format")
    )

    # Les fréquences internes restent en bande de base (offsets par rapport
    # à F0).  On ajoute leur équivalent RF absolu pour les rapports et les
    # figures, sans modifier les champs utilisés par la canalisation.
    carriers_out: List[Dict[str, Any]] = []
    for carrier in carriers:
        item = dict(carrier)
        item["center_freq_rf_hz"] = float(carrier["center_freq_hz"]) + f0_hz
        lo, hi = carrier["occupied_band_hz"]
        item["occupied_band_rf_hz"] = [
            float(lo) + f0_hz,
            float(hi) + f0_hz,
        ]
        carriers_out.append(item)

    return {
        "detector": "detect.py",
        "version": VERSION,
        "source": {
            "signal_file": os.path.basename(signal_path),
            "params_file": os.path.basename(params_path),
            "format": iq_format,
            "f0_hz": f0_hz,
            "sample_rate_hz": float(params.get("sample_rate_hz", 0.0)),
            "transponder_bandwidth_hz": float(transponder.get("bandwidth_hz", 0.0)),
            "duration_s": params.get("duration_s"),
            "n_samples": params.get("n_samples"),
            "n_samples_analyzed": params.get("n_samples_analyzed"),
            "scale": float(
                output.get("scale", output.get("full_scale", DEFAULT_FULL_SCALE))
            ),
            "full_scale": float(
                output.get("full_scale", DEFAULT_FULL_SCALE)
            ),
        },
        "spectrum": {
            "method": "Welch",
            "window": psd_meta["window"],
            "nperseg": psd_meta["nperseg"],
            "noverlap": psd_meta["noverlap"],
            "n_segments": psd_meta["n_segments"],
            "frequency_resolution_hz": psd_meta["frequency_resolution_hz"],
            "target_df_hz": psd_meta.get("target_df_hz"),
            "min_averages": psd_meta.get("min_averages"),
            "n_bins_in_band": info["n_bins_in_band"],
        },
        "detection": info["cfar"],
        "noise_floor": _noise_floor_metadata(info),
        "n_carriers": len(carriers_out),
        "carriers": carriers_out,
    }


def save_carriers(
    output_path: str,
    carriers: List[Dict[str, Any]],
    info: Dict[str, Any],
    params: Dict[str, Any],
    psd_meta: Dict[str, Any],
    signal_path: str,
    params_path: str,
) -> Dict[str, Any]:
    """Écrit ``carriers.json`` et retourne son contenu."""
    payload = build_output(
        carriers=carriers,
        info=info,
        params=params,
        psd_meta=psd_meta,
        signal_path=signal_path,
        params_path=params_path,
    )
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    return payload


def plot_detection(
    info: Dict[str, Any],
    carriers: List[Dict[str, Any]],
    params: Dict[str, Any],
    output_png: str,
    show: bool = True,
) -> None:
    """Trace la PSD, le plancher de bruit et les porteuses détectées."""
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    f0_hz = float(params.get("f0_hz", 0.0))
    f0_mhz = f0_hz / 1e6
    # La PSD est calculée en bande de base ; on ajoute F0 pour afficher
    # des fréquences RF absolues (F0 = 0 pour le simulateur).
    f_mhz = info["frequency_hz"] / 1e6 + f0_mhz
    psd_db = info["psd_db"]
    floor_db = info["noise_floor_db"]
    stat_db = info["statistic_db"]
    smooth_stat = info["smooth_statistic_db"]
    threshold = info["cfar"]["threshold_db"]
    band_bw_mhz = float(params["transponder"]["bandwidth_hz"]) / 1e6
    band_lo_mhz = f0_mhz - band_bw_mhz / 2.0
    band_hi_mhz = f0_mhz + band_bw_mhz / 2.0
    x_lo_mhz = f0_mhz - band_bw_mhz / 2.0 * 1.02
    x_hi_mhz = f0_mhz + band_bw_mhz / 2.0 * 1.02

    fig = plt.figure(figsize=(17.0, 9.0))
    gs = fig.add_gridspec(2, 1, height_ratios=[2.3, 1.0], hspace=0.10)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharex=ax1)

    # --- Panneau supérieur : PSD et porteuses -------------------------------
    ax1.plot(f_mhz, psd_db, color="#5b7db1", lw=0.8, label="PSD Welch")
    ax1.plot(f_mhz, floor_db, color="#d97706", lw=1.4, ls="--",
             label="Plancher de bruit (OS-CFAR)")

    colors = plt.get_cmap("tab20")
    handles: List[Patch] = []
    y_lo = float(np.percentile(psd_db, 1.0) - 6.0)
    y_hi = float(np.max(psd_db) + 7.0)
    for carrier in carriers:
        k = int(carrier["id"])
        color = colors(k % 20)
        lo, hi = carrier["occupied_band_hz"]
        lo_mhz = (lo + f0_hz) / 1e6
        hi_mhz = (hi + f0_hz) / 1e6
        fc_mhz = (carrier["center_freq_hz"] + f0_hz) / 1e6
        bw_mhz = carrier["bandwidth_hz"] / 1e6
        snr = carrier["snr_db"]

        ax1.axvspan(lo_mhz, hi_mhz, color=color, alpha=0.16, lw=0)
        # Pas de trait vertical au centre : il serait confondu avec une
        # raie spectrale.  La bande colorée et l'étiquette #id suffisent.

        peak_idx = np.argmin(np.abs(info["frequency_hz"] - carrier["center_freq_hz"]))
        y_text = min(float(psd_db[peak_idx]) + 1.8 + (k % 2) * 1.8, y_hi - 1.0)
        ax1.annotate(
            f"#{k}",
            xy=(fc_mhz, y_text),
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
            color=color,
        )
        handles.append(
            Patch(
                facecolor=color,
                alpha=0.35,
                edgecolor=color,
                label=(
                    f"#{k}  fc={fc_mhz:8.3f} MHz  B={bw_mhz:6.3f} MHz  "
                    f"SNR={snr:5.2f} dB"
                ),
            )
        )

    ax1.axvline(band_lo_mhz, color="k", lw=0.8, ls=":")
    ax1.axvline(band_hi_mhz, color="k", lw=0.8, ls=":")
    ax1.set_xlim(x_lo_mhz, x_hi_mhz)
    ax1.set_ylim(y_lo, y_hi)
    ax1.set_ylabel("Densité spectrale (dB/Hz)")
    ax1.set_title(
        f"Détection CFAR des porteuses — {len(carriers)} porteuse(s) détectée(s)",
        fontsize=13,
        fontweight="bold",
    )
    ax1.grid(alpha=0.25)
    ax1.tick_params(labelbottom=False)

    # Légende à droite, avec une entrée par porteuse.
    legend1 = ax1.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(1.005, 1.0),
        fontsize=7.6,
        framealpha=0.92,
        title="Porteuses détectées",
        title_fontsize=8.5,
    )
    ax1.add_artist(legend1)
    # Pas de légende PSD/CFAR : elle alourdit l'affichage spectral.

    # --- Panneau inférieur : statistique CFAR -------------------------------
    ax2.plot(f_mhz, stat_db, color="#9ca3af", lw=0.7, label="D = PSD − plancher")
    ax2.plot(f_mhz, smooth_stat, color="#1d4ed8", lw=1.0, label="D lissée")
    ax2.axhline(threshold, color="#dc2626", lw=1.2, ls="--",
                label=f"Seuil CFAR = {threshold:.2f} dB")
    if info["peaks"].size:
        peak_f = info["frequency_hz"][info["peaks"]] / 1e6 + f0_mhz
        ax2.plot(peak_f, smooth_stat[info["peaks"]], "v", color="#111827",
                 ms=5, label="Pics détectés")
    ax2.set_xlabel(
        "Fréquence RF (MHz)" if f0_hz != 0.0 else "Fréquence (MHz)"
    )
    ax2.set_ylabel("Statistique CFAR D (dB)")
    ax2.set_xlim(x_lo_mhz, x_hi_mhz)
    ax2.set_ylim(
        min(-2.0, float(np.percentile(stat_db, 1.0)) - 1.0),
        max(threshold + 2.0, float(np.max(smooth_stat)) + 2.0),
    )
    ax2.grid(alpha=0.25)
    # Pas de légende sur le panneau CFAR non plus.

    fig.subplots_adjust(left=0.065, right=0.73, top=0.94, bottom=0.075)
    fig.savefig(output_png, dpi=150)
    print(f"[figure] Spectre de détection enregistré dans {output_png}")

    if show:
        try:
            plt.show()
        except Exception as exc:  # environnement graphique indisponible
            print(f"[figure] Affichage interactif indisponible : {exc}")
    plt.close(fig)


def print_summary(
    carriers: List[Dict[str, Any]],
    info: Dict[str, Any],
    params: Dict[str, Any],
    psd_meta: Dict[str, Any],
    output_path: str,
    plot_path: str,
) -> None:
    """Affiche un tableau récapitulatif des porteuses détectées."""
    fs = float(params.get("sample_rate_hz", 0.0))
    f0 = float(params.get("f0_hz", 0.0))
    band_bw = float(params["transponder"]["bandwidth_hz"])
    output = params.get("output", {})
    iq_format = normalize_format(output.get("format") or params.get("format"))
    print()
    print("Détection CFAR terminée")
    print(f"  F0 (centre RF)      : {f0/1e6:10.3f} MHz")
    print(f"  Fs                  : {fs/1e6:10.3f} MHz")
    print(f"  Format I/Q          : {iq_format}")
    print(f"  Bande transpondeur  : {band_bw/1e6:10.3f} MHz")
    print(
        f"  Résolution PSD      : {psd_meta['frequency_resolution_hz']/1e3:10.3f} kHz "
        f"(nperseg={psd_meta['nperseg']}, {psd_meta['n_segments']} moyennes)"
    )
    nf = info["noise_floor"]
    print(
        f"  Plancher de bruit   : {nf['median_psd_db']:10.2f} dB/Hz "
        f"(ondulation estimée {nf['ripple_pp_db']:.2f} dB crête-à-crête)"
    )
    cfar_info = info["cfar"]
    print(
        f"  Seuil CFAR          : {cfar_info['threshold_db']:10.2f} dB "
        f"({cfar_info.get('method', 'OS-CFAR')}, "
        f"percentile {cfar_info['percentile']:.0f} %, "
        f"fenêtre {cfar_info.get('effective_window_hz', cfar_info['window_hz'])/1e6:.1f} MHz)"
    )
    if cfar_info.get("mode") == "auto":
        print(
            f"  Masque occupation   : "
            f"{100.0 * cfar_info.get('mask_fraction', 0.0):10.1f} % "
            f"(fusion creux ≤ {cfar_info.get('merge_dip_db', 0.0):.1f} dB "
            f"sous le pic fort)"
        )
    elif cfar_info.get("mode") == "radiometer":
        print(
            f"  Radiomètre          : seuil "
            f"{cfar_info.get('radiometer_sigma', 0.0):.1f} σ, "
            f"SNR intégré ≥ "
            f"{cfar_info.get('radiometer_min_snr_db', 0.0):.1f} dB, "
            f"plancher {cfar_info.get('floor_source', '?')}"
        )
    n_limited = int(cfar_info.get("n_resolution_limited", 0))
    print(f"  Porteuses détectées : {len(carriers):10d}")
    if n_limited:
        limit_bw = cfar_info.get("resolution_limit_bandwidth_hz", 0.0)
        print(
            f"  Résolution limitée  : {n_limited:10d} "
            f"(bande ≤ {limit_bw/1e3:.2f} kHz, soit "
            f"{RESOLUTION_LIMIT_BANDWIDTH_FACTOR:g} × df)"
        )
    else:
        print(
            f"  Résolution         : {'non limitante':>10s} "
            f"(bande minimale publiée = "
            f"{cfar_info.get('effective_min_bandwidth_hz', 0.0)/1e3:.2f} kHz)"
        )
    print()
    if carriers:
        print(
            "  #    Fc RF (MHz)   B (MHz)   SNR (dB)   Support RF (MHz)       "
            "Marge CFAR (dB)"
        )
        print("-" * 84)
        for carrier in carriers:
            lo, hi = carrier["occupied_band_hz"]
            fc_rf = carrier.get("center_freq_rf_hz", carrier["center_freq_hz"] + f0)
            print(
                f"{carrier['id']:3d} "
                f"{fc_rf/1e6:12.4f} "
                f"{carrier['bandwidth_hz']/1e6:9.4f} "
                f"{carrier['snr_db']:10.2f}   "
                f"[{(lo+f0)/1e6:8.4f}, {(hi+f0)/1e6:8.4f}] "
                f"{carrier['cfar_margin_db']:12.2f}"
            )
    else:
        print("  Aucune porteuse détectée.")
    print()
    print(f"Fichiers générés : {output_path}, {plot_path}")


# ---------------------------------------------------------------------------
# Interface en ligne de commande
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Détection des porteuses d'un signal de transpondeur satellite "
            "(signal.bin + acquisition.json), par CFAR (défaut) ou par "
            "U-Net 1D (--detector unet)."
        )
    )
    parser.add_argument("--signal", default=None,
                        help=(
                            "Fichier I/Q entrelacé ; à défaut, celui indiqué "
                            "par le descripteur d'acquisition."
                        ))
    parser.add_argument("--descriptor", default=None,
                        help=(
                            "Descripteur d'acquisition JSON (F0, Fs) "
                            f"(défaut : {DEFAULT_DESCRIPTOR} si présent)."
                        ))
    parser.add_argument("--params", default=None,
                        help=(
                            "Ancien fichier signal_params.json de simulation "
                            "(rétrocompatible ; priorité au descripteur)."
                        ))
    parser.add_argument("--detector",
                        choices=("cfar", "unet"),
                        default="cfar",
                        help=(
                            "Détecteur à utiliser : cfar (défaut) ou unet "
                            "(U-Net 1D du dépôt RF_ML_detection, PyTorch "
                            "requis)."
                        ))
    parser.add_argument("--output", default=DEFAULT_OUTPUT,
                        help=f"Fichier JSON de sortie (défaut : {DEFAULT_OUTPUT})")
    parser.add_argument("--plot", default=DEFAULT_PLOT,
                        help=f"Figure de sortie (défaut : {DEFAULT_PLOT})")
    parser.add_argument("--nperseg", type=int, default=None,
                        help=(
                            "Longueur de segment Welch (défaut : automatique "
                            "pour viser --target-df-hz)"
                        ))
    parser.add_argument("--target-df-hz", type=float, default=TARGET_DF_HZ,
                        help=(
                            "Résolution fréquentielle visée pour la PSD de "
                            "Welch, en Hz "
                            f"(défaut : {TARGET_DF_HZ:g} Hz). Une valeur "
                            "plus faible affine la PSD, au prix du nombre "
                            "de moyennes."
                        ))
    parser.add_argument("--psd-min-averages", type=int,
                        default=DEFAULT_PSD_MIN_AVERAGES,
                        help=(
                            "Nombre minimal de segments Welch (moyennes) "
                            "lors du choix automatique de nperseg "
                            f"(défaut : {DEFAULT_PSD_MIN_AVERAGES}). "
                            "Plus la cible est fine, moins il reste de "
                            "moyennes pour stabiliser le plancher."
                        ))
    parser.add_argument("--min-peak-distance-hz", type=float,
                        default=DEFAULT_MIN_PEAK_DISTANCE_HZ,
                        help=(
                            "Distance minimale entre deux pics, en Hz "
                            f"(défaut : {DEFAULT_MIN_PEAK_DISTANCE_HZ/1e3:g} kHz). "
                            "0 = limite de résolution (2 bins), nécessaire "
                            "pour séparer des porteuses étroites accolées."
                        ))
    parser.add_argument("--min-bandwidth-hz", type=float,
                        default=DEFAULT_MIN_BANDWIDTH_HZ,
                        help=(
                            "Largeur minimale publiée d'une porteuse, en Hz "
                            f"(défaut : {DEFAULT_MIN_BANDWIDTH_HZ/1e3:g} kHz). "
                            "La résolution impose toutefois au moins 2 bins ; "
                            "abaisser cette valeur permet de publier des "
                            "raies étroites."
                        ))
    parser.add_argument("--threshold-db", type=float, default=DEFAULT_THRESHOLD_DB,
                        help=f"Seuil CFAR en dB (défaut : {DEFAULT_THRESHOLD_DB})")
    parser.add_argument("--cfar-mode",
                        choices=("auto", "radiometer", "fixed"),
                        default=DEFAULT_CFAR_MODE,
                        help=(
                            "Mode de détection : auto = masque d'occupation "
                            "et plancher multi-passes (défaut), radiometer = "
                            "plancher global et intégration multi-échelles "
                            "(porteuses très larges / faibles SNR), fixed = "
                            "ancienne fenêtre fixe."
                        ))
    parser.add_argument("--cfar-percentile", type=float,
                        default=DEFAULT_CFAR_PERCENTILE,
                        help=f"Percentile OS-CFAR (défaut : {DEFAULT_CFAR_PERCENTILE})")
    parser.add_argument("--cfar-window-mhz", type=float, default=None,
                        help="Fenêtre CFAR en MHz (défaut : min(8, 0.35*BW))")
    parser.add_argument("--coarse-threshold-db", type=float,
                        default=DEFAULT_COARSE_THRESHOLD_DB,
                        help=(
                            "Seuil de la passe grossière en mode auto "
                            f"(défaut : {DEFAULT_COARSE_THRESHOLD_DB})"
                        ))
    parser.add_argument("--merge-dip-db", type=float,
                        default=DEFAULT_MERGE_DIP_DB,
                        help=(
                            "Creux maximal sous le plus fort des deux pics "
                            "pour les fusionner "
                            f"(défaut : {DEFAULT_MERGE_DIP_DB} dB)"
                        ))
    parser.add_argument("--merge-max-gap-ratio", type=float,
                        default=DEFAULT_MERGE_MAX_GAP_RATIO,
                        help=(
                            "Largeur maximale du creux, en fraction de la "
                            "plus petite largeur de support, pour fusionner "
                            f"(défaut : {DEFAULT_MERGE_MAX_GAP_RATIO})"
                        ))
    parser.add_argument("--radiometer-sigma", type=float,
                        default=DEFAULT_RADIOMETER_SIGMA,
                        help=(
                            "Seuil de signification du radiomètre en sigmas "
                            f"(défaut : {DEFAULT_RADIOMETER_SIGMA:g})"
                        ))
    parser.add_argument("--radiometer-min-snr-db", type=float,
                        default=DEFAULT_RADIOMETER_MIN_SNR_DB,
                        help=(
                            "SNR intégré minimal du radiomètre en dB "
                            f"(défaut : {DEFAULT_RADIOMETER_MIN_SNR_DB:g})"
                        ))
    parser.add_argument("--radiometer-max-bw-fraction", type=float,
                        default=DEFAULT_RADIOMETER_MAX_BW_FRACTION,
                        help=(
                            "Largeur maximale explorée par le radiomètre, "
                            "en fraction de la bande "
                            f"(défaut : {DEFAULT_RADIOMETER_MAX_BW_FRACTION:g})"
                        ))
    parser.add_argument("--prominence-db", type=float, default=DEFAULT_PROMINENCE_DB,
                        help=f"Proéminence minimale des pics (défaut : {DEFAULT_PROMINENCE_DB})")
    parser.add_argument("--edge-drop-db", type=float, default=DEFAULT_EDGE_DROP_DB,
                        help=f"Descente sous le pic pour les bords (défaut : {DEFAULT_EDGE_DROP_DB})")
    parser.add_argument("--edge-floor-db", type=float, default=DEFAULT_EDGE_FLOOR_DB,
                        help=f"Niveau minimal des bords (défaut : {DEFAULT_EDGE_FLOOR_DB})")
    parser.add_argument("--no-refine", action="store_true",
                        help="Désactive le raffinement du plancher de bruit")

    unet = parser.add_argument_group(
        "Détection U-Net 1D (optionnelle, --detector unet)"
    )
    unet.add_argument("--unet-repo", default=None,
                      help=(
                          "Répertoire du dépôt RF_ML_detection "
                          "(défaut : ../RF_ML_detection ou variable "
                          "RF_ML_DETECTION_DIR)."
                      ))
    unet.add_argument("--unet-checkpoint", default=None,
                      help=(
                          "Checkpoint .pt du U-Net (défaut : "
                          "<repo>/runs/unet_2500/best.pt, puis unet_3500, "
                          "unet_2000, unet_4500, unet)."
                      ))
    unet.add_argument("--unet-threshold", type=float, default=None,
                      help=(
                          "Seuil de probabilité du masque "
                          "(défaut : postprocess.threshold du checkpoint)."
                      ))
    unet.add_argument("--unet-min-interval-bins", type=int, default=None,
                      help=(
                          "Largeur minimale d'un intervalle en bins "
                          "(défaut : postprocess.min_interval_bins)."
                      ))
    unet.add_argument("--unet-max-hole-bins", type=int, default=None,
                      help=(
                          "Trou maximal comblé dans un intervalle, en bins "
                          "(défaut : postprocess.max_hole_bins)."
                      ))
    unet.add_argument("--unet-min-snr-db", type=float, default=0.0,
                      help=(
                          "SNR minimal d'une porteuse U-Net conservée "
                          "(défaut : 0 dB ; rejette les intervalles de bruit)."
                      ))
    unet.add_argument("--unet-device", default="auto",
                      metavar="auto|cpu|cuda[:N]",
                      help="Périphérique d'inférence (défaut : auto).")
    unet.add_argument("--unet-nperseg", type=int, default=8192,
                      help=(
                          "Longueur FFT de la PSD U-Net pour une acquisition "
                          "IQ (défaut : 8192, comme à l'entraînement)."
                      ))
    unet.add_argument("--unet-max-segments", type=int, default=256,
                      help=(
                          "Nombre maximal de segments moyennés pour la PSD "
                          "U-Net (défaut : 256)."
                      ))
    unet.add_argument("--unet-refine-edges",
                      dest="unet_refine_edges",
                      action="store_true",
                      default=True,
                      help=(
                          "Affine les intervalles U-Net sur les fronts de la "
                          "PSD pour la canalisation/l'analyse (défaut). Les "
                          "intervalles bruts restent dans le JSON."
                      ))
    unet.add_argument("--no-unet-refine-edges",
                      dest="unet_refine_edges",
                      action="store_false",
                      help="Conserve le masque U-Net brut, sans affinage PSD.")

    parser.add_argument("--no-show", action="store_true",
                        help="N'affiche pas la figure (mode sans écran)")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.detector == "cfar":
        if args.target_df_hz <= 0.0:
            print("[erreur] --target-df-hz doit être strictement positif.", file=sys.stderr)
            return 2
        if args.psd_min_averages < 1:
            print("[erreur] --psd-min-averages doit être ≥ 1.", file=sys.stderr)
            return 2
        if args.min_peak_distance_hz < 0.0:
            print("[erreur] --min-peak-distance-hz doit être ≥ 0.", file=sys.stderr)
            return 2
        if args.min_bandwidth_hz <= 0.0:
            print("[erreur] --min-bandwidth-hz doit être > 0.", file=sys.stderr)
            return 2
    else:
        if args.unet_nperseg < 256:
            print("[erreur] --unet-nperseg doit être ≥ 256.", file=sys.stderr)
            return 2
        if args.unet_max_segments < 1:
            print("[erreur] --unet-max-segments doit être ≥ 1.", file=sys.stderr)
            return 2
        if args.unet_threshold is not None and not (
            0.0 <= args.unet_threshold <= 1.0
        ):
            print(
                "[erreur] --unet-threshold doit être dans [0, 1].",
                file=sys.stderr,
            )
            return 2
        if (
            args.unet_min_interval_bins is not None
            and args.unet_min_interval_bins < 1
        ):
            print(
                "[erreur] --unet-min-interval-bins doit être ≥ 1.",
                file=sys.stderr,
            )
            return 2
        if (
            args.unet_max_hole_bins is not None
            and args.unet_max_hole_bins < 0
        ):
            print(
                "[erreur] --unet-max-hole-bins doit être ≥ 0.",
                file=sys.stderr,
            )
            return 2

    params_path = args.descriptor or args.params
    if params_path is None:
        params_path = (
            DEFAULT_DESCRIPTOR
            if os.path.isfile(DEFAULT_DESCRIPTOR)
            else DEFAULT_PARAMS
        )

    try:
        # Résout le fichier I/Q depuis le descripteur s'il n'est pas fourni.
        probe = load_acquisition(params_path)
        signal_path = resolve_signal_path(
            args.signal
            or probe.get("signal_file")
            or probe.get("output", {}).get("file")
            or DEFAULT_SIGNAL,
            params_path,
        )
        x, params = load_signal(signal_path, params_path)
        params["n_samples_analyzed"] = int(x.size)

        if args.detector == "unet":
            from unet_detector import (
                detect_unet_payload,
                plot_unet_detection,
                print_unet_summary,
                write_payload,
            )

            payload, freq_unet, psd_unet, probability = detect_unet_payload(
                x,
                params,
                repo=args.unet_repo,
                checkpoint=args.unet_checkpoint,
                threshold=args.unet_threshold,
                min_interval_bins=args.unet_min_interval_bins,
                max_hole_bins=args.unet_max_hole_bins,
                device=args.unet_device,
                nperseg=args.unet_nperseg,
                max_segments=args.unet_max_segments,
                signal_path=signal_path,
                params_path=params_path,
                refine_edges=args.unet_refine_edges,
                min_snr_db=args.unet_min_snr_db,
            )
            write_payload(payload, args.output)
            plot_unet_detection(
                freq_unet,
                psd_unet,
                probability,
                payload,
                params,
                output_png=args.plot,
                show=not args.no_show,
            )
            print_unet_summary(payload, args.output, args.plot)
            return 0

        f, psd, psd_meta = compute_psd(
            x,
            float(params["sample_rate_hz"]),
            args.nperseg,
            target_df_hz=args.target_df_hz,
            min_averages=args.psd_min_averages,
        )

        cfar_window = (
            None if args.cfar_window_mhz is None
            else float(args.cfar_window_mhz) * 1e6
        )
        carriers, info = detect_carriers(
            f,
            psd,
            params,
            threshold_db=args.threshold_db,
            cfar_mode=args.cfar_mode,
            cfar_percentile=args.cfar_percentile,
            cfar_window_hz=cfar_window,
            coarse_threshold_db=args.coarse_threshold_db,
            merge_dip_db=args.merge_dip_db,
            merge_max_gap_ratio=args.merge_max_gap_ratio,
            prominence_db=args.prominence_db,
            edge_drop_db=args.edge_drop_db,
            edge_floor_db=args.edge_floor_db,
            refine=not args.no_refine,
            min_bandwidth_hz=args.min_bandwidth_hz,
            min_peak_distance_hz=args.min_peak_distance_hz,
            psd_segments=int(psd_meta["n_segments"]),
            radiometer_sigma=args.radiometer_sigma,
            radiometer_min_snr_db=args.radiometer_min_snr_db,
            radiometer_max_bw_fraction=args.radiometer_max_bw_fraction,
        )

        save_carriers(
            output_path=args.output,
            carriers=carriers,
            info=info,
            params=params,
            psd_meta=psd_meta,
            signal_path=signal_path,
            params_path=params_path,
        )
        plot_detection(
            info=info,
            carriers=carriers,
            params=params,
            output_png=args.plot,
            show=not args.no_show,
        )
        print_summary(
            carriers=carriers,
            info=info,
            params=params,
            psd_meta=psd_meta,
            output_path=args.output,
            plot_path=args.plot,
        )
    except Exception as exc:
        print(f"[erreur] {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
