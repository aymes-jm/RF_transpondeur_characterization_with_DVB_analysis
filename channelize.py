#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
channelize.py
=============

Canalisation des porteuses détectées dans un signal de transpondeur.

À partir de ``carriers.json`` (produit par ``detect.py``), le script :

  1. lit le signal I/Q global ``signal.bin`` ;
  2. pour chaque porteuse, extrait son support fréquentiel par un filtre
     passe-bande idéal réalisé dans le domaine fréquentiel (FFT), puis la
     ramène en bande de base ;
  3. décime le signal avec un facteur entier choisi pour que la nouvelle
     fréquence d'échantillonnage soit juste au-dessus de la bande occupée
     (suréchantillonnage de 2,5 par défaut).  Ce facteur plus élevé que
     le strict nécessaire complexe permet d'éviter le repliement des
     statistiques réelles ``Re(y)^2`` et ``Im(y)^2`` utilisées par
     ``analyze.py`` pour estimer ``Rs`` en OQPSK ;
  4. écrit les échantillons I/Q de chaque porteuse dans un fichier
     ``carrier_XX.bin`` **float32 little-endian entrelacé I/Q**
     (``complex64``).  Le signal d'entrée est converti une seule fois en
     flottants, puis reste en flottants dans toutes les étapes suivantes :
     aucune requantification int16 n'est effectuée ;
  5. enrichit ``carriers.json`` avec, pour chaque porteuse, le nom du
     fichier IQ et la fréquence d'échantillonnage de ces IQ, ainsi que
     quelques métadonnées utiles (facteur de décimation, format, nombre
     d'échantillons, etc.).

Le signal global d'entrée peut être en ``int16_le`` ou en ``float32_le``
(format lu dans le descripteur d'acquisition).

Exemple
-------
    python3 channelize.py
    python3 channelize.py --carriers carriers.json --outdir channels
    python3 channelize.py --oversampling 2.5 --no-plot

Le module peut aussi être importé :

    from channelize import load_carriers, channelize_carriers
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.fft import fft, fftfreq, fftshift, ifft
from scipy.ndimage import gaussian_filter1d
from scipy.signal import welch

from acquisition import (
    DEFAULT_FORMAT,
    DEFAULT_FULL_SCALE,
    FORMAT_FLOAT32,
    enforce_declared_samples,
    load_acquisition,
    read_iq_file,
    write_iq_file,
)

try:  # scipy >= 1.4
    from scipy.fft import next_fast_len
except Exception:  # pragma: no cover
    next_fast_len = None  # type: ignore

# ---------------------------------------------------------------------------
# Constantes et valeurs par défaut
# ---------------------------------------------------------------------------

VERSION = "1.0"

DEFAULT_CARRIERS = "carriers.json"
DEFAULT_OUTDIR = "channels"
DEFAULT_PLOT = "channels.png"
DEFAULT_OVERSAMPLING = 2.50
DEFAULT_OUTPUT_FORMAT = FORMAT_FLOAT32
# Marge du filtre de canal par rapport à la bande occupée détectée.
# Elle évite de tronquer une porteuse large lorsque l'estimation de bande
# est légèrement sous-estimée, ce qui biaiserait ensuite le CFO et le Rs.
DEFAULT_FILTER_MARGIN = 0.10
MIN_FILTER_MARGIN_HZ = 0.10e6
MIN_OUTPUT_SAMPLES = 16

# --- Raffinement du support et gestion des porteuses adjacentes (P4) -------
# La PSD de raffinement est calculée par Welch avec un segment assez long
# pour résoudre les porteuses étroites (125 kHz) sans retomber sur la
# résolution grossière du détecteur.
REFINE_PSD_NPERSEG = 1 << 17
REFINE_EDGE_DB = 1.25          # bord = plancher + 1,25 dB (cf. detect.py)
REFINE_MIN_PLATEAU_DB = 12.0   # SNR de plateau minimal pour se fier au bord
REFINE_SIGMA_FRACTION = 0.004  # lissage = 0,4 % de la largeur détectée
REFINE_MIN_BW_RATIO = 0.50     # un raffinement trop étroit est rejeté
REFINE_MAX_BW_RATIO = 1.15     # ... ou trop large
REFINE_MAX_CENTER_SHIFT = 0.25  # décalage de centre maximal (fraction de B)
NEIGHBOR_GUARD_FRACTION = 0.02  # garde relative avant le bord du voisin
NEIGHBOR_MIN_GUARD_BINS = 2

EPS = 1e-30


# ---------------------------------------------------------------------------
# Lecture du JSON et résolution des chemins
# ---------------------------------------------------------------------------

def load_carriers(path: str = DEFAULT_CARRIERS) -> Dict[str, Any]:
    """Charge le fichier ``carriers.json``."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Fichier de détection introuvable : {path}")
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if "carriers" not in data or not isinstance(data["carriers"], list):
        raise ValueError("Le fichier carriers.json ne contient pas de liste 'carriers'.")
    return data


def _resolve_path(base_dir: str, path: Optional[str]) -> Optional[str]:
    """Résout un chemin relatif par rapport au répertoire de carriers.json."""
    if not path:
        return None
    if os.path.isabs(path):
        return path
    candidate = os.path.join(base_dir, path)
    if os.path.exists(candidate):
        return candidate
    # Repli : chemin relatif au répertoire courant.
    if os.path.exists(path):
        return os.path.abspath(path)
    return candidate


def _relpath_for_json(path: str, base_dir: str) -> str:
    """Retourne un chemin relatif portable pour le JSON."""
    try:
        rel = os.path.relpath(os.path.abspath(path), start=os.path.abspath(base_dir))
    except ValueError:  # lecteurs différents sous Windows
        rel = os.path.abspath(path)
    return rel.replace(os.sep, "/")


# ---------------------------------------------------------------------------
# Lecture du signal global
# ---------------------------------------------------------------------------

def load_signal(
    path: str,
    format: Optional[str] = None,
    *,
    scale: Optional[float] = None,
    full_scale: Optional[float] = None,
) -> np.ndarray:
    """Lit le signal global et le retourne en valeurs complexes flottantes.

    ``format`` vaut ``int16_le`` ou ``float32_le`` ; ``scale`` est le
    facteur de normalisation associé (pleine échelle int16 ou ``1.0`` pour
    les flottants).  La conversion en flottants est faite **une seule
    fois** ici : les canaux sont ensuite écrits en float32.
    """
    return read_iq_file(path, format, scale=scale, full_scale=full_scale)


def _next_fast_len(n: int) -> int:
    """Retourne une longueur FFT rapide proche de ``n``."""
    if next_fast_len is None:
        return n
    try:
        return int(next_fast_len(n))
    except Exception:  # pragma: no cover
        return n


# ---------------------------------------------------------------------------
# Canalisation d'une porteuse
# ---------------------------------------------------------------------------

def choose_decimation(
    fs: float,
    bandwidth_hz: float,
    oversampling: float,
) -> Tuple[int, float]:
    """Choisit le facteur de décimation entier et la fréquence de sortie.

    On veut ``Fs_ch = fs / D >= oversampling * B`` avec ``D`` entier le
    plus grand possible.  La fréquence obtenue est donc légèrement
    supérieure à la valeur strictement nécessaire, ce qui laisse une
    marge pour la transition du filtre et pour l'analyse ultérieure.
    """
    if bandwidth_hz <= 0.0:
        raise ValueError("Bande passante de porteuse invalide.")
    if oversampling < 1.0:
        raise ValueError("Le suréchantillonnage doit être supérieur ou égal à 1.")

    # On vise Fs_ch ~= oversampling * B.  L'arrondi donne un débit plus
    # proche de la cible qu'un plancher, tout en conservant une marge
    # d'au moins 5 % au-dessus de la bande occupée.
    target = oversampling * bandwidth_hz
    D = max(1, int(round(fs / target)))
    while D > 1 and fs / D < 1.05 * bandwidth_hz:
        D -= 1
    return D, fs / D


def channelize_one(
    spectrum_shifted: np.ndarray,
    freqs_shifted: np.ndarray,
    n_fft: int,
    n_input_samples: int,
    fs: float,
    center_freq_hz: float,
    bandwidth_hz: float,
    oversampling: float = DEFAULT_OVERSAMPLING,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Extrait une porteuse par filtrage FFT et la décime.

    Retourne ``(y, meta)`` où ``y`` est le signal complexe en bande de
    base, exprimé dans les mêmes unités que le signal d'entrée (unités
    int16 non divisées par l'échelle).
    """
    if n_fft <= 0:
        raise ValueError("Longueur FFT invalide.")
    df_in = fs / n_fft

    D, fs_ch = choose_decimation(fs, bandwidth_hz, oversampling)
    M = n_fft // D
    if M < MIN_OUTPUT_SAMPLES:
        raise ValueError(
            f"Décimation trop forte pour la porteuse à {center_freq_hz/1e6:.3f} MHz : "
            f"seulement {M} échantillons de sortie."
        )
    M_trim = min(M, max(MIN_OUTPUT_SAMPLES, int(round(n_input_samples / D))))

    # Sélection de la bande [fc - B/2, fc + B/2] dans le spectre centré.
    half_bin_count = int(np.ceil((bandwidth_hz / 2.0) / df_in))
    half_bin_count = max(1, half_bin_count)
    center_bin = int(np.argmin(np.abs(freqs_shifted - center_freq_hz)))
    lo = max(0, center_bin - half_bin_count)
    hi = min(n_fft, center_bin + half_bin_count + 1)
    if hi - lo < 3:
        raise ValueError(
            f"Bande trop étroite ou hors spectre pour la porteuse à "
            f"{center_freq_hz/1e6:.3f} MHz."
        )

    band = spectrum_shifted[lo:hi]
    relative_bins = np.arange(lo, hi, dtype=np.int64) - center_bin

    # Correspondance des bins d'entrée vers les bins de sortie.
    # m = (k - kc) * D * M / N   (dérivé de exp(j2π k qD/N) = exp(j2π m q/M))
    m = np.rint(relative_bins.astype(np.float64) * D * M / n_fft).astype(np.int64)

    out_spectrum = np.zeros(M, dtype=np.complex128)
    np.add.at(out_spectrum, m % M, band)

    # IFFT avec conservation de l'amplitude.
    y = ifft(out_spectrum) * (M / n_fft)

    # Correction fine du décalage résiduel entre fc et le bin central.
    residual_hz = float(center_freq_hz - freqs_shifted[center_bin])
    if abs(residual_hz) > 1e-9:
        q = np.arange(M, dtype=np.float64)
        y *= np.exp(-1j * 2.0 * np.pi * residual_hz * q / fs_ch)

    y = np.ascontiguousarray(y[:M_trim])

    meta = {
        "decimation_factor": int(D),
        "iq_sample_rate_hz": float(fs_ch),
        "iq_n_samples": int(y.size),
        "channel_filter_bandwidth_hz": float(bandwidth_hz),
        "channel_oversampling": float(fs_ch / bandwidth_hz),
        "frequency_residual_hz": residual_hz,
        "spectrum_bins": int(hi - lo),
        "fft_length": int(n_fft),
    }
    return y, meta


# ---------------------------------------------------------------------------
# Écriture des IQ de canal
# ---------------------------------------------------------------------------

def write_channel_iq(path: str, y: np.ndarray) -> float:
    """Écrit un canal en float32 entrelacé I/Q little-endian.

    Le canal est déjà en unités flottantes normalisées ; aucune
    requantification n'est faite.  Retourne le facteur d'échelle associé
    (toujours ``1.0``).
    """
    if y.size == 0:
        raise ValueError("Canal vide : impossible d'écrire les IQ.")
    return write_iq_file(path, y, FORMAT_FLOAT32)


# ---------------------------------------------------------------------------
# Raffinement du support et voisinage (P4)
# ---------------------------------------------------------------------------

def _refinement_psd(
    x: np.ndarray,
    fs: float,
) -> Optional[Tuple[np.ndarray, np.ndarray, int]]:
    """PSD de Welch dédiée au raffinement des bords de support.

    Une longueur de segment de ``2**17`` échantillons donne une résolution
    de 712 Hz à 93,33 MHz, suffisante pour un canal de 100 kHz, tout en
    moyennant suffisamment de segments pour réduire la variance.
    """
    n = int(x.size)
    if n < 64:
        return None
    nperseg = min(n, REFINE_PSD_NPERSEG)
    if nperseg % 2:
        nperseg -= 1
    nperseg = max(64, nperseg)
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
    psd = np.maximum(psd[order], EPS)
    return f, psd, nperseg


def _psd_noise_level(
    psd: np.ndarray,
    f: np.ndarray,
    carriers: List[Dict[str, Any]],
    df: float,
) -> float:
    """Médiane de la PSD hors des supports détectés.

    Sert de repli lorsque ``noise_psd_db`` est absent d'une porteuse.
    """
    mask = np.ones(f.size, dtype=bool)
    guard = max(5.0 * df, 1.0)
    for carrier in carriers:
        fc = float(carrier.get("center_freq_hz", 0.0))
        bw = float(carrier.get("bandwidth_hz", 0.0))
        if bw <= 0.0:
            continue
        half = 0.5 * bw + max(0.10 * bw, guard)
        mask &= ~((f >= fc - half) & (f <= fc + half))
    if not np.any(mask):
        return float(np.median(psd))
    return float(np.median(psd[mask]))


def _carrier_noise_level(
    carrier: Dict[str, Any],
    fallback: float,
) -> float:
    """Plancher de bruit linéaire d'une porteuse (PSD)."""
    noise_db = carrier.get("noise_psd_db")
    if noise_db is None:
        return float(fallback)
    try:
        noise_db = float(noise_db)
    except (TypeError, ValueError):
        return float(fallback)
    if not np.isfinite(noise_db):
        return float(fallback)
    return float(10.0 ** (noise_db / 10.0))


def _crossing(
    f: np.ndarray,
    power: np.ndarray,
    anchor: int,
    direction: int,
    level: float,
) -> Optional[float]:
    """Premier franchissement de ``level`` depuis ``anchor``.

    ``direction`` vaut ``-1`` (vers les basses fréquences) ou ``+1``.
    L'abscisse est interpolée linéairement entre les deux bins encadrant
    le franchissement.
    """
    i = int(anchor)
    i_next = i + direction
    while 0 <= i_next < power.size:
        if power[i_next] <= level:
            denom = power[i] - power[i_next]
            if abs(denom) <= EPS:
                return float(f[i_next])
            frac = (power[i] - level) / denom
            frac = float(np.clip(frac, 0.0, 1.0))
            return float(f[i] + frac * (f[i_next] - f[i]))
        i = i_next
        i_next = i + direction
    return None


def refine_carrier_support(
    carrier: Dict[str, Any],
    carriers: List[Dict[str, Any]],
    f: np.ndarray,
    psd: np.ndarray,
    fallback_noise: float,
) -> Dict[str, Any]:
    """Raffine le support d'une porteuse sur la PSD de raffinement.

    Le bord est défini comme le point où la PSD lissée retombe à
    ``plancher + 1,25 dB``, soit le même critère que ``detect.py`` mais
    avec une résolution et un moyennage supérieurs.  La recherche est
    bornée par les bords rapprochés des porteuses voisines, ce qui évite
    d'attribuer à une porteuse le signal de sa voisine.

    Retourne un dictionnaire avec ``bandwidth_refined_hz``,
    ``center_refined_hz``, ``reliable`` et les indicateurs de qualité.
    """
    if f.size < 16:
        return {"success": False, "reason": "PSD de raffinement trop courte"}

    df = float(f[1] - f[0])
    fc = float(carrier.get("center_freq_hz", 0.0))
    bw = float(carrier.get("bandwidth_hz", 0.0))
    if bw <= 0.0:
        return {"success": False, "reason": "largeur détectée invalide"}

    noise = _carrier_noise_level(carrier, fallback_noise)
    if noise <= 0.0 or not np.isfinite(noise):
        return {"success": False, "reason": "plancher de bruit invalide"}

    # Bornes de recherche : bords rapprochés des voisines.  On utilise le
    # support détecté du voisin (et non le milieu des centres), sinon une
    # petite porteuse collée au flanc d'une grande tronquerait cette
    # dernière.
    left_lim = float(f[0])
    right_lim = float(f[-1])
    limited_left = False
    limited_right = False
    for other in carriers:
        if other is carrier:
            continue
        oc = float(other.get("center_freq_hz", 0.0))
        obw = float(other.get("bandwidth_hz", 0.0))
        if obw <= 0.0 or oc == fc:
            continue
        if oc + 0.5 * obw <= fc:
            left_lim = max(left_lim, oc + 0.5 * obw)
            limited_left = True
        elif oc - 0.5 * obw >= fc:
            right_lim = min(right_lim, oc - 0.5 * obw)
            limited_right = True

    half_search = 0.75 * bw
    lo_hz = max(fc - half_search, left_lim)
    hi_hz = min(fc + half_search, right_lim)
    if hi_hz <= lo_hz:
        return {"success": False, "reason": "fenêtre de raffinement vide"}

    idx = np.where((f >= lo_hz) & (f <= hi_hz))[0]
    if idx.size < 16:
        return {"success": False, "reason": "trop peu de bins"}

    sigma = max(1, int(round(REFINE_SIGMA_FRACTION * bw / df)))
    smooth = gaussian_filter1d(psd[idx], sigma=sigma, mode="nearest")

    central = np.abs(f[idx] - fc) <= 0.25 * bw
    if not np.any(central):
        central = np.ones(idx.size, dtype=bool)
    plateau = float(np.median(smooth[central]))
    if plateau <= 0.0 or not np.isfinite(plateau):
        return {"success": False, "reason": "plateau invalide"}
    plateau_db = float(10.0 * np.log10(max(plateau / noise, EPS)))

    if plateau_db < REFINE_MIN_PLATEAU_DB:
        return {
            "success": False,
            "reason": "plateau trop faible",
            "plateau_db": plateau_db,
        }

    anchor_pool = np.where(central)[0]
    anchor = int(anchor_pool[int(np.argmax(smooth[anchor_pool]))])

    level = noise * 10.0 ** (REFINE_EDGE_DB / 10.0)
    left = _crossing(f[idx], smooth, anchor, -1, level)
    right = _crossing(f[idx], smooth, anchor, +1, level)

    edge_limited_left = False
    edge_limited_right = False
    if left is None:
        if limited_left:
            left = float(f[idx[0]])
            edge_limited_left = True
        else:
            return {"success": False, "reason": "bord bas non trouvé",
                    "plateau_db": plateau_db}
    if right is None:
        if limited_right:
            right = float(f[idx[-1]])
            edge_limited_right = True
        else:
            return {"success": False, "reason": "bord haut non trouvé",
                    "plateau_db": plateau_db}

    refined_bw = float(right - left)
    refined_center = float(0.5 * (left + right))
    if refined_bw < 4.0 * df or right <= fc or left >= fc:
        return {"success": False, "reason": "support raffiné dégénéré",
                "plateau_db": plateau_db}

    ratio = refined_bw / bw
    center_shift = abs(refined_center - fc) / bw
    reliable = bool(
        REFINE_MIN_BW_RATIO <= ratio <= REFINE_MAX_BW_RATIO
        and center_shift <= REFINE_MAX_CENTER_SHIFT
    )
    reason = "ok" if reliable else "support raffiné hors tolérance"

    return {
        "success": True,
        "reason": reason,
        "reliable": reliable,
        "bandwidth_refined_hz": refined_bw,
        "center_refined_hz": refined_center,
        "left_hz": float(left),
        "right_hz": float(right),
        "left_limited_by_neighbor": bool(edge_limited_left),
        "right_limited_by_neighbor": bool(edge_limited_right),
        "bandwidth_ratio": float(ratio),
        "center_shift_ratio": float(center_shift),
        "plateau_db": plateau_db,
        "edge_level_db": float(REFINE_EDGE_DB),
    }


def _overlap_hz(lo1: float, hi1: float, lo2: float, hi2: float) -> float:
    """Longueur du recouvrement de deux intervalles."""
    return float(max(0.0, min(hi1, hi2) - max(lo1, lo2)))


def _band_power(
    f: np.ndarray,
    psd: np.ndarray,
    lo_hz: float,
    hi_hz: float,
    noise: float,
) -> float:
    """Puissance excédentaire (au-dessus du plancher) dans une bande."""
    if hi_hz <= lo_hz:
        return 0.0
    idx = (f >= lo_hz) & (f <= hi_hz)
    if not np.any(idx):
        return 0.0
    excess = psd[idx] - noise
    return float(np.sum(np.maximum(excess, 0.0)))


def _carrier_bands(
    carrier: Dict[str, Any],
    refinement: Dict[str, Any],
) -> Tuple[float, float, float]:
    """Retourne ``(fc, largeur occupée retenue, centre retenu)``.

    Le centre du détecteur est conservé : le filtre reste centré dessus.
    Seule la largeur raffinée est utilisée, et uniquement si elle est
    jugée fiable.  Le centre raffiné est publié à titre informatif.
    """
    fc = float(carrier.get("center_freq_hz", 0.0))
    bw = float(carrier.get("bandwidth_hz", 0.0))
    if refinement.get("success") and refinement.get("reliable"):
        bw = float(refinement["bandwidth_refined_hz"])
    return fc, bw, fc


def analyze_adjacency(
    carriers: List[Dict[str, Any]],
    refinements: List[Dict[str, Any]],
    f: np.ndarray,
    psd: np.ndarray,
    fallback_noise: float,
    filter_margin: float,
) -> List[Dict[str, Any]]:
    """Dimensionne les filtres et mesure la contamination adjacente.

    Pour chaque porteuse, le filtre visé est calculé à partir de la largeur
    occupée raffinée, puis borné par les bords rapprochés des voisines afin
    de ne pas englober leur lobe principal.  La puissance du voisin qui
    reste dans le filtre est mesurée et publiée.
    """
    df = float(f[1] - f[0])
    guard_min = max(2.0 * df, NEIGHBOR_MIN_GUARD_BINS * df)
    bands: List[Tuple[float, float, float]] = [
        _carrier_bands(c, r) for c, r in zip(carriers, refinements)
    ]

    results: List[Dict[str, Any]] = []
    for i, carrier in enumerate(carriers):
        fc_i, bw_i, _ = bands[i]
        noise_i = _carrier_noise_level(carrier, fallback_noise)
        own_lo = fc_i - 0.5 * bw_i
        own_hi = fc_i + 0.5 * bw_i
        own_power = _band_power(f, psd, own_lo, own_hi, noise_i)

        nearest_near = None
        for j, other in enumerate(carriers):
            if i == j:
                continue
            fc_j, bw_j, _ = bands[j]
            if fc_j < fc_i:
                near = fc_j + 0.5 * bw_j
            else:
                near = fc_j - 0.5 * bw_j
            distance = abs(fc_i - near)
            if nearest_near is None or distance < nearest_near:
                nearest_near = distance

        cap_half = None
        if nearest_near is not None:
            guard = max(guard_min, NEIGHBOR_GUARD_FRACTION * nearest_near)
            cap_half = max(0.0, nearest_near - guard)

        refined_used = bool(
            refinements[i].get("success") and refinements[i].get("reliable")
        )
        if refined_used:
            # La largeur raffinée est déjà la largeur occupée : une marge
            # relative suffit et évite l'élargissement disproportionné des
            # porteuses étroites causé par l'ancienne marge absolue.
            desired = bw_i * (1.0 + filter_margin)
        else:
            desired = max(
                bw_i * (1.0 + filter_margin),
                bw_i + MIN_FILTER_MARGIN_HZ,
            )
        half_desired = 0.5 * desired

        overlap_total = 0.0
        unresolvable = False
        for j, other in enumerate(carriers):
            if i == j:
                continue
            fc_j, bw_j, _ = bands[j]
            other_lo = fc_j - 0.5 * bw_j
            other_hi = fc_j + 0.5 * bw_j
            overlap = _overlap_hz(own_lo, own_hi, other_lo, other_hi)
            overlap_total = max(overlap_total, overlap)
            if overlap > 0.10 * max(min(bw_i, bw_j), EPS):
                unresolvable = True

        reduced = False
        if cap_half is not None and cap_half < half_desired:
            filter_half = max(cap_half, 0.5 * bw_i)
            reduced = not unresolvable
        else:
            filter_half = half_desired
        filter_bw = 2.0 * filter_half
        filter_lo = fc_i - filter_half
        filter_hi = fc_i + filter_half

        neighbour_ids: List[int] = []
        contamination_power = 0.0
        contamination_power_uncapped = 0.0
        filter_overlap_total = 0.0
        for j, other in enumerate(carriers):
            if i == j:
                continue
            fc_j, bw_j, _ = bands[j]
            other_lo = fc_j - 0.5 * bw_j
            other_hi = fc_j + 0.5 * bw_j
            filter_overlap_total = max(
                filter_overlap_total,
                _overlap_hz(filter_lo, filter_hi, other_lo, other_hi),
            )

            def _leak(lo: float, hi: float) -> float:
                """Puissance du voisin dans ``[lo, hi]`` hors bande propre."""
                inter_lo = max(lo, other_lo)
                inter_hi = min(hi, other_hi)
                if inter_hi <= inter_lo:
                    return 0.0
                power = _band_power(f, psd, inter_lo, inter_hi, noise_i)
                own_inter = _overlap_hz(inter_lo, inter_hi, own_lo, own_hi)
                if own_inter > 0.0:
                    power = max(0.0, power - _band_power(
                        f, psd,
                        max(inter_lo, own_lo), min(inter_hi, own_hi),
                        noise_i,
                    ))
                return power

            leak = _leak(filter_lo, filter_hi)
            leak_uncapped = _leak(
                fc_i - half_desired, fc_i + half_desired,
            )
            if leak > 0.0 or leak_uncapped > 0.0:
                neighbour_ids.append(int(other.get("id", j)))
            contamination_power += leak
            contamination_power_uncapped += leak_uncapped

        def _ratio_db(power: float) -> float:
            if own_power <= 0.0 or power <= 0.0:
                return float("-inf")
            return float(10.0 * np.log10(power / own_power))

        contamination_linear = (
            contamination_power / own_power if own_power > 0.0 else 0.0
        )
        contamination_linear_uncapped = (
            contamination_power_uncapped / own_power
            if own_power > 0.0 else 0.0
        )

        results.append({
            "filter_bandwidth_hz": float(filter_bw),
            "filter_desired_bandwidth_hz": float(desired),
            "filter_reduced_by_neighbor": bool(reduced),
            "adjacent_overlap_unresolvable": bool(unresolvable),
            "adjacent_neighbor_ids": neighbour_ids,
            "adjacent_contamination_linear": float(contamination_linear),
            "adjacent_contamination_db": _ratio_db(contamination_power),
            "adjacent_contamination_linear_uncapped": float(
                contamination_linear_uncapped
            ),
            "adjacent_contamination_db_uncapped": _ratio_db(
                contamination_power_uncapped
            ),
            "adjacent_overlap_hz": float(overlap_total),
            "adjacent_filter_overlap_hz": float(filter_overlap_total),
        })
    return results


# ---------------------------------------------------------------------------
# Canalisation complète
# ---------------------------------------------------------------------------

def channelize_carriers(
    data: Dict[str, Any],
    signal_path: str,
    input_scale: float,
    outdir: str,
    base_dir: str,
    input_format: Optional[str] = None,
    input_full_scale: Optional[float] = None,
    oversampling: float = DEFAULT_OVERSAMPLING,
    filter_margin: float = DEFAULT_FILTER_MARGIN,
    n_samples: Optional[int] = None,
    refine_support: bool = True,
    progress: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Canalaise toutes les porteuses de ``data`` et enrichit leurs entrées.

    Le signal global est lu dans ``input_format`` (``int16_le`` ou
    ``float32_le``) puis converti en flottants.  Les canaux sont écrits en
    ``float32_le`` : aucune conversion inverse vers int16 n'est faite.

    ``n_samples`` limite la fenêtre analysée au nombre d'échantillons
    déclaré dans le descripteur d'acquisition (voir
    :func:`acquisition.enforce_declared_samples`) : c'est lui qui fait foi,
    pas la taille brute du fichier I/Q.

    Retourne ``(carriers, channelization_info)``.  Les fichiers IQ sont
    écrits dans ``outdir`` et les dictionnaires de porteuses sont enrichis
    des champs ``iq_file``, ``iq_sample_rate_hz``, etc.
    """
    carriers = data.get("carriers", [])
    if not carriers:
        return [], {
            "method": "FFT band-pass + integer decimation",
            "oversampling": float(oversampling),
            "n_channels": 0,
            "total_iq_bytes": 0,
        }

    if oversampling < 1.0:
        raise ValueError("Le suréchantillonnage doit être supérieur ou égal à 1.")
    if filter_margin < 0.0:
        raise ValueError("La marge de filtre doit être positive ou nulle.")
    if input_scale <= 0.0:
        raise ValueError("Facteur d'échelle d'entrée invalide.")

    os.makedirs(outdir, exist_ok=True)

    x = load_signal(
        signal_path,
        input_format,
        scale=input_scale,
        full_scale=input_full_scale,
    )
    declared_n_samples = None if n_samples is None else int(n_samples)
    x, sample_note = enforce_declared_samples(
        x,
        declared_n_samples,
        source=os.path.basename(signal_path),
    )
    if sample_note:
        print(f"[avertissement] {sample_note}", file=sys.stderr)
    n_samples = int(x.size)
    fs = float(data["source"]["sample_rate_hz"])

    n_fft = _next_fast_len(n_samples)
    if n_fft != n_samples:
        x_padded = np.zeros(n_fft, dtype=np.complex128)
        x_padded[:n_samples] = x
    else:
        x_padded = x

    spectrum = fft(x_padded)
    spectrum_shifted = fftshift(spectrum)
    freqs_shifted = fftshift(fftfreq(n_fft, d=1.0 / fs))

    if progress:
        print(
            f"[channelize] FFT globale : {n_fft} points "
            f"(résolution {fs/n_fft:.2f} Hz)"
        )

    refine_info: Dict[str, Any] = {
        "enabled": bool(refine_support),
        "method": "Welch PSD + bords au niveau plancher + 1,25 dB",
        "edge_level_db": float(REFINE_EDGE_DB),
        "min_plateau_db": float(REFINE_MIN_PLATEAU_DB),
    }
    refinements: List[Dict[str, Any]] = [{} for _ in carriers]
    refinement_psd = None
    if refine_support:
        try:
            refinement_psd = _refinement_psd(x, fs)
        except Exception as exc:  # pragma: no cover - garde-fou
            refinement_psd = None
            refine_info["error"] = str(exc)
        if refinement_psd is not None:
            f_ref, psd_ref, nperseg_ref = refinement_psd
            refine_info.update({
                "psd_nperseg": int(nperseg_ref),
                "psd_resolution_hz": float(f_ref[1] - f_ref[0]),
            })
            fb_noise = _psd_noise_level(psd_ref, f_ref, carriers, f_ref[1] - f_ref[0])
            for i, carrier in enumerate(carriers):
                refinements[i] = refine_carrier_support(
                    carrier, carriers, f_ref, psd_ref, fb_noise,
                )
        else:
            refine_info["error"] = "PSD de raffinement indisponible"

    adjacency: List[Dict[str, Any]] = [{} for _ in carriers]
    if refinement_psd is not None:
        f_ref, psd_ref, _ = refinement_psd
        fb_noise = _psd_noise_level(psd_ref, f_ref, carriers, f_ref[1] - f_ref[0])
        try:
            adjacency = analyze_adjacency(
                carriers, refinements, f_ref, psd_ref, fb_noise,
                filter_margin=filter_margin,
            )
        except Exception as exc:  # pragma: no cover - garde-fou
            refine_info["adjacency_error"] = str(exc)

    total_bytes = 0
    enriched: List[Dict[str, Any]] = []

    for idx, carrier in enumerate(carriers):
        cid = int(carrier.get("id", idx))
        fc = float(carrier["center_freq_hz"])
        bw = float(carrier["bandwidth_hz"])
        if bw <= 0.0:
            raise ValueError(f"Porteuse {cid} : bande passante invalide ({bw}).")
        if abs(fc) > fs / 2.0:
            raise ValueError(
                f"Porteuse {cid} : fréquence centrale {fc/1e6:.3f} MHz "
                f"hors de la bande de Nyquist."
            )

        # Largeur du filtre : largeur occupée raffinée + marge, puis
        # éventuellement réduite pour ne pas englober le lobe principal
        # d'une voisine trop proche (P4).  Le plafond fs reste appliqué.
        adj = adjacency[idx] if idx < len(adjacency) else {}
        if adj.get("filter_bandwidth_hz"):
            filter_bw = float(adj["filter_bandwidth_hz"])
        else:
            filter_bw = max(
                bw * (1.0 + float(filter_margin)),
                bw + MIN_FILTER_MARGIN_HZ,
            )
        filter_bw = min(fs, max(filter_bw, 1.5 * fs / n_fft))

        y, meta = channelize_one(
            spectrum_shifted=spectrum_shifted,
            freqs_shifted=freqs_shifted,
            n_fft=n_fft,
            n_input_samples=n_samples,
            fs=fs,
            center_freq_hz=fc,
            bandwidth_hz=filter_bw,
            oversampling=oversampling,
        )

        filename = f"carrier_{cid:02d}.bin"
        filepath = os.path.join(outdir, filename)
        output_scale = write_channel_iq(filepath, y)

        peak = float(np.max(np.abs(y))) if y.size else 0.0
        rms = float(np.sqrt(np.mean(np.abs(y) ** 2))) if y.size else 0.0
        n_bytes = int(2 * y.size * 4)  # 2 voies float32

        total_bytes += n_bytes

        carrier = dict(carrier)
        carrier.update({
            "iq_file": _relpath_for_json(filepath, base_dir),
            "iq_filename": filename,
            "iq_sample_rate_hz": meta["iq_sample_rate_hz"],
            "iq_center_freq_hz": 0.0,
            "iq_format": DEFAULT_OUTPUT_FORMAT,
            "iq_scale": output_scale,
            "iq_full_scale": 1.0,
            "iq_n_samples": meta["iq_n_samples"],
            "iq_n_bytes": n_bytes,
            "iq_peak_abs": peak,
            "iq_rms": rms,
            "decimation_factor": meta["decimation_factor"],
            "channel_filter_bandwidth_hz": meta["channel_filter_bandwidth_hz"],
            "channel_detected_bandwidth_hz": bw,
            "channel_filter_margin": float(filter_margin),
            "channel_oversampling": meta["channel_oversampling"],
            "frequency_residual_hz": meta["frequency_residual_hz"],
            "channel_center_freq_hz": fc,
        })
        ref = refinements[idx] if idx < len(refinements) else {}
        if ref:
            carrier.update({
                "bandwidth_refined_hz": (
                    float(ref["bandwidth_refined_hz"])
                    if ref.get("success") else None
                ),
                "center_refined_hz": (
                    float(ref["center_refined_hz"])
                    if ref.get("success") else None
                ),
                "support_refinement_success": bool(ref.get("success", False)),
                "support_refinement_reliable": bool(ref.get("reliable", False)),
                "support_refinement_reason": ref.get("reason"),
                "support_refinement_plateau_db": (
                    float(ref["plateau_db"])
                    if ref.get("plateau_db") is not None else None
                ),
                "bandwidth_refined_used": bool(ref.get("reliable", False)),
            })
        else:
            # Schéma stable même lorsque le raffinement est désactivé.
            carrier.update({
                "bandwidth_refined_hz": None,
                "center_refined_hz": None,
                "support_refinement_success": False,
                "support_refinement_reliable": False,
                "support_refinement_reason": None,
                "support_refinement_plateau_db": None,
                "bandwidth_refined_used": False,
            })
        if adj:
            contamination_db = adj.get("adjacent_contamination_db")
            if contamination_db is not None and not np.isfinite(contamination_db):
                contamination_db = None
            contamination_db_uncapped = adj.get(
                "adjacent_contamination_db_uncapped"
            )
            if (
                contamination_db_uncapped is not None
                and not np.isfinite(contamination_db_uncapped)
            ):
                contamination_db_uncapped = None
            carrier.update({
                "channel_filter_desired_bandwidth_hz": (
                    float(adj["filter_desired_bandwidth_hz"])
                ),
                "channel_filter_reduced_by_neighbor": bool(
                    adj.get("filter_reduced_by_neighbor", False)
                ),
                "adjacent_overlap_unresolvable": bool(
                    adj.get("adjacent_overlap_unresolvable", False)
                ),
                "adjacent_neighbor_ids": list(adj.get("adjacent_neighbor_ids", [])),
                "adjacent_contamination_linear": float(
                    adj.get("adjacent_contamination_linear", 0.0)
                ),
                "adjacent_contamination_db": contamination_db,
                "adjacent_contamination_linear_uncapped": float(
                    adj.get("adjacent_contamination_linear_uncapped", 0.0)
                ),
                "adjacent_contamination_db_uncapped": contamination_db_uncapped,
                "adjacent_overlap_hz": float(adj.get("adjacent_overlap_hz", 0.0)),
                "adjacent_filter_overlap_hz": float(
                    adj.get("adjacent_filter_overlap_hz", 0.0)
                ),
            })
        else:
            carrier.update({
                "channel_filter_desired_bandwidth_hz": float(filter_bw),
                "channel_filter_reduced_by_neighbor": False,
                "adjacent_overlap_unresolvable": False,
                "adjacent_neighbor_ids": [],
                "adjacent_contamination_linear": 0.0,
                "adjacent_contamination_db": None,
                "adjacent_contamination_linear_uncapped": 0.0,
                "adjacent_contamination_db_uncapped": None,
                "adjacent_overlap_hz": 0.0,
                "adjacent_filter_overlap_hz": 0.0,
            })
        enriched.append(carrier)

        if progress:
            print(
                f"  [#{cid:02d}] fc={fc/1e6:9.3f} MHz  B={bw/1e6:6.3f} MHz  "
                f"Fs_ch={meta['iq_sample_rate_hz']/1e3:9.2f} kHz  "
                f"D={meta['decimation_factor']:4d}  N={meta['iq_n_samples']:7d}  "
                f"-> {filename}"
            )

    n_refined = sum(
        1 for carrier in enriched if carrier.get("bandwidth_refined_used")
    )
    n_reduced = sum(
        1 for carrier in enriched
        if carrier.get("channel_filter_reduced_by_neighbor")
    )
    n_unresolved = sum(
        1 for carrier in enriched
        if carrier.get("adjacent_overlap_unresolvable")
    )
    info = {
        "method": "FFT band-pass (brick-wall) + integer decimation",
        "version": VERSION,
        "oversampling": float(oversampling),
        "n_channels": len(enriched),
        "total_iq_bytes": int(total_bytes),
        "input_signal": os.path.basename(signal_path),
        "input_format": input_format or DEFAULT_FORMAT,
        "input_sample_rate_hz": fs,
        "input_n_samples": n_samples,
        "declared_n_samples": declared_n_samples,
        "fft_length": int(n_fft),
        "output_directory": _relpath_for_json(outdir, base_dir),
        "iq_format": DEFAULT_OUTPUT_FORMAT,
        "iq_center_freq_hz": 0.0,
        "support_refinement": {
            **refine_info,
            "n_refined_used": int(n_refined),
        },
        "adjacency": {
            "method": (
                "filtre borné au bord rapproché du voisin ; puissance "
                "excédentaire du voisin dans le filtre mesurée"
            ),
            "filter_margin": float(filter_margin),
            "n_filters_reduced": int(n_reduced),
            "n_overlap_unresolvable": int(n_unresolved),
        },
    }
    return enriched, info


# ---------------------------------------------------------------------------
# Mise à jour de carriers.json
# ---------------------------------------------------------------------------

def update_carriers_json(
    path: str,
    data: Dict[str, Any],
    carriers: List[Dict[str, Any]],
    info: Dict[str, Any],
) -> None:
    """Met à jour ``carriers.json`` de façon atomique."""
    data = dict(data)
    data["carriers"] = carriers
    data["channelization"] = info

    directory = os.path.dirname(os.path.abspath(path)) or "."
    tmp_path = os.path.join(directory, f".{os.path.basename(path)}.tmp")
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    os.replace(tmp_path, path)


# ---------------------------------------------------------------------------
# Figure récapitulative des canaux (optionnelle)
# ---------------------------------------------------------------------------

def plot_channels(
    carriers: List[Dict[str, Any]],
    base_dir: str,
    output_png: str,
    show: bool = False,
) -> None:
    """Trace la PSD de chaque canal sur une grille de sous-graphiques."""
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.signal import welch

    n = len(carriers)
    if n == 0:
        return
    ncols = min(4, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(4.2 * ncols, 2.7 * nrows + 0.8),
        squeeze=False,
    )

    for idx, carrier in enumerate(carriers):
        row, col = divmod(idx, ncols)
        ax = axes[row][col]

        iq_path = _resolve_path(base_dir, carrier.get("iq_file"))
        if iq_path is None or not os.path.isfile(iq_path):
            ax.text(0.5, 0.5, "fichier IQ absent", ha="center", va="center")
            ax.set_axis_off()
            continue

        try:
            y = read_iq_file(
                iq_path,
                carrier.get("iq_format", DEFAULT_FORMAT),
                scale=carrier.get("iq_scale"),
                full_scale=carrier.get("iq_full_scale"),
            )
        except Exception as exc:
            ax.text(0.5, 0.5, f"IQ illisible : {exc}", ha="center", va="center")
            ax.set_axis_off()
            continue
        if y.size < 2:
            ax.text(0.5, 0.5, "canal vide", ha="center", va="center")
            ax.set_axis_off()
            continue
        fs_ch = float(carrier["iq_sample_rate_hz"])

        nperseg = min(4096, max(256, y.size // 8))
        f, psd = welch(
            y,
            fs=fs_ch,
            nperseg=nperseg,
            noverlap=nperseg // 2,
            return_onesided=False,
            detrend=False,
            scaling="density",
        )
        order = np.argsort(f)
        f = f[order]
        psd = np.maximum(psd[order], EPS)
        psd_db = 10.0 * np.log10(psd)
        psd_db -= np.median(psd_db)

        ax.plot(f / 1e6, psd_db, lw=0.8, color="#2563eb")
        plot_bw = float(
            carrier.get(
                "channel_filter_bandwidth_hz",
                carrier["bandwidth_hz"],
            )
        )
        half = plot_bw / 2.0 / 1e6
        ax.axvline(-half, color="#dc2626", lw=0.8, ls="--")
        ax.axvline(half, color="#dc2626", lw=0.8, ls="--")
        ax.set_xlim(-1.25 * half, 1.25 * half)
        ax.set_ylim(-10.0, max(12.0, float(np.percentile(psd_db, 99.8)) + 4.0))
        ax.grid(alpha=0.25)
        ax.set_title(
            f"#{carrier['id']}  Fc={carrier['center_freq_hz']/1e6:.3f} MHz  "
            f"B={carrier['bandwidth_hz']/1e6:.3f} MHz\n"
            f"Fs_ch={fs_ch/1e3:.1f} kHz  D={carrier['decimation_factor']}",
            fontsize=8.5,
        )
        ax.set_xlabel("Fréquence baseband (MHz)", fontsize=7)
        ax.set_ylabel("PSD relative (dB)", fontsize=7)
        ax.tick_params(labelsize=7)

    for idx in range(n, nrows * ncols):
        row, col = divmod(idx, ncols)
        axes[row][col].set_axis_off()

    fig.suptitle(
        "Canaux IQ après filtrage passe-bande et décimation",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    fig.savefig(output_png, dpi=140)
    print(f"[figure] Canaux enregistrés dans {output_png}")

    if show:
        try:
            plt.show()
        except Exception as exc:
            print(f"[figure] Affichage interactif indisponible : {exc}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Affichage récapitulatif
# ---------------------------------------------------------------------------

def print_summary(
    carriers: List[Dict[str, Any]],
    info: Dict[str, Any],
    carriers_path: str,
    plot_path: Optional[str],
) -> None:
    print()
    print("Canalisation terminée")
    print(f"  Signal source       : {info.get('input_signal', '?')}")
    print(f"  Fs source           : {info['input_sample_rate_hz']/1e6:10.3f} MHz")
    print(f"  Porteuses traitées  : {len(carriers):10d}")
    print(f"  Suréchantillonnage  : {info['oversampling']:10.2f}")
    print(f"  Répertoire IQ       : {info.get('output_directory', '?')}")
    print(f"  Format IQ           : {info.get('iq_format', '?')}")
    print()
    if carriers:
        print(
            "  #    Fc (MHz)   B (MHz)   Fs_ch (kHz)     D    N_ch       Fichier IQ"
        )
        print("-" * 84)
        for carrier in carriers:
            print(
                f"{carrier['id']:3d} "
                f"{carrier['center_freq_hz']/1e6:10.4f} "
                f"{carrier['bandwidth_hz']/1e6:9.4f} "
                f"{carrier['iq_sample_rate_hz']/1e3:12.2f} "
                f"{carrier['decimation_factor']:5d} "
                f"{carrier['iq_n_samples']:8d}   "
                f"{carrier['iq_file']}"
            )
    else:
        print("  Aucune porteuse à canaliser.")
    total_mb = info.get("total_iq_bytes", 0) / 1e6
    print()
    print(f"  Volume IQ total     : {total_mb:10.2f} Mo")
    print(f"  JSON mis à jour     : {carriers_path}")
    if plot_path:
        print(f"  Figure              : {plot_path}")


# ---------------------------------------------------------------------------
# Interface en ligne de commande
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Canalisation des porteuses détectées : filtrage passe-bande, "
            "décimation et écriture des IQ par porteuse."
        )
    )
    parser.add_argument("--carriers", default=DEFAULT_CARRIERS,
                        help=f"Fichier de détection (défaut : {DEFAULT_CARRIERS})")
    parser.add_argument("--signal", default=None,
                        help="Fichier signal global (défaut : celui de carriers.json)")
    parser.add_argument("--params", default=None,
                        help=(
                            "Descripteur d'acquisition (F0, Fs) ou ancien "
                            "signal_params.json pour l'échelle "
                            "(défaut : celui de carriers.json)"
                        ))
    parser.add_argument("--outdir", default=None,
                        help=f"Répertoire des IQ par porteuse (défaut : {DEFAULT_OUTDIR})")
    parser.add_argument("--oversampling", type=float, default=DEFAULT_OVERSAMPLING,
                        help=f"Suréchantillonnage minimal (défaut : {DEFAULT_OVERSAMPLING})")
    parser.add_argument("--filter-margin", type=float,
                        default=DEFAULT_FILTER_MARGIN,
                        help=(
                            "Marge relative du filtre de canal par rapport "
                            "à la bande détectée "
                            f"(défaut : {DEFAULT_FILTER_MARGIN:g})"
                        ))
    parser.add_argument("--no-support-refinement", action="store_true",
                        help=(
                            "Désactive le raffinement des bords de support "
                            "et la réduction de filtre pour les voisines "
                            "proches (P4)"
                        ))
    parser.add_argument("--plot", default=DEFAULT_PLOT,
                        help=f"Figure récapitulative (défaut : {DEFAULT_PLOT})")
    parser.add_argument("--no-plot", action="store_true",
                        help="Ne génère pas la figure récapitulative")
    parser.add_argument("--show", action="store_true",
                        help="Affiche la figure récapitulative")
    parser.add_argument("--quiet", action="store_true",
                        help="Réduit les messages de progression")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        carriers_path = os.path.abspath(args.carriers)
        base_dir = os.path.dirname(carriers_path)
        data = load_carriers(carriers_path)

        source = data.get("source", {})
        params_path = _resolve_path(
            base_dir, args.params if args.params else source.get("params_file")
        )
        params = None
        if params_path and os.path.isfile(params_path):
            params = load_acquisition(params_path)
        output = (params or {}).get("output", {})

        signal_name = (
            args.signal
            or source.get("signal_file")
            or (params or {}).get("signal_file")
            or "signal.bin"
        )
        signal_path = _resolve_path(base_dir, signal_name)
        if signal_path is None or not os.path.isfile(signal_path):
            raise FileNotFoundError(
                f"Fichier signal introuvable : {signal_path or signal_name}"
            )

        # Format et échelle d'entrée : source de carriers.json, puis
        # descripteur d'acquisition, puis valeur par défaut.
        input_format = (
            source.get("format")
            or output.get("format")
            or (params or {}).get("format")
            or DEFAULT_FORMAT
        )
        input_scale = source.get("scale")
        if input_scale is None:
            input_scale = output.get("scale", output.get("full_scale"))
        if input_scale is None:
            input_scale = source.get("full_scale", DEFAULT_FULL_SCALE)
        input_scale = float(input_scale)
        if input_scale <= 0.0:
            raise ValueError("Facteur d'échelle d'entrée invalide.")

        input_full_scale = source.get("full_scale") or output.get("full_scale")

        # Nombre d'échantillons à analyser : le descripteur d'acquisition
        # fait foi, sinon le nombre enregistré par detect.py dans
        # carriers.json (qui reflète déjà la fenêtre analysée).
        declared_n_samples = (params or {}).get("n_samples")
        if declared_n_samples is None:
            declared_n_samples = source.get("n_samples")

        outdir = args.outdir
        if outdir is None:
            outdir = os.path.join(base_dir, DEFAULT_OUTDIR)
        elif not os.path.isabs(outdir):
            outdir = os.path.join(base_dir, outdir)

        carriers, info = channelize_carriers(
            data=data,
            signal_path=signal_path,
            input_scale=input_scale,
            outdir=outdir,
            base_dir=base_dir,
            input_format=input_format,
            input_full_scale=input_full_scale,
            oversampling=args.oversampling,
            filter_margin=args.filter_margin,
            n_samples=declared_n_samples,
            refine_support=not args.no_support_refinement,
            progress=not args.quiet,
        )

        update_carriers_json(carriers_path, data, carriers, info)

        plot_path = None
        if not args.no_plot:
            plot_path = args.plot
            if not os.path.isabs(plot_path):
                plot_path = os.path.join(base_dir, plot_path)
            try:
                plot_channels(
                    carriers=carriers,
                    base_dir=base_dir,
                    output_png=plot_path,
                    show=args.show,
                )
            except Exception as exc:
                print(f"[avertissement] Figure non générée : {exc}", file=sys.stderr)
                plot_path = None

        print_summary(carriers, info, carriers_path, plot_path)
    except Exception as exc:
        print(f"[erreur] {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
