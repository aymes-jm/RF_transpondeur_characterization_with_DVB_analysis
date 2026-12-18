#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
analyze.py
==========

Caractérisation des porteuses isolées après canalisation.

À partir de ``carriers.json`` (produit par ``detect.py`` puis enrichi par
``channelize.py``), le script analyse chaque fichier IQ de porteuse et
mesure :

  * le **rythme symbole** ``Rs`` ;
  * le **rolloff** ``alpha`` de la mise en forme SRRC ;
  * la **modulation** parmi QPSK, OQPSK, 8PSK, 16QAM, 16APSK et 32APSK.

Principe
--------
1. La densité spectrale de puissance (PSD) du canal est estimée par Welch.
2. Le rythme symbole est déduit de la largeur à **-3 dB** de la PSD : pour
   une porteuse SRRC, la PSD vaut la moitié de son niveau plat à
   ``f = ±Rs/2``, donc la largeur à mi-puissance vaut exactement ``Rs``,
   quel que soit le rolloff.  Les ondulations du plancher de bruit sont
   préalablement lissées et le plancher est retiré.
3. Le rolloff est estimé en ajustant la forme théorique de la PSD SRRC
   (cosinus surélevé) au spectre mesuré, pour ``Rs`` fixé.  Une recherche
   fine donne une valeur continue, qui est ensuite arrondie au jeu de
   valeurs du simulateur (0,05 à 0,40 par pas de 0,05).
4. La modulation est classée à partir de la forme d'onde à 8
   échantillons/symbole :
   - la puissance normalisée du terme ``y^4`` (raie à ``4 f``) sépare
     QPSK/OQPSK/16QAM des modulations à phase plus fine ;
   - le moment d'ordre 4 corrigé du bruit sépare 8PSK, 16APSK, 16QAM et
     32APSK, dont les enveloppes et le nombre d'anneaux diffèrent ;
   - QPSK et OQPSK sont départagés en priorité par la comparaison des
     cyclospectres de ``|y|^2``, ``Re(y)^2`` et ``Im(y)^2`` : pour OQPSK,
     les raies à ``Rs`` des voies I et Q sont en opposition de phase dans
     l'enveloppe et s'annulent, alors que celles des voies restent fortes.
     La raie d'ordre 8 et le rapport d'énergie I/Q à un demi-symbole
     servent de critères secondaires.

Le rythme symbole est affiné par le cyclospectre des trois statistiques
ci-dessus.  Pour OQPSK, la raie I²/Q² peut être dédoublée par un résidu
de porteuse ; on prend alors le **milieu des deux pics**, ce qui élimine
le biais.  Cette estimation suppose que les statistiques réelles I²/Q² ne
sont pas repliées : ``channelize.py`` échantillonne donc le canal à 2,5
fois la bande occupée (au lieu de 1,2).

Les résultats mesurés sont ajoutés à chaque porteuse de
``carriers.json``, ainsi qu'un bloc ``analysis`` contenant les
indicateurs de qualité (marges, résidus, confiance).

Exemple
-------
    python3 analyze.py
    python3 analyze.py --carriers carriers.json
    python3 analyze.py --no-plot

Le module peut aussi être importé :

    from analyze import analyze_carriers
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from scipy.signal import resample, upfirdn, welch
from scipy.signal.windows import hann
from scipy.special import ndtr

try:  # filtre SRRC partagé avec le simulateur et le démodulateur
    from transponder import srrc_taps
except Exception:  # pragma: no cover - dépend de l'installation
    srrc_taps = None  # type: ignore

from acquisition import DEFAULT_FORMAT, read_iq_file

try:  # scipy >= 1.4
    from scipy.fft import next_fast_len
except Exception:  # pragma: no cover
    next_fast_len = None  # type: ignore

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------

VERSION = "1.0"

DEFAULT_CARRIERS = "carriers.json"
DEFAULT_PLOT = "analysis.png"
DEFAULT_CYCLO_PLOT = "cyclospectrum.png"

# Jeu de rolloffs du simulateur.
ROLLOFFS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40)
ROLLOFF_MIN = 0.03
ROLLOFF_MAX = 0.45
ROLLOFF_STEP = 0.002

# Seuils de classification, calibrés sur des simulations bruitées à
# 8 échantillons/symbole (SNR 2 à 15 dB, rolloffs 0,05 à 0,40).
MODULATIONS = (
    "QPSK", "OQPSK", "8PSK", "8APSK",
    "16QAM", "16APSK", "32APSK", "64APSK",
)
P4_LIKE_THRESHOLD = 0.30      # QPSK/OQPSK/16QAM ont une raie 4f notable
M4_16QAM_THRESHOLD = 1.38     # sépare PSK (≈1,26) de 16QAM (≈1,50)
M4_8PSK_MAX = 1.36            # PSK bas, 8PSK
M4_16APSK_MAX = 1.51          # 16APSK ≈1,43, 32APSK ≈1,57
P8_QPSK_THRESHOLD = 0.95      # p8c à SNR ≥ 6-8 dB : QPSK ≈1,25, OQPSK ≈0,6
ANALYSIS_SPS = 8.0

# P1 : classe « bruit / non modulé ».  Pour un bruit complexe gaussien
# normalisé, l'enveloppe suit une Rayleigh exacte (KS ≈ 0,001) et la
# fraction annulaire 0,8–1,2 vaut ≈0,30.  Une modulation même à bas SNR
# s'écarte de cette forme (KS ≥ 0,03 ou anneau différent).
NOISE_KS_MAX = 0.03
NOISE_RING_FRACTION = 0.30
NOISE_RING_TOLERANCE = 0.05
AMBIGUOUS_KS_MAX = 0.08
NOISE_CYCLO_PROMINENCE_DB = 15.0   # un pic cyclospectral franc confirme un signal
WEAK_SIGNAL_CONFIDENCE_CAP = 0.35

# P2 : ajustement de constellation.  Les gabarits radiaux sont normalisés
# à une puissance moyenne unitaire, comme les symboles analysés.
CONSTELLATION_MAX_FIT_SYMBOLS = 20000
CONSTELLATION_MAX_GMM_RINGS = 4
CONSTELLATION_SIGMA_FLOOR = 0.02
CONSTELLATION_KS_GOOD = 0.045
CONSTELLATION_KS_AMBIGUOUS = 0.085
CONSTELLATION_KS_REJECT = 0.120
CONSTELLATION_MIN_RING_WEIGHT = 0.12
CONSTELLATION_SINGLE_RING_WEIGHT = 0.20
CONSTELLATION_TIMING_STEPS = 16
# P8 : au-delà de cette largeur de raie M-ième (ramenée à la porteuse),
# le bruit de phase est signalé.  Les QPSK saines de test4 sont à ~3 Hz,
# les QPSK affectées à 38–44 Hz.  Les familles QAM/APSK ont une raie
# M-ième naturellement plus large (anneaux et poids non uniformes), d'où
# un seuil distinct pour éviter les faux positifs.
PHASE_NOISE_WARN_HZ = 12.0
PHASE_NOISE_WARN_QAM_HZ = 30.0

# P3 : cohérence Rs / rolloff et biais du filtre de canal.  La PSD est
# réajustée sur une bande réduite (garde de 12 %) : si le résultat change
# de plus de 0,05, la valeur n'est pas verrouillée.
ROLLOFF_GUARD_FRACTION = 0.44
ROLLOFF_LOCK_TOLERANCE = 0.05
ROLLOFF_SATURATION_EPS = 0.02
FILTER_EDGE_TOLERANCE = 0.96

# Cyclospectre : recherche autour du Rs grossier de la PSD et seuil de
# confiance sur la proéminence du pic.
DEFAULT_CYCLO_SEARCH_FRACTION = 0.03
DEFAULT_CYCLO_MIN_PROMINENCE_DB = 13.0

# P7 : coût de l'analyse.  Une FFT de cyclospectre sur 46,7 M d'échantillons
# coûte plusieurs secondes par statistique et n'apporte rien à l'estimation
# du rythme : 20 à 50 ms suffisent.  On borne donc le bloc traité et on
# limite les moments d'ordre élevé à un nombre de symboles raisonnable.
DEFAULT_CYCLO_MAX_SAMPLES = 1 << 20
DEFAULT_FEATURE_MAX_SYMBOLS = 1 << 17
CYCLO_MIN_BLOCK_SAMPLES = 1 << 14

EPS = 1e-30


# ---------------------------------------------------------------------------
# Lecture de carriers.json et des canaux
# ---------------------------------------------------------------------------

def load_carriers(path: str = DEFAULT_CARRIERS) -> Dict[str, Any]:
    """Charge le fichier ``carriers.json``."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Fichier de détection introuvable : {path}")
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data.get("carriers"), list):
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
    if os.path.exists(path):
        return os.path.abspath(path)
    return candidate


def read_channel(
    carrier: Dict[str, Any],
    base_dir: str,
) -> Tuple[np.ndarray, float, float, Optional[float], Optional[float]]:
    """Lit le fichier IQ d'une porteuse.

    Le format (``int16_le`` ou ``float32_le``) et le facteur d'échelle sont
    lus dans ``carriers.json``.  Retourne ``(y, fs, bandwidth,
    noise_psd_lin, snr_db)`` avec ``y`` en unités flottantes.
    ``noise_psd_lin`` et ``snr_db`` sont extraits de ``carriers.json``
    lorsqu'ils existent.
    """
    iq_path = _resolve_path(base_dir, carrier.get("iq_file"))
    if iq_path is None or not os.path.isfile(iq_path):
        raise FileNotFoundError(f"Fichier IQ introuvable : {iq_path}")

    y = read_iq_file(
        iq_path,
        carrier.get("iq_format", DEFAULT_FORMAT),
        scale=carrier.get("iq_scale"),
        full_scale=carrier.get("iq_full_scale"),
    )
    if y.size == 0:
        raise ValueError(f"Fichier IQ vide : {iq_path}")

    fs = float(carrier["iq_sample_rate_hz"])
    if fs <= 0.0:
        raise ValueError(f"iq_sample_rate_hz invalide pour la porteuse {carrier.get('id')}.")

    # Le filtre de canal est volontairement un peu plus large que la bande
    # détectée : utiliser sa largeur pour l'analyse évite de tronquer une
    # porteuse large, ce qui biaiserait le centre PSD et le CFO.
    bandwidth = carrier.get("channel_filter_bandwidth_hz")
    if bandwidth is None:
        bandwidth = carrier.get("bandwidth_hz")
    if bandwidth is None:
        raise ValueError(
            f"Bande passante absente pour la porteuse {carrier.get('id')}."
        )
    bandwidth = float(bandwidth)
    if bandwidth <= 0.0 or bandwidth > fs:
        raise ValueError(
            f"Bande passante invalide ({bandwidth}) pour la porteuse "
            f"{carrier.get('id')} (Fs = {fs})."
        )

    noise_psd_db = carrier.get("noise_psd_db")
    noise_psd_lin = 10.0 ** (float(noise_psd_db) / 10.0) if noise_psd_db is not None else None

    snr_db = carrier.get("snr_db")
    snr_db = float(snr_db) if snr_db is not None else None

    return y, fs, bandwidth, noise_psd_lin, snr_db


def compute_psd(
    y: np.ndarray,
    fs: float,
    nperseg: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Calcule la PSD de Welch du canal, triée par fréquence croissante.

    Par défaut, ``nperseg`` vaut environ ``N/32`` (au plus 4096) afin
    d'obtenir un bon compromis entre résolution fréquentielle et réduction
    de la variance du spectre.
    """
    n = int(y.size)
    if n < 64:
        raise ValueError("Canal trop court pour estimer une PSD.")

    if nperseg is None:
        nperseg = min(4096, max(256, n // 32))
    nperseg = int(nperseg)
    nperseg = min(nperseg, n)
    if nperseg % 2:
        nperseg -= 1
    nperseg = max(64, nperseg)
    noverlap = nperseg // 2

    f, psd = welch(
        y,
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


# ---------------------------------------------------------------------------
# Modèle SRRC et estimation du rythme symbole
# ---------------------------------------------------------------------------

def raised_cosine_psd(
    f_rel: np.ndarray,
    symbol_rate_hz: float,
    rolloff: float,
) -> np.ndarray:
    """Forme théorique de la PSD d'une porteuse SRRC.

    ``f_rel`` est la fréquence relative au centre de la porteuse.  La PSD
    vaut 1 dans la partie plate, décroît en cosinus surélevé dans la
    transition et s'annule au-delà de ``Rs(1+alpha)/2``.
    """
    x = np.abs(f_rel)
    out = np.zeros_like(x, dtype=np.float64)
    if symbol_rate_hz <= 0.0:
        return out
    if rolloff <= 0.0:
        out[x <= symbol_rate_hz / 2.0] = 1.0
        return out

    flat = (1.0 - rolloff) * symbol_rate_hz / 2.0
    edge = (1.0 + rolloff) * symbol_rate_hz / 2.0
    out[x <= flat] = 1.0
    trans = (x > flat) & (x < edge)
    if np.any(trans):
        out[trans] = 0.5 * (
            1.0 + np.cos(
                np.pi / (rolloff * symbol_rate_hz) * (x[trans] - flat)
            )
        )
    return out


def _smooth_psd(
    psd: np.ndarray,
    df: float,
    bandwidth_hz: float,
    fraction: float,
) -> np.ndarray:
    """Lisse la PSD avec une gaussienne de largeur ``fraction * B``."""
    sigma = max(1, int(round(fraction * bandwidth_hz / df)))
    return gaussian_filter1d(psd, sigma=sigma, mode="nearest")


def _find_half_power_crossings(
    fg: np.ndarray,
    pg: np.ndarray,
    noise_psd: float,
    relative_level: float,
) -> Tuple[Optional[float], Optional[float], float]:
    """Cherche les deux points où la PSD coupée atteint un niveau donné."""
    p_carrier = np.maximum(pg - noise_psd, 0.0)
    flat_mask = np.abs(fg) <= 0.15 * (fg[-1] - fg[0])
    flat_level = float(np.median(pg[flat_mask])) if np.any(flat_mask) else float(np.max(pg))
    half = relative_level * max(flat_level - noise_psd, EPS)

    mid = fg.size // 2
    left: Optional[float] = None
    right: Optional[float] = None

    for i in range(mid, 0, -1):
        if p_carrier[i] <= half:
            denom = p_carrier[i + 1] - p_carrier[i]
            frac = (half - p_carrier[i]) / denom if abs(denom) > EPS else 0.0
            left = float(fg[i] + frac * (fg[i + 1] - fg[i]))
            break
    for i in range(mid, fg.size - 1):
        if p_carrier[i] <= half:
            denom = p_carrier[i - 1] - p_carrier[i]
            frac = (p_carrier[i - 1] - half) / denom if abs(denom) > EPS else 0.0
            right = float(fg[i] - frac * (fg[i] - fg[i - 1]))
            break

    return left, right, flat_level


def estimate_symbol_rate(
    f: np.ndarray,
    psd: np.ndarray,
    bandwidth_hz: float,
    noise_psd: float,
) -> Dict[str, Any]:
    """Estime le rythme symbole par la largeur à mi-puissance de la PSD.

    Pour une porteuse SRRC, la PSD vaut la moitié de son niveau plat à
    ``±Rs/2``.  La largeur entre les deux points à -3 dB vaut donc ``Rs``.
    """
    df = float(f[1] - f[0])
    psd_smooth = _smooth_psd(psd, df, bandwidth_hz, fraction=0.02)

    n_grid = 1024
    fg = np.linspace(-bandwidth_hz / 2.0, bandwidth_hz / 2.0, n_grid)
    pg = np.interp(fg, f, psd_smooth)

    # Plusieurs niveaux de repli si le point à -3 dB est noyé dans le bruit.
    for level in (0.5, 0.6, 0.4, 0.7, 0.3):
        left, right, flat_level = _find_half_power_crossings(
            fg, pg, noise_psd, level
        )
        if left is not None and right is not None and right > left:
            rs = float(right - left)
            center = float(0.5 * (left + right))
            if rs > 0.0:
                return {
                    "symbol_rate_hz": rs,
                    "center_offset_hz": center,
                    "flat_psd": flat_level,
                    "relative_level": level,
                    "success": True,
                }

    # Repli : hypothèse d'un rolloff médian.
    return {
        "symbol_rate_hz": float(bandwidth_hz / 1.15),
        "center_offset_hz": 0.0,
        "flat_psd": float(np.max(pg)),
        "relative_level": None,
        "success": False,
    }


# ---------------------------------------------------------------------------
# Estimation du rythme par cyclospectre
# ---------------------------------------------------------------------------

def _cyclo_peak_from_signal(
    u: np.ndarray,
    fs: float,
    coarse_symbol_rate_hz: float,
    search_fraction: float,
    allow_doublet: bool = False,
) -> Dict[str, Any]:
    """Pic du cyclospectre d'un signal réel ``u``.

    ``u`` peut être ``|y|^2`` (enveloppe), ``Re(y)^2`` ou ``Im(y)^2``.
    Pour OQPSK, les raies à ``Rs`` des deux voies I et Q sont en opposition
    de phase dans ``|y|^2`` et s'annulent ; il faut donc les traiter
    séparément.  La fonction retourne la fréquence interpolée, la phase du
    pic et le calage temporel associé.

    Si ``allow_doublet`` est vrai et que la raie est dédoublée (cas OQPSK
    avec un résidu de porteuse), le milieu des deux pics est renvoyé comme
    fréquence, tandis que la phase reste évaluée sur le pic le plus fort.
    """
    n = int(u.size)
    if n < 64:
        return {"success": False, "reason": "canal trop court"}

    u = u - np.mean(u)

    # Soustraction d'une moyenne glissante d'un symbole : atténue les
    # composantes basses fréquences sans annuler la raie à Rs.
    ma_len = int(round(fs / max(coarse_symbol_rate_hz, EPS)))
    ma_len = max(3, ma_len)
    if ma_len % 2 == 0:
        ma_len += 1
    ma_len = min(ma_len, n - 1 if n % 2 == 0 else n)
    if ma_len >= 3:
        u = u - uniform_filter1d(u, size=ma_len, mode="nearest")

    window = hann(n, sym=True)
    spectrum = np.fft.fft(u * window)
    df = fs / n
    freqs_pos = np.arange(n, dtype=np.float64) * df

    lo = max(0.0, (1.0 - search_fraction) * coarse_symbol_rate_hz)
    hi = min(fs, (1.0 + search_fraction) * coarse_symbol_rate_hz)
    idx = np.where((freqs_pos >= lo) & (freqs_pos <= hi))[0]
    idx = idx[(idx >= 1) & (idx <= n - 2)]
    if idx.size < 3:
        return {"success": False, "reason": "bande de recherche vide"}

    mags = np.abs(spectrum[idx])
    peak_pos = int(np.argmax(mags))
    j = int(idx[peak_pos])

    a = float(np.abs(spectrum[j - 1]))
    b = float(np.abs(spectrum[j]))
    c = float(np.abs(spectrum[j + 1]))
    denom = a - 2.0 * b + c
    delta = 0.5 * (a - c) / denom if abs(denom) > EPS else 0.0
    peak_freq = float((j + delta) * df)

    # Dédoublement de la raie (OQPSK avec résidu de porteuse).  Les deux
    # composantes sont symétriques autour de Rs : leur milieu est un
    # estimateur non biaisé, même si l'une des deux est plus forte.
    doublet = False
    second_freq = float("nan")
    if allow_doublet:
        loc = np.where(
            (mags[1:-1] > mags[:-2]) & (mags[1:-1] > mags[2:])
        )[0] + 1

        def _interp_freq(k_loc: int) -> float:
            jj = int(idx[k_loc])
            aa = float(np.abs(spectrum[jj - 1]))
            bb = float(np.abs(spectrum[jj]))
            cc = float(np.abs(spectrum[jj + 1]))
            dd = aa - 2.0 * bb + cc
            ee = 0.5 * (aa - cc) / dd if abs(dd) > EPS else 0.0
            return float((jj + ee) * df)

        sep_max = max(int(round(0.10 * coarse_symbol_rate_hz / df)), 3)
        others = loc[(np.abs(idx[loc] - j) >= 2) &
                     (np.abs(idx[loc] - j) <= sep_max)]
        # Parmi les autres maxima, choisir celui dont le milieu avec le pic
        # principal est le plus proche du Rs grossier de la PSD.  Cela
        # identifie la composante symétrique du doublet même lorsqu'elle
        # n'est pas la deuxième plus forte.
        best_mid = None
        best_dist = np.inf
        for k2 in others:
            if mags[k2] < 0.20 * mags[peak_pos]:
                continue
            f2 = _interp_freq(int(k2))
            if f2 <= 0.0:
                continue
            mid = 0.5 * (peak_freq + f2)
            dist = abs(mid - coarse_symbol_rate_hz)
            if dist < best_dist:
                best_dist = dist
                best_mid = (f2, mid)
        if best_mid is not None and best_dist <= 0.02 * coarse_symbol_rate_hz:
            second_freq, mid_freq = best_mid
            if second_freq > 0.0 and peak_freq > 0.0:
                doublet = True
                # Le milieu est mémorisé via second_freq et peak_freq.

    # Phase à la fréquence interpolée, avec origine temporelle centrée.
    centered_index = np.arange(n, dtype=np.float64) - 0.5 * (n - 1)
    peak_complex = np.sum(
        u * window * np.exp(-1j * 2.0 * np.pi * peak_freq * centered_index / fs)
    )
    peak_phase = float(np.angle(peak_complex))
    peak_magnitude = float(np.abs(peak_complex))

    # Fond local : médiane du module dans la bande, loin du pic.
    keep = idx[(idx < j - 4) | (idx > j + 4)]
    if keep.size > 10:
        background = float(np.median(np.abs(spectrum[keep])))
    else:
        background = float(np.median(mags))
    prominence_db = float(
        20.0 * np.log10((b + EPS) / (background + EPS))
    )

    # Calage temporel des instants symboles (phase du pic le plus fort).
    tau_s = (
        np.pi * peak_freq * (n - 1) / fs - peak_phase
    ) / (2.0 * np.pi * peak_freq)
    tau_s = float(tau_s % (1.0 / peak_freq))
    tau_samples = float((tau_s * fs) % (fs / peak_freq))

    # Fréquence publiée : milieu du doublet s'il existe.
    rate_hz = (
        0.5 * (peak_freq + second_freq) if doublet else peak_freq
    )

    # Séries réduites à la bande de recherche, pour la figure.
    band_db = 20.0 * np.log10(np.maximum(np.abs(spectrum[idx]), EPS))
    band_db -= float(np.median(band_db))

    return {
        "success": True,
        "symbol_rate_hz": float(rate_hz),
        "peak_phase_rad": peak_phase,
        "peak_magnitude": peak_magnitude,
        "prominence_db": prominence_db,
        "peak_bin": j,
        "bin_delta": float(delta),
        "doublet": bool(doublet),
        "peak_freq_hz": float(peak_freq),
        "second_peak_hz": float(second_freq),
        "search_low_hz": float(lo),
        "search_high_hz": float(hi),
        "background_magnitude": background,
        "timing_offset_s": tau_s,
        "timing_offset_samples": tau_samples,
        "band_freqs_hz": freqs_pos[idx],
        "band_magnitude_db": band_db,
        "coarse_symbol_rate_hz": float(coarse_symbol_rate_hz),
    }


def _estimate_cyclo_cfo(
    y: np.ndarray,
    fs: float,
    coarse_symbol_rate_hz: float,
    max_samples: Optional[int] = None,
) -> Tuple[float, float]:
    """Estime le CFO résiduel par la raie de puissance M-ième.

    La raie d'ordre 4 est utilisée en priorité (QPSK, OQPSK, QAM, APSK) ;
    l'ordre 8 n'est essayé que si elle est faible (8PSK).  La recherche est
    limitée à ±2 % de ``Rs`` pour éviter les raies propres à la modulation.
    Retourne ``(cfo_hz, prominence_db)``.

    ``max_samples`` borne la FFT à un bloc central (P7) ; l'estimation du
    CFO ne dépend pas de la durée totale.
    """
    if max_samples is not None and max_samples > 0 and y.size > max_samples:
        start = (y.size - int(max_samples)) // 2
        y = y[start:start + int(max_samples)]
    n = int(y.size)
    if n < 64:
        return 0.0, -np.inf
    window = hann(n, sym=True)
    freqs = np.fft.fftshift(np.fft.fftfreq(n, d=1.0 / fs))
    df = fs / n
    best_cfo = 0.0
    best_prom = -np.inf
    for order in (4, 8):
        u = y ** order
        spectrum = np.fft.fftshift(np.fft.fft(u * window))
        limit = float(order) * 0.02 * coarse_symbol_rate_hz
        idx = np.where(np.abs(freqs) <= limit)[0]
        idx = idx[(idx >= 1) & (idx <= n - 2)]
        if idx.size < 3:
            continue
        j = int(idx[np.argmax(np.abs(spectrum[idx]))])
        a = float(np.abs(spectrum[j - 1]))
        b = float(np.abs(spectrum[j]))
        c = float(np.abs(spectrum[j + 1]))
        den = a - 2.0 * b + c
        delta = 0.5 * (a - c) / den if abs(den) > EPS else 0.0
        peak_freq = float(freqs[j] + delta * df)
        background = float(np.median(np.abs(spectrum[idx])) + EPS)
        prom = float(20.0 * np.log10((b + EPS) / background))
        if prom > best_prom:
            best_prom = prom
            best_cfo = peak_freq / float(order)
        if order == 4 and prom >= 10.0:
            break
    return float(best_cfo), float(best_prom)


def estimate_cyclospectrum(
    y: np.ndarray,
    fs: float,
    coarse_symbol_rate_hz: float,
    search_fraction: float = DEFAULT_CYCLO_SEARCH_FRACTION,
    allow_rail_doublet: bool = True,
    max_samples: Optional[int] = DEFAULT_CYCLO_MAX_SAMPLES,
) -> Dict[str, Any]:
    """Estime ``Rs`` par le cyclospectre, robuste à OQPSK.

    Trois statistiques sont évaluées :
      * ``|y|^2`` (enveloppe), adaptée à QPSK/8PSK/APSK ;
      * ``Re(y)^2`` et ``Im(y)^2``, qui conservent la raie à ``Rs`` de
        chaque voie et restent valides pour OQPSK (les deux raies s'y
        annulent dans ``|y|^2`` à cause du décalage d'un demi-symbole)
        ainsi que pour les modulations QAM.

    La statistique la plus proéminente est retenue pour ``Rs``.  Les
    calages temporels des voies I et Q sont conservés séparément afin que
    la démodulation OQPSK puisse prélever I et Q au bon instant.

    La phase du pic est évaluée à la fréquence interpolée par une DTFT
    centrée sur l'enregistrement, ce qui donne le calage temporel :

        tau = (pi * Rs * (N-1) / Fs - phase) / (2*pi*Rs)   [mod 1/Rs]

    ``tau`` est exprimé par rapport au début du canal IQ.
    """
    n = int(y.size)
    if n < 64:
        return {"success": False, "reason": "canal trop court"}

    # P7 : borner la FFT à un bloc central.  Le calage temporel est ensuite
    # ramené à l'origine du canal complet, de sorte que ``tau`` garde la
    # même signification qu'avant.
    block_start = 0
    if (
        max_samples is not None
        and int(max_samples) >= CYCLO_MIN_BLOCK_SAMPLES
        and n > int(max_samples)
    ):
        block_start = (n - int(max_samples)) // 2
        y = y[block_start:block_start + int(max_samples)]
        n = int(y.size)

    candidates = {
        "envelope": np.abs(y) ** 2,
        "i_rail": np.real(y) ** 2,
        "q_rail": np.imag(y) ** 2,
    }
    results: Dict[str, Dict[str, Any]] = {}
    for key, u in candidates.items():
        try:
            results[key] = _cyclo_peak_from_signal(
                u, fs, coarse_symbol_rate_hz, search_fraction,
                allow_doublet=(
                    allow_rail_doublet and key in ("i_rail", "q_rail")
                ),
            )
        except Exception as exc:  # pragma: no cover - garde-fou
            results[key] = {"success": False, "reason": str(exc)}

    if block_start:
        start_s = block_start / fs
        for item in results.values():
            if not item.get("success"):
                continue
            rate = float(item["symbol_rate_hz"])
            if rate <= 0.0:
                continue
            tau = (float(item["timing_offset_s"]) + start_s) % (1.0 / rate)
            item["timing_offset_s"] = float(tau)
            item["timing_offset_samples"] = float(
                (tau * fs) % (fs / rate)
            )

    valid = {k: v for k, v in results.items() if v.get("success")}
    if not valid:
        return {"success": False, "reason": "aucune statistique exploitable"}

    # Pour OQPSK, les voies I et Q donnent deux raies fortes et cohérentes,
    # tandis que l'enveloppe est presque annulée.  On privilégie donc les
    # voies lorsque leur proéminence dépasse nettement celle de l'enveloppe
    # et que leurs deux estimations de Rs concordent.
    best_key = max(valid, key=lambda k: valid[k]["prominence_db"])
    env = results.get("envelope", {})
    i_rail = results.get("i_rail", {})
    q_rail = results.get("q_rail", {})
    if (
        i_rail.get("success") and q_rail.get("success")
        and env.get("success")
        and min(i_rail["prominence_db"], q_rail["prominence_db"])
            >= env["prominence_db"] + 3.0
        and abs(i_rail["symbol_rate_hz"] - q_rail["symbol_rate_hz"])
            <= 0.005 * max(i_rail["symbol_rate_hz"], EPS)
    ):
        best_key = "i_rail"
    best = valid[best_key]

    def _candidate_summary(key: str) -> Dict[str, Any]:
        v = results.get(key, {})
        if not v.get("success"):
            return {"success": False, "reason": v.get("reason", "échec")}
        return {
            "success": True,
            "symbol_rate_hz": float(v["symbol_rate_hz"]),
            "prominence_db": float(v["prominence_db"]),
            "timing_offset_s": float(v["timing_offset_s"]),
            "peak_phase_rad": float(v["peak_phase_rad"]),
        }

    return {
        "success": True,
        "symbol_rate_hz": float(best["symbol_rate_hz"]),
        "peak_phase_rad": float(best["peak_phase_rad"]),
        "peak_magnitude": float(best["peak_magnitude"]),
        "prominence_db": float(best["prominence_db"]),
        "peak_bin": int(best["peak_bin"]),
        "bin_delta": float(best["bin_delta"]),
        "search_low_hz": float(best["search_low_hz"]),
        "search_high_hz": float(best["search_high_hz"]),
        "background_magnitude": float(best["background_magnitude"]),
        "timing_offset_s": float(best["timing_offset_s"]),
        "timing_offset_samples": float(best["timing_offset_samples"]),
        "band_freqs_hz": best["band_freqs_hz"],
        "band_magnitude_db": best["band_magnitude_db"],
        "coarse_symbol_rate_hz": float(coarse_symbol_rate_hz),
        "statistic": best_key,
        "n_samples_used": int(n),
        "block_start_s": float(block_start / fs),
        "timing_offset_i_s": (
            float(results["i_rail"]["timing_offset_s"])
            if results["i_rail"].get("success") else float("nan")
        ),
        "timing_offset_q_s": (
            float(results["q_rail"]["timing_offset_s"])
            if results["q_rail"].get("success") else float("nan")
        ),
        "candidates": {
            "envelope": _candidate_summary("envelope"),
            "i_rail": _candidate_summary("i_rail"),
            "q_rail": _candidate_summary("q_rail"),
        },
    }


# ---------------------------------------------------------------------------
# Estimation du rolloff
# ---------------------------------------------------------------------------

def estimate_rolloff(
    f: np.ndarray,
    psd: np.ndarray,
    bandwidth_hz: float,
    symbol_rate_hz: float,
    center_offset_hz: float,
    fit_fraction: float = 0.495,
) -> Dict[str, Any]:
    """Ajuste la forme SRRC au spectre pour estimer le rolloff.

    Une recherche fine donne ``rolloff_raw``.  La valeur publiée
    ``rolloff`` est arrondie au jeu du simulateur.  Le résidu et l'écart
    au second meilleur rolloff fournissent un indicateur de confiance.

    ``fit_fraction`` limite la bande d'ajustement à
    ``±fit_fraction × B``.  La valeur par défaut couvre presque tout le
    canal ; une valeur plus petite (P3) sert de contre-essai pour détecter
    un biais de troncature par le filtre de canal.
    """
    df = float(f[1] - f[0])
    psd_smooth = _smooth_psd(psd, df, bandwidth_hz, fraction=0.005)

    n_grid = 1024
    fg = center_offset_hz + np.linspace(-bandwidth_hz / 2.0, bandwidth_hz / 2.0, n_grid)
    pg = np.interp(fg, f, psd_smooth)
    mask = np.abs(fg - center_offset_hz) <= fit_fraction * bandwidth_hz
    fg_rel = fg[mask] - center_offset_hz
    pg = pg[mask]

    if fg_rel.size < 16:
        return {
            "rolloff": 0.15,
            "rolloff_raw": 0.15,
            "residual": np.nan,
            "residual_second": np.nan,
            "margin": 0.0,
            "success": False,
            "model": None,
            "grid_hz": fg_rel,
            "psd": pg,
            "saturated": False,
            "edge_fraction": np.nan,
            "fit_fraction": float(fit_fraction),
        }

    def fit_at(alpha: float) -> Tuple[float, np.ndarray, float, float]:
        template = raised_cosine_psd(fg_rel, symbol_rate_hz, alpha)
        design = np.column_stack([template, np.ones_like(template)])
        coef, _, _, _ = np.linalg.lstsq(design, pg, rcond=None)
        model = design @ coef
        residual = float(np.sum((pg - model) ** 2) / (np.sum(pg ** 2) + EPS))
        return residual, model, float(coef[0]), float(coef[1])

    # Recherche fine du rolloff continu.
    alphas = np.arange(ROLLOFF_MIN, ROLLOFF_MAX + 0.5 * ROLLOFF_STEP, ROLLOFF_STEP)
    best = (np.inf, 0.15)
    for alpha in alphas:
        residual, _, _, _ = fit_at(float(alpha))
        if residual < best[0]:
            best = (residual, float(alpha))
    rolloff_raw = best[1]

    # Résidus sur le jeu discret : sert à la confiance et au choix publié.
    discrete = []
    for alpha in ROLLOFFS:
        residual, _, _, _ = fit_at(alpha)
        discrete.append((residual, alpha))
    discrete.sort(key=lambda item: item[0])
    best_residual, best_alpha = discrete[0]
    second_residual = discrete[1][0] if len(discrete) > 1 else best_residual

    # La valeur publiée reste dans le jeu du simulateur.
    rolloff = float(best_alpha)

    # Modèle final pour la figure.
    _, model, amp, noise = fit_at(rolloff)

    # P3.5 : un optimum collé à une borne n'est pas une mesure.
    saturated = bool(
        rolloff_raw <= ROLLOFF_MIN + ROLLOFF_SATURATION_EPS
        or rolloff_raw >= ROLLOFF_MAX - ROLLOFF_SATURATION_EPS
    )
    edge_fraction = (
        float(symbol_rate_hz * (1.0 + rolloff_raw) / bandwidth_hz)
        if symbol_rate_hz > 0.0 and bandwidth_hz > 0.0 else float("nan")
    )

    return {
        "rolloff": rolloff,
        "rolloff_raw": float(rolloff_raw),
        "residual": float(best_residual),
        "residual_second": float(second_residual),
        "margin": float(second_residual - best_residual),
        "success": True,
        "model": model,
        "model_amplitude": amp,
        "model_noise": noise,
        "grid_hz": fg_rel,
        "psd": pg,
        "saturated": saturated,
        "edge_fraction": edge_fraction,
        "fit_fraction": float(fit_fraction),
    }


# ---------------------------------------------------------------------------
# Classification de modulation
# ---------------------------------------------------------------------------

def modulation_features(y: np.ndarray) -> Dict[str, float]:
    """Calcule les moments utiles à la classification.

    - ``m4`` : moment d'ordre 4 de l'enveloppe ;
    - ``p4`` : amplitude de la raie à la fréquence ``4 f`` du signal
      ``y^4`` (forte pour QPSK/OQPSK/16QAM) ;
    - ``p8`` : amplitude de la raie du signal ``y^8`` (QPSK, 8PSK et
      certaines constellations d'ordre supérieur).

    Le signal doit être fourni à 8 échantillons/symbole pour éviter
    l'aliasing des moments d'ordre élevé ; les seuils de classification
    sont calibrés dans ces conditions.
    """
    y = y / np.sqrt(np.mean(np.abs(y) ** 2) + EPS)
    m4 = float(np.mean(np.abs(y) ** 4))

    n = int(y.size)
    window = hann(n, sym=False)
    coherent_gain = float(np.sum(window)) + EPS
    p4 = float(np.max(np.abs(np.fft.fft((y ** 4) * window))) / coherent_gain)
    p8 = float(np.max(np.abs(np.fft.fft((y ** 8) * window))) / coherent_gain)

    return {"m4": m4, "p4": p4, "p8": p8}


def iq_offset_ratio(
    y_up: np.ndarray,
    fs_up: float,
    symbol_rate_hz: float,
    timing_offset_s: float,
) -> Optional[float]:
    """Rapport d'énergie I/Q à un demi-symbole, pour QPSK vs OQPSK.

    On compare l'énergie totale ``|y|²`` à l'instant symbole et à
    ``±T/2``.  Pour QPSK, les deux voies sont actives à l'instant symbole
    et l'énergie y est plus forte qu'à ``±T/2``.  Pour OQPSK, une seule
    voie est active à chaque instant : les deux énergies sont comparables.

    La statistique est invariante à la fréquence porteuse résiduelle et à
    la phase, puisqu'elle n'utilise que ``|y|²``.
    """
    n = int(y_up.size)
    if n < 64 or symbol_rate_hz <= 0.0 or fs_up <= 0.0:
        return None

    period = 1.0 / symbol_rate_hz
    sps = fs_up / symbol_rate_hz
    tau = float(timing_offset_s)
    if not np.isfinite(tau):
        tau = 0.0
    tau = tau % period

    n_symbols = int(np.floor((n / fs_up - tau) / period)) - 1
    if n_symbols < 16:
        return None

    k = np.arange(n_symbols, dtype=np.float64)
    pos0 = (tau + k * period) * fs_up
    valid = (pos0 - sps / 2.0 >= 0.0) & (pos0 + sps / 2.0 < n - 1)
    if int(valid.sum()) < 16:
        return None
    pos0 = pos0[valid]

    power = np.abs(y_up) ** 2
    grid = np.arange(n, dtype=np.float64)
    e0 = float(np.mean(np.interp(pos0, grid, power)))
    e_plus = float(np.mean(np.interp(pos0 + sps / 2.0, grid, power)))
    e_minus = float(np.mean(np.interp(pos0 - sps / 2.0, grid, power)))
    if e_plus <= EPS or e_minus <= EPS:
        return None

    return float(min(e0 / e_plus, e0 / e_minus))


def _normalized_template(
    radii: Sequence[float],
    weights: Sequence[float],
) -> Tuple[np.ndarray, np.ndarray]:
    """Normalise un gabarit radial à une puissance moyenne unitaire."""
    radii_arr = np.asarray(radii, dtype=np.float64)
    weights_arr = np.asarray(weights, dtype=np.float64)
    weights_arr = weights_arr / max(float(np.sum(weights_arr)), EPS)
    rms = float(np.sqrt(np.sum(weights_arr * radii_arr ** 2)))
    return radii_arr / max(rms, EPS), weights_arr


def _constellation_template(
    label: str,
    radii: Sequence[float],
    weights: Sequence[float],
    counts: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Gabarit radial avec ses paramètres de constellation.

    ``radii`` sont les rapports de rayons bruts (R1 = 1) et ``counts`` le
    nombre de points par anneau pour les APSK.  Ces valeurs permettent au
    démodulateur de reconstruire la constellation exacte du MODCOD.
    """
    template_radii, template_weights = _normalized_template(radii, weights)
    return {
        "label": label,
        "radii": np.asarray(radii, dtype=np.float64),
        "counts": None if counts is None else tuple(int(c) for c in counts),
        "template_radii": template_radii,
        "template_weights": template_weights,
    }


# Les rapports de rayons des APSK dépendent du MODCOD (EN 302 307-1/-2).
# Un gabarit unique par famille rejetait à tort les constellations dont
# le rapport diffère, par exemple la 32APSK 11/15 de DVB-S2X.
CONSTELLATION_TEMPLATES: Dict[str, List[Dict[str, Any]]] = {
    "QPSK": [
        _constellation_template("single ring", [1.0], [1.0]),
    ],
    "8PSK": [
        _constellation_template("single ring", [1.0], [1.0]),
    ],
    "8APSK": [
        _constellation_template(
            "DVB-S2X 2+4+2 100/180",
            [1.0, 5.32, 6.8], [2, 4, 2], (2, 4, 2)
        ),
        _constellation_template(
            "DVB-S2X 2+4+2 104/180",
            [1.0, 6.39, 8.0], [2, 4, 2], (2, 4, 2)
        ),
    ],
    "16QAM": [
        _constellation_template(
            "square 16QAM",
            [np.sqrt(2.0), np.sqrt(10.0), np.sqrt(18.0)],
            [4.0, 8.0, 4.0],
        ),
    ],
    "16APSK": [
        _constellation_template("DVB-S2 2/3", [1.0, 3.15], [4, 12], (4, 12)),
        _constellation_template("DVB-S2 3/4", [1.0, 2.85], [4, 12], (4, 12)),
        _constellation_template("DVB-S2 4/5", [1.0, 2.75], [4, 12], (4, 12)),
        _constellation_template("DVB-S2 5/6", [1.0, 2.70], [4, 12], (4, 12)),
        _constellation_template("DVB-S2 8/9", [1.0, 2.60], [4, 12], (4, 12)),
        _constellation_template("DVB-S2 9/10", [1.0, 2.57], [4, 12], (4, 12)),
    ],
    "32APSK": [
        _constellation_template(
            "DVB-S2 3/4", [1.0, 2.84, 5.27], [4, 12, 16], (4, 12, 16)
        ),
        _constellation_template(
            "DVB-S2 4/5", [1.0, 2.72, 4.87], [4, 12, 16], (4, 12, 16)
        ),
        _constellation_template(
            "DVB-S2 5/6", [1.0, 2.64, 4.64], [4, 12, 16], (4, 12, 16)
        ),
        _constellation_template(
            "DVB-S2 8/9", [1.0, 2.54, 4.33], [4, 12, 16], (4, 12, 16)
        ),
        _constellation_template(
            "DVB-S2 9/10", [1.0, 2.53, 4.30], [4, 12, 16], (4, 12, 16)
        ),
        # DVB-S2X 4+8+4+16 (EN 302 307-2 Table 12e) : rayons différents
        # et deux anneaux proches que le GMM peut fusionner.
        _constellation_template(
            "DVB-S2X 4+8+4+16 128/180",
            [1.0, 2.6, 2.99, 5.6], [4, 8, 4, 16], (4, 8, 4, 16)
        ),
        _constellation_template(
            "DVB-S2X 4+8+4+16 132/180",
            [1.0, 2.6, 2.86, 5.6], [4, 8, 4, 16], (4, 8, 4, 16)
        ),
        _constellation_template(
            "DVB-S2X 4+8+4+16 140/180",
            [1.0, 2.8, 3.08, 5.6], [4, 8, 4, 16], (4, 8, 4, 16)
        ),
    ],
    "64APSK": [
        _constellation_template(
            "DVB-S2X 16+16+16+16 128/180",
            [1.0, 1.88, 2.72, 3.95],
            [16, 16, 16, 16], (16, 16, 16, 16)
        ),
        _constellation_template(
            "DVB-S2X 4+12+20+28 132/180",
            [1.0, 2.4, 4.3, 7.0],
            [4, 12, 20, 28], (4, 12, 20, 28)
        ),
        _constellation_template(
            "DVB-S2X 8+16+20+20 7/9-4/5",
            [1.0, 2.2, 3.6, 5.2],
            [8, 16, 20, 20], (8, 16, 20, 20)
        ),
        _constellation_template(
            "DVB-S2X 8+16+20+20 5/6",
            [1.0, 2.2, 3.5, 5.0],
            [8, 16, 20, 20], (8, 16, 20, 20)
        ),
    ],
}


def _shared_gmm_1d(
    x: np.ndarray,
    n_components: int,
    iterations: int = 80,
) -> Dict[str, Any]:
    """Mélange gaussien 1D à variance partagée, pour compter les anneaux.

    Une variance commune évite qu'un anneau unique soit artificiellement
    scindé en deux composantes de largeur quasi nulle à haut SNR.  Pour les
    constellations à anneaux rapprochés (64APSK 4 anneaux), deux
    initialisations déterministes (quantiles et espacement régulier) sont
    essayées afin d'éviter les optima locaux qui fusionnent deux anneaux
    intérieurs.
    """
    x = np.asarray(x, dtype=np.float64)
    n = int(x.size)
    k = int(max(1, n_components))
    if n < 16:
        return {
            "weights": np.ones(k) / k,
            "means": np.full(k, float(np.mean(x)) if n else 0.0),
            "sigma": 1.0,
            "loglik": -np.inf,
        }
    if k == 1:
        mean = float(np.mean(x))
        variance = max(float(np.var(x)), CONSTELLATION_SIGMA_FLOOR ** 2)
        loglik = float(-0.5 * n * np.log(2.0 * np.pi * variance)
                       - 0.5 * n)
        return {
            "weights": np.ones(1),
            "means": np.asarray([mean]),
            "sigma": float(np.sqrt(variance)),
            "loglik": loglik,
        }

    def _run_em(init_means: np.ndarray) -> Dict[str, Any]:
        means = np.asarray(init_means, dtype=np.float64).copy()
        if means.size != k or not np.all(np.isfinite(means)):
            means = np.quantile(x, (np.arange(k) + 0.5) / k)
        weights = np.full(k, 1.0 / k)
        # Variance initiale : distance quadratique moyenne à la composante
        # la plus proche ; une variance globale trop large fusionne les
        # anneaux rapprochés dès la première itération.
        nearest = np.min(
            (x[:, None] - means[None, :]) ** 2, axis=1
        )
        variance = max(
            float(np.mean(nearest)), CONSTELLATION_SIGMA_FLOOR ** 2
        )
        prev = -np.inf
        loglik = -np.inf
        for _ in range(iterations):
            log_comp = (
                np.log(np.maximum(weights, EPS))[None, :]
                - 0.5 * (x[:, None] - means[None, :]) ** 2 / variance
                - 0.5 * np.log(variance)
            )
            shift = np.max(log_comp, axis=1, keepdims=True)
            log_sum = shift + np.log(
                np.sum(np.exp(log_comp - shift), axis=1, keepdims=True)
            )
            resp = np.exp(log_comp - log_sum)
            nk = np.sum(resp, axis=0) + EPS
            weights = nk / n
            means = np.sum(resp * x[:, None], axis=0) / nk
            variance = max(
                float(np.sum(
                    resp * (x[:, None] - means[None, :]) ** 2
                ) / n),
                CONSTELLATION_SIGMA_FLOOR ** 2,
            )
            loglik = float(np.sum(log_sum))
            if abs(loglik - prev) < 1e-7 * n:
                break
            prev = loglik
        order = np.argsort(means)
        return {
            "weights": weights[order],
            "means": means[order],
            "sigma": float(np.sqrt(variance)),
            "loglik": loglik,
        }

    q_sorted = np.sort(x)
    low = float(q_sorted[int(0.01 * (n - 1))])
    high = float(q_sorted[int(0.99 * (n - 1))])
    inits = [
        np.quantile(x, (np.arange(k) + 0.5) / k),
        np.linspace(low, high, k),
    ]
    best = None
    for init in inits:
        fit = _run_em(init)
        if best is None or fit["loglik"] > best["loglik"]:
            best = fit
    assert best is not None
    return best


def _merge_close_rings(
    means: np.ndarray,
    weights: np.ndarray,
    sigma: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fusionne les composantes séparées de moins de 1,5 sigma."""
    if means.size == 0:
        return means, weights
    merged_m = [float(means[0])]
    merged_w = [float(weights[0])]
    for mu, w in zip(means[1:], weights[1:]):
        if abs(float(mu) - merged_m[-1]) <= 1.5 * max(sigma, EPS):
            total = merged_w[-1] + float(w)
            merged_m[-1] = (
                merged_m[-1] * merged_w[-1] + float(mu) * float(w)
            ) / max(total, EPS)
            merged_w[-1] = total
        else:
            merged_m.append(float(mu))
            merged_w.append(float(w))
    return np.asarray(merged_m), np.asarray(merged_w)


def _radial_template_ks(
    r: np.ndarray,
    radii: np.ndarray,
    weights: np.ndarray,
    sigma: float,
) -> float:
    """Distance KS entre la CDF radiale observée et un gabarit gaussien.

    Un facteur d'échelle (0,92–1,08) absorbe la normalisation résiduelle
    des symboles.  Plus la distance est faible, meilleur est l'accord.
    """
    if r.size < 64:
        return float("nan")
    rs = np.sort(r)
    n = int(rs.size)
    empirical = np.arange(1, n + 1) / n
    best = 1.0
    for scale in np.linspace(0.92, 1.08, 17):
        cdf = np.sum(
            weights[None, :]
            * ndtr((rs[:, None] - scale * radii[None, :]) / max(sigma, EPS)),
            axis=1,
        )
        d_plus = float(np.max(empirical - cdf))
        d_minus = float(np.max(cdf - (empirical - 1.0 / n)))
        best = min(best, max(d_plus, d_minus))
    return best


def constellation_symbols(
    y_up: np.ndarray,
    fs_up: float,
    symbol_rate_hz: float,
    rolloff: float,
) -> Optional[Dict[str, Any]]:
    """Filtre adapté SRRC puis prélève les symboles au meilleur calage.

    Le calage temporel est choisi en minimisant l'entropie de l'histogramme
    de ``|s|`` : un mauvais calage étale les anneaux et augmente
    l'entropie.  Cette recherche est indépendante du CFO (le module radial
    y est insensible).
    """
    if srrc_taps is None or symbol_rate_hz <= 0.0 or fs_up <= 0.0:
        return None
    n = int(y_up.size)
    if n < 256:
        return None
    sps = int(round(fs_up / symbol_rate_hz))
    if sps < 2 or sps > 32:
        return None
    alpha = float(np.clip(rolloff, 0.0, 1.0))

    try:
        taps = srrc_taps(sps, 16, alpha)
        z = upfirdn(taps, y_up)
        delay = (len(taps) - 1) // 2
        z = z[delay:delay + n]
    except Exception:
        return None
    if z.size < 256:
        return None

    period = 1.0 / symbol_rate_hz
    grid = np.arange(z.size, dtype=np.float64)
    best: Optional[Tuple[float, np.ndarray, float, str]] = None
    for frac in np.linspace(
        0.0, 1.0, CONSTELLATION_TIMING_STEPS, endpoint=False
    ):
        tau = float(frac) * period
        n_symbols = int(np.floor((z.size / fs_up - tau) / period)) - 1
        if n_symbols < 64:
            continue
        k = np.arange(n_symbols, dtype=np.float64)
        pos = (tau + k * period) * fs_up
        # Deux modes de prélèvement : I/Q au même instant (QPSK, QAM,
        # APSK) et Q décalé d'un demi-symbole (OQPSK).  Le mode qui
        # maximise la structure radiale (entropie minimale) est retenu.
        for mode, pos_q in (
            ("aligned", pos),
            ("offset_q", pos + 0.5 * period * fs_up),
        ):
            valid = (
                (pos >= 0.0) & (pos < z.size - 1)
                & (pos_q >= 0.0) & (pos_q < z.size - 1)
            )
            p_i = pos[valid]
            p_q = pos_q[valid]
            if p_i.size < 64:
                continue
            symbols = (
                np.interp(p_i, grid, z.real)
                + 1j * np.interp(p_q, grid, z.imag)
            )
            r = np.abs(symbols)
            r = r / max(float(np.sqrt(np.mean(r ** 2))), EPS)
            hist, _ = np.histogram(r, bins=np.linspace(0.0, 3.0, 90))
            p = hist.astype(np.float64) / max(float(np.sum(hist)), EPS)
            p = p[p > 0.0]
            entropy = float(-np.sum(p * np.log(p)))
            if best is None or entropy < best[0]:
                best = (entropy, symbols, float(frac), mode)

    if best is None:
        return None
    return {
        "symbols": best[1],
        "timing_fraction": best[2],
        "sampling": best[3],
        "entropy": best[0],
    }


def estimate_constellation(
    y_up: np.ndarray,
    fs_up: float,
    symbol_rate_hz: float,
    rolloff: float,
) -> Dict[str, Any]:
    """P2 : ajuste les gabarits de constellation au module des symboles.

    Le nombre d'anneaux est estimé par un mélange gaussien 1D (BIC), puis
    chaque gabarit (QPSK/8PSK, 16QAM, 16APSK, 32APSK) est comparé à la
    distribution radiale par une distance KS.  QPSK et 8PSK partagent la
    même distribution radiale : leur ordre est tranché par les moments et
    les raies, pas ici.
    """
    unavailable = {
        "available": False,
        "model": None,
        "model_variant": None,
        "ring_ratios": [],
        "ring_counts": [],
        "best_ks": float("nan"),
        "second_model": None,
        "second_ks": float("nan"),
        "n_rings": 0,
        "ring_means": [],
        "ring_weights": [],
        "sigma": float("nan"),
        "single_ring": False,
        "secondary_weight": float("nan"),
        "n_symbols": 0,
        "timing_fraction": float("nan"),
        "sampling": None,
        "ks_scores": {},
    }
    extracted = constellation_symbols(
        y_up, fs_up, symbol_rate_hz, rolloff
    )
    if extracted is None:
        return unavailable

    symbols = extracted["symbols"]
    n_symbols = int(symbols.size)
    if n_symbols < 256:
        return unavailable

    r = np.abs(symbols)
    r = r / max(float(np.sqrt(np.mean(r ** 2))), EPS)

    # Sous-échantillonnage déterministe pour borner le coût de l'ajustement.
    stride = max(1, int(np.ceil(r.size / CONSTELLATION_MAX_FIT_SYMBOLS)))
    r_fit = r[::stride]
    if r_fit.size < 128:
        return unavailable

    # Nombre d'anneaux par BIC (variance partagée : 2k paramètres).
    candidates = []
    for k in range(1, CONSTELLATION_MAX_GMM_RINGS + 1):
        fit = _shared_gmm_1d(r_fit, k)
        bic = -2.0 * float(fit["loglik"]) + 2.0 * k * np.log(r_fit.size)
        candidates.append((bic, k, fit))
    candidates.sort(key=lambda item: item[0])
    _, n_rings, ring_fit = candidates[0]
    means, weights = _merge_close_rings(
        np.asarray(ring_fit["means"]),
        np.asarray(ring_fit["weights"]),
        float(ring_fit["sigma"]),
    )
    significant = weights >= CONSTELLATION_MIN_RING_WEIGHT
    n_significant = int(np.sum(significant))
    sigma = float(ring_fit["sigma"])

    ks_scores: Dict[str, float] = {}
    variant_by_family: Dict[str, Dict[str, Any]] = {}
    for name, variants in CONSTELLATION_TEMPLATES.items():
        best_variant = None
        best_value = float("inf")
        for variant in variants:
            value = _radial_template_ks(
                r_fit,
                variant["template_radii"],
                variant["template_weights"],
                sigma,
            )
            if np.isfinite(value) and value < best_value:
                best_value = float(value)
                best_variant = variant
        if best_variant is not None:
            ks_scores[name] = best_value
            variant_by_family[name] = best_variant
    ordered = sorted(
        ((name, value) for name, value in ks_scores.items()
         if np.isfinite(value)),
        key=lambda item: item[1],
    )
    if not ordered:
        unavailable["n_rings"] = n_significant
        return unavailable

    best_model, best_ks = ordered[0]
    best_variant = variant_by_family.get(best_model, {})
    second_model, second_ks = (
        ordered[1] if len(ordered) > 1 else (None, float("nan"))
    )
    max_weight = float(np.max(weights)) if weights.size else 0.0
    secondary_weight = float(max(0.0, 1.0 - max_weight))
    single_ring = bool(
        n_significant <= 1
        or secondary_weight < CONSTELLATION_SINGLE_RING_WEIGHT
    )

    return {
        "available": True,
        "model": best_model,
        "model_variant": best_variant.get("label"),
        "ring_ratios": (
            [float(v) for v in best_variant.get("radii", [])]
            if best_variant else []
        ),
        "ring_counts": (
            list(best_variant.get("counts") or [])
            if best_variant else []
        ),
        "best_ks": float(best_ks),
        "second_model": second_model,
        "second_ks": float(second_ks),
        "n_rings": int(n_significant),
        "ring_means": [float(v) for v in means],
        "ring_weights": [float(v) for v in weights],
        "sigma": sigma,
        "single_ring": single_ring,
        "secondary_weight": secondary_weight,
        "n_symbols": n_symbols,
        "timing_fraction": extracted["timing_fraction"],
        "sampling": extracted.get("sampling"),
        "ks_scores": {k: float(v) for k, v in ks_scores.items()},
        # Symboles conservés pour l'indicateur de bruit de phase (P8).
        "symbols": symbols,
    }


def estimate_phase_noise(
    symbols: Optional[np.ndarray],
    symbol_rate_hz: float,
    modulation: str,
    max_symbols: int = 262144,
) -> Dict[str, Any]:
    """P8 : largeur de la raie M-ième, révélatrice du bruit de phase.

    Le signal est déjà échantillonné au rythme symbole.  Pour QPSK, 16QAM,
    16APSK et 32APSK, la puissance 4 donne une raie ; pour 8PSK, la
    puissance 8.  La largeur à -10 dB de cette raie, divisée par l'ordre M,
    estime la largeur de raie de la porteuse.  Un signal sans bruit de
    phase mesurable reste à quelques hertz ; les QPSK affectées du cas réel
    test4 atteignent 40 Hz.
    """
    unavailable = {
        "available": False,
        "order": 0,
        "linewidth_hz": float("nan"),
        "linewidth_mth_hz": float("nan"),
        "residual_cfo_hz": float("nan"),
        "flag": False,
    }
    if symbols is None:
        return unavailable
    s = np.asarray(symbols, dtype=np.complex128)
    if s.size < 1024 or symbol_rate_hz <= 0.0:
        return unavailable
    mod = str(modulation or "").upper().replace("-", "")
    if mod == "8PSK":
        order = 8
    elif mod == "8APSK":
        order = 2
    elif mod in (
        "QPSK", "OQPSK", "16QAM", "16APSK", "32APSK", "64APSK"
    ):
        order = 4
    else:
        return unavailable

    if s.size > max_symbols:
        step = int(np.ceil(s.size / float(max_symbols)))
        s = s[::step]
    s = s / max(float(np.sqrt(np.mean(np.abs(s) ** 2))), EPS)

    u = s ** order
    window = np.hanning(u.size)
    nfft = 1 << int(np.ceil(np.log2(max(2 * u.size, 1024))))
    spectrum = np.abs(np.fft.fftshift(np.fft.fft(u * window, nfft)))
    freqs = np.fft.fftshift(np.fft.fftfreq(nfft, d=1.0 / symbol_rate_hz))
    if not np.any(spectrum > 0.0):
        return unavailable
    peak_index = int(np.argmax(spectrum))
    peak = float(spectrum[peak_index])
    if peak <= 0.0:
        return unavailable

    level = 0.10 * peak  # largeur à -10 dB
    lo = peak_index
    while lo > 0 and spectrum[lo - 1] >= level:
        lo -= 1
    hi = peak_index
    while hi < spectrum.size - 1 and spectrum[hi + 1] >= level:
        hi += 1
    width_mth = float(freqs[hi] - freqs[lo])
    width_carrier = width_mth / float(order)
    warn_hz = (
        PHASE_NOISE_WARN_HZ
        if mod in ("QPSK", "OQPSK", "8PSK")
        else PHASE_NOISE_WARN_QAM_HZ
    )
    # La largeur mesurée ne peut pas descendre sous ~2 bins de la fenêtre.
    # Sur une porteuse à fort Rs et un bloc court, ce plancher dépasse le
    # seuil absolu : on signale alors une mesure limitée par la résolution
    # au lieu d'un faux bruit de phase.
    resolution_hz = float(symbol_rate_hz) / max(float(u.size), 1.0)
    resolution_limited = bool(width_mth < 2.0 * resolution_hz)
    flag = bool(
        width_carrier > warn_hz and not resolution_limited
    )
    return {
        "available": True,
        "order": int(order),
        "linewidth_hz": width_carrier,
        "linewidth_mth_hz": width_mth,
        "resolution_hz": resolution_hz,
        "resolution_limited": resolution_limited,
        "residual_cfo_hz": float(freqs[peak_index] / order),
        "flag": flag,
    }


def signal_quality_features(
    y: np.ndarray,
    f: np.ndarray,
    psd: np.ndarray,
    bandwidth_hz: float,
    max_samples: int = 200000,
) -> Dict[str, float]:
    """P1 : indicateurs de « modulabilité » d'un canal.

    - distance KS à une enveloppe de Rayleigh (bruit complexe gaussien) ;
    - kurtosis de l'enveloppe et intervalle de confiance par blocs ;
    - fraction annulaire 0,8–1,2 ;
    - planarité spectrale (entropie de Wiener de la PSD en bande).
    """
    y = np.asarray(y)
    if y.size > max_samples:
        start = (y.size - max_samples) // 2
        y = y[start:start + max_samples]
    r = np.abs(y).astype(np.float64)
    power = float(np.mean(r ** 2)) + EPS
    r = r / np.sqrt(power)
    n = int(r.size)

    rs = np.sort(r)
    rayleigh_cdf = 1.0 - np.exp(-rs ** 2)
    empirical = np.arange(1, n + 1) / n
    ks_rayleigh = float(max(
        np.max(empirical - rayleigh_cdf),
        np.max(rayleigh_cdf - (empirical - 1.0 / n)),
    ))

    ring_fraction = float(np.mean((r >= 0.8) & (r <= 1.2)))
    kurtosis = float(np.mean(r ** 4))
    n_blocks = 16
    if n >= 16 * n_blocks:
        blocks = np.array_split(r, n_blocks)
        block_kurt = np.asarray([np.mean(b ** 4) for b in blocks])
        kurtosis_ci = float(
            1.96 * np.std(block_kurt, ddof=1) / np.sqrt(n_blocks)
        )
    else:
        kurtosis_ci = float("nan")

    in_band = np.abs(f) <= bandwidth_hz / 2.0
    if np.any(in_band):
        p = psd[in_band].astype(np.float64)
        p = np.maximum(p, EPS)
        flatness = float(
            np.exp(np.mean(np.log(p))) / max(float(np.mean(p)), EPS)
        )
    else:
        flatness = float("nan")

    return {
        "ks_rayleigh": ks_rayleigh,
        "ring_fraction": ring_fraction,
        "kurtosis": kurtosis,
        "kurtosis_ci": kurtosis_ci,
        "psd_flatness": flatness,
    }


def _signal_kind(
    quality: Dict[str, float],
    cyclo_prominence_db: float,
    constellation: Dict[str, Any],
) -> str:
    """Décide ``carrier`` / ``noise`` / ``unknown`` (P1)."""
    ks = float(quality.get("ks_rayleigh", np.nan))
    ring = float(quality.get("ring_fraction", np.nan))
    prom = float(cyclo_prominence_db) if cyclo_prominence_db is not None else np.nan

    noise_like = (
        np.isfinite(ks)
        and np.isfinite(ring)
        and ks < NOISE_KS_MAX
        and abs(ring - NOISE_RING_FRACTION) < NOISE_RING_TOLERANCE
    )
    if noise_like and not (np.isfinite(prom) and prom >= NOISE_CYCLO_PROMINENCE_DB):
        return "noise"
    if (
        np.isfinite(ks)
        and ks < AMBIGUOUS_KS_MAX
        and not (np.isfinite(prom) and prom >= NOISE_CYCLO_PROMINENCE_DB)
    ):
        return "unknown"
    if (
        constellation.get("available")
        and np.isfinite(constellation.get("best_ks", np.nan))
        and float(constellation["best_ks"]) > CONSTELLATION_KS_REJECT
    ):
        return "unknown"
    return "carrier"


def _classify_psk_order(
    p8_corrected: float,
    offset_ratio: Optional[float],
    rolloff_raw: float,
    snr_db: float,
    rail_prominence_db: Optional[float],
) -> Dict[str, Any]:
    """Départage QPSK et OQPSK par les raies I²/Q² et l'énergie à T/2."""
    alpha = float(np.clip(rolloff_raw, ROLLOFFS[0], ROLLOFFS[-1]))
    # Seuil du rapport d'énergie I/Q, dépendant du rolloff.
    offset_threshold = 0.88 + 0.80 * alpha
    if offset_ratio is not None and np.isfinite(offset_ratio):
        offset_score = (float(offset_ratio) - offset_threshold) / 0.15
    else:
        offset_score = 0.0

    # La raie d'ordre 8 est exploitable à partir de ~6 dB.
    if snr_db is not None and np.isfinite(snr_db) and snr_db >= 6.0:
        p8_score = (float(p8_corrected) - P8_QPSK_THRESHOLD) / 0.25
        w_p8 = float(np.clip((snr_db - 4.0) / 6.0, 0.0, 1.0))
    else:
        p8_score = np.nan
        w_p8 = 0.0

    # Critère principal : les raies I²/Q² sont fortes pour OQPSK et
    # presque annulées dans |y|², alors que c'est l'inverse pour QPSK.
    rail_score = np.nan
    if rail_prominence_db is not None and np.isfinite(rail_prominence_db):
        # Score orienté comme les autres : positif -> QPSK,
        # négatif -> OQPSK.
        rail_score = -(float(rail_prominence_db) - 1.0) / 2.0

    if (
        np.isfinite(rail_score)
        and abs(float(rail_prominence_db) - 1.0) > 1.5
    ):
        score = rail_score + 0.25 * offset_score
        if np.isfinite(p8_score):
            score += 0.25 * p8_score
        decision = (
            "p4 élevé ; QPSK/OQPSK via raies I²/Q² vs enveloppe "
            "(p8 et énergie I/Q en appui)"
        )
    elif np.isfinite(p8_score):
        score = w_p8 * p8_score + (1.0 - w_p8) * offset_score
        decision = (
            "p4 élevé ; raie I²/Q² ambiguë ; QPSK/OQPSK via p8 "
            "et énergie I/Q à T/2"
        )
    else:
        score = offset_score
        decision = "p4 élevé ; QPSK/OQPSK via énergie I/Q à T/2"

    modulation = "QPSK" if score >= 0.0 else "OQPSK"
    margin = float(abs(score))
    confidence = float(np.clip(margin / 1.5, 0.0, 1.0))
    return {
        "modulation": modulation,
        "confidence": confidence,
        "margin": margin,
        "decision": decision,
        "p8_score": p8_score,
        "offset_score": offset_score,
        "rail_score": rail_score,
        "rail_prominence_db": rail_prominence_db,
    }


def _classify_modulation_moments(
    m4_corrected: float,
    p4_corrected: float,
    p8_corrected: float,
    offset_ratio: Optional[float],
    rolloff_raw: float,
    snr_db: float,
    rail_prominence_db: Optional[float] = None,
) -> Dict[str, Any]:
    """Classification historique par moments ``m4``/``p4``/``p8``.

    La classification est hiérarchique :

    - une raie d'ordre 4 notable (``p4c > 0,30``) indique QPSK, OQPSK ou
      16QAM ; le moment d'ordre 4 sépare 16QAM (≈1,50) des PSK (≈1,26) ;
    - QPSK et OQPSK sont départagés en priorité par la différence de
      proéminence entre les raies I²/Q² et celle de l'enveloppe : pour
      OQPSK, les raies des voies sont fortes alors que celle de ``|y|²``
      s'annule (décalage d'un demi-symbole) ; le rapport d'énergie I/Q à
      T/2 et la raie d'ordre 8 servent de critères secondaires ;
    - sans raie d'ordre 4, le moment d'ordre 4 sépare 8PSK (≈1,26),
      16APSK (≈1,43) et 32APSK (≈1,57).
    """
    if not (
        np.isfinite(m4_corrected)
        and np.isfinite(p4_corrected)
        and np.isfinite(p8_corrected)
    ):
        return {
            "modulation": "?",
            "confidence": 0.0,
            "margin": 0.0,
            "decision": "features non finies",
            "p8_score": np.nan,
            "offset_score": np.nan,
        }

    ####################################################################
    # Famille avec raie d'ordre 4 : QPSK / OQPSK / 16QAM
    ####################################################################
    if p4_corrected > P4_LIKE_THRESHOLD:
        if m4_corrected > M4_16QAM_THRESHOLD:
            margin = float(m4_corrected - M4_16QAM_THRESHOLD)
            confidence = float(np.clip(margin / 0.10, 0.0, 1.0))
            return {
                "modulation": "16QAM",
                "confidence": confidence,
                "margin": margin,
                "decision": "p4 élevé + m4 > 1,38",
                "p8_score": np.nan,
                "offset_score": np.nan,
            }

        return _classify_psk_order(
            p8_corrected=p8_corrected,
            offset_ratio=offset_ratio,
            rolloff_raw=rolloff_raw,
            snr_db=snr_db,
            rail_prominence_db=rail_prominence_db,
        )

    ####################################################################
    # Famille sans raie d'ordre 4 : 8PSK / 16APSK / 32APSK
    ####################################################################
    if m4_corrected < M4_8PSK_MAX:
        modulation = "8PSK"
        margin = float(M4_8PSK_MAX - m4_corrected)
        confidence = float(np.clip(margin / 0.08, 0.0, 1.0))
    elif m4_corrected < M4_16APSK_MAX:
        modulation = "16APSK"
        margin = float(min(
            m4_corrected - M4_8PSK_MAX,
            M4_16APSK_MAX - m4_corrected,
        ))
        confidence = float(np.clip(margin / 0.07, 0.0, 1.0))
    else:
        modulation = "32APSK"
        margin = float(m4_corrected - M4_16APSK_MAX)
        confidence = float(np.clip(margin / 0.08, 0.0, 1.0))

    return {
        "modulation": modulation,
        "confidence": confidence,
        "margin": margin,
        "decision": "p4 faible + m4 corrigé",
        "p8_score": np.nan,
        "offset_score": np.nan,
    }


def classify_modulation(
    m4_corrected: float,
    p4_corrected: float,
    p8_corrected: float,
    offset_ratio: Optional[float],
    rolloff_raw: float,
    snr_db: float,
    rail_prominence_db: Optional[float] = None,
    constellation: Optional[Dict[str, Any]] = None,
    timing_reliable: bool = True,
) -> Dict[str, Any]:
    """Classe la modulation en fusionnant moments et constellation (P2).

    Les moments ``m4/p4/p8`` et les raies I²/Q² restent le juge de l'ordre
    PSK (QPSK vs OQPSK vs 8PSK).  L'ajustement radial tranche les familles
    d'amplitude (16QAM, 16APSK, 32APSK) et peut corriger un ``m4`` biaisé
    par un anneau secondaire ou du bruit.  La décision finale conserve la
    trace du classifieur aveugle et un drapeau de désaccord.

    ``timing_reliable`` provient du pic cyclospectral.  Quand il est faux,
    la référence de temps est mal définie : aucune modulation PSK n'est
    publiée avec une confiance élevée, et la constellation d'amplitude est
    préférée aux moments.  Le libellé affichable est alors suffixé d'un
    ``?`` (``modulation_label``), tandis que ``modulation`` reste une
    valeur exploitable par ``demodulate.py``.
    """
    legacy = _classify_modulation_moments(
        m4_corrected=m4_corrected,
        p4_corrected=p4_corrected,
        p8_corrected=p8_corrected,
        offset_ratio=offset_ratio,
        rolloff_raw=rolloff_raw,
        snr_db=snr_db,
        rail_prominence_db=rail_prominence_db,
    )
    result = dict(legacy)
    result.setdefault("rail_score", np.nan)
    result["modulation_blind_moments"] = legacy["modulation"]
    result["modulation_source"] = "moments"
    result["modulation_constellation"] = None
    result["modulation_constellation_ks"] = np.nan
    result["modulation_n_rings"] = np.nan
    result["modulation_ring_weights"] = []
    result["modulation_conflict"] = False
    result["modulation_ambiguous"] = False
    result["modulation_candidates"] = []

    def _finish(res: Dict[str, Any]) -> Dict[str, Any]:
        """Applique les règles de prudence liées au timing."""
        if not timing_reliable:
            res["modulation_ambiguous"] = True
            res["modulation_conflict"] = True
            res["confidence"] = min(
                float(res.get("confidence", 0.0)), 0.40
            )
            decision = str(res.get("decision", "")).strip()
            suffix = "timing non fiable"
            res["decision"] = (
                f"{decision} ; {suffix}" if decision else suffix
            )
        modulation = str(res.get("modulation", "?"))
        res["modulation_label"] = (
            f"{modulation}?" if res.get("modulation_ambiguous") else modulation
        )
        return res

    if constellation is None or not constellation.get("available"):
        return _finish(result)

    best = constellation.get("model")
    best_ks = float(constellation.get("best_ks", np.nan))
    single_ring = bool(constellation.get("single_ring", False))
    result["modulation_constellation"] = best
    result["modulation_constellation_ks"] = best_ks
    result["modulation_constellation_variant"] = constellation.get(
        "model_variant"
    )
    result["modulation_ring_ratios"] = list(
        constellation.get("ring_ratios", [])
    )
    result["modulation_ring_counts"] = list(
        constellation.get("ring_counts", [])
    )
    result["modulation_n_rings"] = int(constellation.get("n_rings", 0))
    result["modulation_ring_weights"] = list(
        constellation.get("ring_weights", [])
    )
    # Candidats encore compatibles avec la distribution radiale : ils sont
    # publiés avec la décision pour rendre l'ambiguïté explicite (test4 :
    # 16APSK/16QAM à 12–13 dB, indistinguables sur le seul module).
    ks_scores = constellation.get("ks_scores") or {}
    candidates = sorted(
        (
            (str(name), float(value))
            for name, value in ks_scores.items()
            if np.isfinite(value) and value <= CONSTELLATION_KS_AMBIGUOUS
        ),
        key=lambda item: item[1],
    )
    result["modulation_candidates"] = [
        {"modulation": name, "ks": value}
        for name, value in candidates[:3]
    ]

    if not np.isfinite(best_ks) or best_ks > CONSTELLATION_KS_REJECT:
        # Aucun gabarit ne décrit correctement les symboles : ne pas
        # inventer une modulation.  Le signal reste signalé comme
        # « unknown » par P1.
        result.update({
            "modulation": "?",
            "confidence": 0.0,
            "margin": 0.0,
            "decision": (
                f"constellation rejetée (KS={best_ks:.3f} > "
                f"{CONSTELLATION_KS_REJECT:.3f})"
            ),
            "modulation_source": "rejected",
        })
        return _finish(result)

    # Confiance intrinsèque du meilleur gabarit : 1 à KS ≤ 0,03, 0 à 0,09.
    ks_confidence = float(np.clip(
        (CONSTELLATION_KS_AMBIGUOUS - best_ks)
        / (CONSTELLATION_KS_AMBIGUOUS - 0.03),
        0.0, 1.0,
    ))

    if best in ("QPSK", "8PSK"):
        # La distribution radiale ne sépare pas QPSK et 8PSK : elle
        # confirme seulement l'anneau unique.  L'ordre PSK est tranché
        # par p4 et les raies.
        legacy_is_high_order = legacy["modulation"] in (
            "16QAM", "16APSK", "32APSK"
        )
        if (
            (not single_ring or best_ks > CONSTELLATION_KS_GOOD)
            and legacy_is_high_order
        ):
            # Un seul anneau mal affirmé ne suffit pas à casser un
            # classement d'ordre supérieur : on conserve la trace du
            # désaccord sans publier une fausse PSK.
            result.update({
                "confidence": min(float(legacy["confidence"]), 0.40),
                "decision": (
                    legacy["decision"]
                    + f" ; constellation PSK ambiguë (KS={best_ks:.3f})"
                ),
                "modulation_conflict": True,
            })
            return _finish(result)

        if not single_ring and best_ks > CONSTELLATION_KS_GOOD:
            result.update({
                "confidence": min(float(legacy["confidence"]), 0.40),
                "decision": legacy["decision"] + " ; constellation ambiguë",
                "modulation_conflict": True,
            })
            return _finish(result)

        if p4_corrected > P4_LIKE_THRESHOLD:
            psk = _classify_psk_order(
                p8_corrected=p8_corrected,
                offset_ratio=offset_ratio,
                rolloff_raw=rolloff_raw,
                snr_db=snr_db,
                rail_prominence_db=rail_prominence_db,
            )
        else:
            margin = float(M4_8PSK_MAX - m4_corrected)
            psk = {
                "modulation": "8PSK",
                "confidence": float(np.clip(margin / 0.08, 0.0, 1.0)),
                "margin": margin,
                "decision": "anneau unique ; p4 faible -> 8PSK",
                "p8_score": np.nan,
                "offset_score": np.nan,
                "rail_score": np.nan,
            }

        conflict = legacy["modulation"] not in (
            psk["modulation"], "QPSK", "OQPSK", "8PSK"
        ) and legacy["modulation"] != "?"
        result.update(psk)
        result["modulation_source"] = "constellation+psk"
        result["modulation_conflict"] = bool(conflict)
        result["confidence"] = float(np.clip(
            0.35 + 0.65 * ks_confidence, 0.0, 0.85
        )) if conflict else float(np.clip(
            0.5 * ks_confidence + 0.5 * psk["confidence"], 0.0, 1.0
        ))
        result["decision"] = psk["decision"] + (
            " ; anneau unique confirmé par constellation"
        )
        return _finish(result)

    # Une constellation d'amplitude calculée en échantillonnage aligné ne
    # doit pas masquer une OQPSK : le rapport d'énergie I/Q à T/2 vaut ~1
    # pour OQPSK (~1,2 pour QPSK/16QAM), et les raies I²/Q² sont fortes.
    offset_is_oqpsk = bool(
        offset_ratio is not None
        and np.isfinite(offset_ratio)
        and abs(float(offset_ratio) - 1.0) <= 0.01
    )
    if best in (
        "8APSK", "16QAM", "16APSK", "32APSK", "64APSK"
    ) and (
        legacy["modulation"] == "OQPSK"
        or offset_is_oqpsk
    ):
        offset_text = (
            f"{float(offset_ratio):.3f}"
            if offset_ratio is not None else "n/a"
        )
        rail_text = (
            f"{float(rail_prominence_db):.1f} dB"
            if rail_prominence_db is not None else "n/a"
        )
        result.update({
            "modulation": "OQPSK",
            "confidence": min(
                float(legacy.get("confidence", 0.0)), 0.40
            ),
            "margin": float(legacy.get("margin", 0.0)),
            "decision": (
                f"OQPSK (offset_ratio={offset_text}, "
                f"raies I²/Q²={rail_text}) ; constellation {best} "
                "ignorée car calculée en échantillonnage aligné"
            ),
            "modulation_source": "oqpsk_evidence",
            "modulation_conflict": True,
            "modulation_ambiguous": True,
        })
        return _finish(result)

    # Familles d'amplitude : 16QAM / 16APSK / 32APSK.
    if best_ks <= CONSTELLATION_KS_GOOD:
        result.update({
            "modulation": best,
            "confidence": float(np.clip(
                ks_confidence * (
                    0.70 + 0.30 * float(legacy["confidence"])
                    if legacy["modulation"] == best
                    else 0.60
                ),
                0.0, 1.0,
            )),
            "margin": float(
                constellation.get("second_ks", np.nan) - best_ks
            ),
            "decision": (
                f"constellation {best} (KS={best_ks:.3f}, "
                f"{int(constellation.get('n_rings', 0))} anneaux)"
            ),
            "modulation_source": "constellation",
            "modulation_conflict": bool(
                legacy["modulation"] not in (best, "?")
            ),
        })
        return _finish(result)

    if best_ks <= CONSTELLATION_KS_AMBIGUOUS:
        candidate_names = " / ".join(
            str(item.get("modulation"))
            for item in result.get("modulation_candidates", [])
        ) or best
        if legacy["modulation"] == best:
            result.update({
                "confidence": float(np.clip(
                    0.5 * ks_confidence + 0.5 * float(legacy["confidence"]),
                    0.0, 0.60,
                )),
                "decision": (
                    legacy["decision"]
                    + f" ; constellation {best} concordante "
                    f"(KS={best_ks:.3f})"
                ),
                "modulation_source": "constellation+moments",
            })
        else:
            # Le fit radial est ambigu, mais il désigne une famille
            # d'amplitude (2–3 anneaux) : ne pas retomber sur une QPSK
            # issue des seuls moments.  On publie la famille la plus
            # probable et la liste des candidats (test4 : 16APSK/16QAM).
            result.update({
                "modulation": best,
                "confidence": min(
                    max(float(legacy["confidence"]), 0.20), 0.40
                ),
                "margin": float(
                    constellation.get("second_ks", np.nan) - best_ks
                ),
                "decision": (
                    f"constellation {best} ambiguë (KS={best_ks:.3f}, "
                    f"{int(constellation.get('n_rings', 0))} anneaux) ; "
                    f"candidats {candidate_names}"
                ),
                "modulation_source": "constellation_ambiguous",
                "modulation_conflict": True,
                "modulation_ambiguous": True,
            })
        return _finish(result)

    result.update({
        "confidence": min(float(legacy["confidence"]), 0.35),
        "decision": legacy["decision"] + " ; constellation peu fiable",
        "modulation_source": "moments_fallback",
        "modulation_conflict": True,
        "modulation_ambiguous": True,
    })
    return _finish(result)


# ---------------------------------------------------------------------------
# Analyse d'une porteuse et de toutes les porteuses
# ---------------------------------------------------------------------------

def analyze_carrier(
    carrier: Dict[str, Any],
    base_dir: str,
    nperseg: Optional[int] = None,
    cyclo_search_fraction: float = DEFAULT_CYCLO_SEARCH_FRACTION,
    cyclo_min_prominence_db: float = DEFAULT_CYCLO_MIN_PROMINENCE_DB,
    cyclo_max_samples: int = DEFAULT_CYCLO_MAX_SAMPLES,
    feature_max_symbols: int = DEFAULT_FEATURE_MAX_SYMBOLS,
) -> Dict[str, Any]:
    """Analyse une porteuse et retourne les résultats mesurés.

    ``cyclo_max_samples`` borne la FFT du cyclospectre et
    ``feature_max_symbols`` borne les moments d'ordre élevé (P7).  Mettre
    zéro désactive la borne correspondante.
    """
    y, fs, bandwidth, noise_psd, snr_db = read_channel(carrier, base_dir)
    f, psd, nperseg_used = compute_psd(y, fs, nperseg=nperseg)

    # Plancher de bruit : valeur de detect.py, sinon estimation spectrale.
    if noise_psd is None:
        in_band = np.abs(f) <= bandwidth / 2.0
        noise_psd = float(np.percentile(psd[in_band], 5.0)) if np.any(in_band) else float(np.min(psd))
    noise_psd = max(float(noise_psd), EPS)

    # Rs grossier par la largeur à -3 dB de la PSD, puis Rs fin par le
    # pic du cyclospectre.  Le pic doit être suffisamment marqué ; sinon
    # on conserve l'estimation PSD (le pic et sa phase restent mémorisés).
    sr = estimate_symbol_rate(f, psd, bandwidth, noise_psd)
    psd_symbol_rate = float(sr["symbol_rate_hz"])
    center_offset = float(sr["center_offset_hz"])

    cyclo = estimate_cyclospectrum(
        y,
        fs,
        psd_symbol_rate,
        search_fraction=cyclo_search_fraction,
        max_samples=cyclo_max_samples,
    )

    # Variante corrigée du CFO : la raie I²/Q² est alors unique et son
    # maximum donne directement Rs, sans dédoublement.  On ne l'utilise
    # que si la raie corrigée est franche et cohérente avec le Rs grossier.
    cyclo_cfo_corrected = False
    if cyclo.get("success"):
        cfo_cyc, prom_cyc = _estimate_cyclo_cfo(
            y, fs, psd_symbol_rate, max_samples=cyclo_max_samples,
        )
        if (
            np.isfinite(prom_cyc)
            and prom_cyc >= 12.0
            and abs(cfo_cyc) <= 0.03 * psd_symbol_rate
        ):
            if abs(cfo_cyc) > EPS:
                n_cyc = np.arange(y.size, dtype=np.float64)
                y_cyc = y * np.exp(
                    -1j * 2.0 * np.pi * cfo_cyc * n_cyc / fs
                )
            else:
                y_cyc = y
            cyclo_cyc = estimate_cyclospectrum(
                y_cyc,
                fs,
                psd_symbol_rate,
                search_fraction=cyclo_search_fraction,
                allow_rail_doublet=False,
                max_samples=cyclo_max_samples,
            )
            if cyclo_cyc.get("success"):
                cand_cyc = cyclo_cyc.get("candidates", {})

                def _prom_cyc(key: str) -> float:
                    item = cand_cyc.get(key, {})
                    if item.get("success"):
                        return float(item.get("prominence_db", np.nan))
                    return float("nan")

                pi_c = _prom_cyc("i_rail")
                pq_c = _prom_cyc("q_rail")
                if (
                    np.isfinite(pi_c) and np.isfinite(pq_c)
                    and min(pi_c, pq_c) >= 16.0
                    and abs(cyclo_cyc["symbol_rate_hz"] - psd_symbol_rate)
                        <= 0.01 * psd_symbol_rate
                ):
                    cyclo = cyclo_cyc
                    cyclo_cfo_corrected = True

    # Différence de proéminence entre les raies I²/Q² et celle de
    # l'enveloppe : très positive pour OQPSK, négative pour QPSK.
    rail_prominence_db = None
    if cyclo.get("success"):
        cand = cyclo.get("candidates", {})

        def _cand_prom(key: str) -> float:
            item = cand.get(key, {})
            if item.get("success"):
                return float(item.get("prominence_db", np.nan))
            return float("nan")

        pi = _cand_prom("i_rail")
        pq = _cand_prom("q_rail")
        pe = _cand_prom("envelope")
        if np.isfinite(pi) and np.isfinite(pq) and np.isfinite(pe):
            rail_prominence_db = float(min(pi, pq) - pe)
    if cyclo.get("success") and cyclo["prominence_db"] >= cyclo_min_prominence_db:
        symbol_rate = float(cyclo["symbol_rate_hz"])
        symbol_rate_method = "cyclospectrum"
    else:
        symbol_rate = psd_symbol_rate
        symbol_rate_method = "psd_fallback"

    ro = estimate_rolloff(
        f=f,
        psd=psd,
        bandwidth_hz=bandwidth,
        symbol_rate_hz=symbol_rate,
        center_offset_hz=center_offset,
    )

    # P3 : contre-essai sur une bande réduite (garde de 12 %).  Un écart
    # notable révèle un biais de bord du filtre de canal ; la valeur n'est
    # alors pas verrouillée.  Le filtre de canal est un masque FFT
    # (brick-wall) : sa réponse vaut 1 dans la bande passante, mais ses
    # bords tronquent la transition SRRC si la porteuse occupe tout le
    # canal.  On ne « corrige » pas artificiellement la PSD : on signale
    # l'incertitude.
    ro_guard = estimate_rolloff(
        f=f,
        psd=psd,
        bandwidth_hz=bandwidth,
        symbol_rate_hz=symbol_rate,
        center_offset_hz=center_offset,
        fit_fraction=ROLLOFF_GUARD_FRACTION,
    )
    if ro_guard.get("success") and ro.get("success"):
        rolloff_consistency = float(
            abs(ro["rolloff_raw"] - ro_guard["rolloff_raw"])
        )
    else:
        rolloff_consistency = float("nan")

    symbol_rate_consistency = (
        float(abs(psd_symbol_rate / symbol_rate - 1.0))
        if symbol_rate > 0.0 else float("nan")
    )

    filter_bw = carrier.get("channel_filter_bandwidth_hz")
    filter_bw = float(filter_bw) if filter_bw else float(bandwidth)
    support_width = carrier.get("bandwidth_refined_hz") if (
        carrier.get("bandwidth_refined_used")
        and carrier.get("bandwidth_refined_hz")
    ) else None
    if support_width is None:
        occupied = carrier.get("occupied_band_hz")
        if isinstance(occupied, (list, tuple)) and len(occupied) >= 2:
            support_width = abs(float(occupied[-1]) - float(occupied[0]))
        elif isinstance(occupied, (int, float)):
            support_width = abs(float(occupied))
    # Sans bande occupée ni support raffiné (canal fourni à la main,
    # simulations), il n'existe aucune preuve de troncature : on ne
    # fabrique pas un support égal à la bande d'analyse.
    edge_fraction = float(ro.get("edge_fraction", np.nan))
    rolloff_truncated = bool(
        np.isfinite(edge_fraction)
        and edge_fraction > FILTER_EDGE_TOLERANCE
    )
    support_truncated = bool(
        support_width is not None
        and filter_bw > 0.0
        and float(support_width) / filter_bw > FILTER_EDGE_TOLERANCE
    )
    rolloff_locked = bool(
        ro.get("success")
        and not ro.get("saturated")
        and not rolloff_truncated
        and not support_truncated
        and (
            not np.isfinite(rolloff_consistency)
            or rolloff_consistency <= ROLLOFF_LOCK_TOLERANCE
        )
        and (
            not np.isfinite(symbol_rate_consistency)
            or symbol_rate_consistency <= ROLLOFF_LOCK_TOLERANCE
        )
    )

    # SNR utilisé pour corriger le moment d'ordre 4 et les raies.
    if snr_db is None:
        flat = sr.get("flat_psd", np.max(psd))
        snr_lin_est = max(float(flat) / noise_psd - 1.0, EPS)
        snr_db = float(10.0 * np.log10(snr_lin_est))
    snr_lin = 10.0 ** (float(snr_db) / 10.0)
    ps = snr_lin / (1.0 + snr_lin)
    pn = 1.0 / (1.0 + snr_lin)

    # Les moments et raies sont calculés à 8 échantillons/symbole pour
    # éviter l'aliasing des moments d'ordre élevé du signal canalise.
    # P7 : on borne le bloc à ``feature_max_symbols`` symboles (centré),
    # ce qui évite de rééchantillonner 46,7 M d'échantillons à 68 M pour
    # une porteuse de 17 MBd.  Les moments convergent bien avant.
    feat_start = 0
    y_feat = y
    if feature_max_symbols and feature_max_symbols > 0 and symbol_rate > 0.0:
        n_feat_req = int(np.ceil(feature_max_symbols * fs / symbol_rate))
        if 256 <= n_feat_req < y.size:
            feat_start = (y.size - n_feat_req) // 2
            y_feat = y[feat_start:feat_start + n_feat_req]

    n_up = int(round(y_feat.size * ANALYSIS_SPS * symbol_rate / fs))
    if n_up < 64:
        y_up = y_feat
        fs_up = fs
    else:
        y_up = resample(y_feat, n_up)
        fs_up = fs * n_up / y_feat.size

    # P1 : indicateurs de bruit / non modulé, calculés sur le bloc borné
    # (le canal complet n'apporte rien et coûte cher).
    quality = signal_quality_features(
        y_feat, f, psd, bandwidth,
    )

    # P2 : ajustement radial sur les symboles filtrés (SRRC) et calés.
    constellation = estimate_constellation(
        y_up,
        fs_up,
        symbol_rate,
        ro["rolloff_raw"],
    )

    feats = modulation_features(y_up)
    m4 = float(feats["m4"])
    p4 = float(feats["p4"])
    p8 = float(feats["p8"])
    m4_corrected = (m4 - 4.0 * ps * pn - 2.0 * pn ** 2) / max(ps ** 2, EPS)
    p4_corrected = p4 / max(ps ** 2, EPS)
    p8_corrected = p8 / max(ps ** 4, EPS)

    timing_for_feature = (
        float(cyclo.get("timing_offset_s", 0.0))
        if cyclo.get("success") else 0.0
    )
    if feat_start and symbol_rate > 0.0:
        period = 1.0 / symbol_rate
        timing_for_feature = (
            timing_for_feature - feat_start / fs
        ) % period
    offset_ratio = iq_offset_ratio(
        y_up,
        fs_up,
        symbol_rate,
        timing_for_feature,
    )

    timing_reliable = bool(
        cyclo.get("success")
        and np.isfinite(float(cyclo.get("prominence_db", np.nan)))
        and float(cyclo.get("prominence_db", np.nan))
        >= cyclo_min_prominence_db
    )

    mod = classify_modulation(
        m4_corrected=m4_corrected,
        p4_corrected=p4_corrected,
        p8_corrected=p8_corrected,
        offset_ratio=offset_ratio,
        rolloff_raw=ro["rolloff_raw"],
        snr_db=float(snr_db),
        rail_prominence_db=rail_prominence_db,
        constellation=constellation,
        timing_reliable=timing_reliable,
    )

    # P1 : décision « porteuse / bruit / inconnu ».  Une porteuse de bruit
    # Rayleigh ne doit pas être publiée comme une 32APSK à confiance 1,00.
    cyclo_prom_for_kind = (
        float(cyclo["prominence_db"]) if cyclo.get("success") else float("nan")
    )
    signal_kind = _signal_kind(
        quality, cyclo_prom_for_kind, constellation
    )
    if signal_kind == "noise":
        mod.update({
            "modulation": "?",
            "confidence": 0.0,
            "decision": (
                "bruit / non modulé : "
                f"KS={quality['ks_rayleigh']:.3f}, "
                f"anneau={quality['ring_fraction']:.3f}, "
                f"pic cyclospectral={cyclo_prom_for_kind:.1f} dB"
            ),
            "modulation_source": "noise_rejected",
        })
    elif signal_kind == "unknown":
        mod["confidence"] = min(
            float(mod["confidence"]), WEAK_SIGNAL_CONFIDENCE_CAP
        )
        if (
            mod.get("modulation") in (
                "8APSK", "16APSK", "32APSK", "64APSK"
            )
            and float(mod.get("confidence", 0.0)) < 0.5
        ):
            mod.update({
                "modulation": "?",
                "confidence": 0.0,
                "decision": (
                    "signal ambigu (P1) ; ordre supérieur non confirmé "
                    f"(KS constellation={mod.get('modulation_constellation_ks', np.nan):.3f})"
                ),
                "modulation_source": "weak_signal",
            })
        elif mod.get("modulation_source") not in (
            "rejected", "noise_rejected"
        ):
            mod["decision"] = str(mod.get("decision", "")) + (
                " ; signal ambigu (P1)"
            )

    if mod.get("modulation") == "?":
        mod["modulation_label"] = "?"
    elif mod.get("modulation_ambiguous"):
        mod["modulation_label"] = f"{mod['modulation']}?"
    else:
        mod["modulation_label"] = str(mod["modulation"])

    # P8 : bruit de phase estimé sur les symboles déjà calés.  L'indicateur
    # reste disponible même si la modulation est ambiguë : c'est lui qui
    # distingue une QPSK bruitée en phase d'un simple manque de SNR.
    phase_noise = estimate_phase_noise(
        constellation.get("symbols") if constellation.get("available") else None,
        symbol_rate,
        mod["modulation"],
    )

    flat = sr.get("flat_psd", np.nan)
    snr_psd_db = (
        float(10.0 * np.log10(max(float(flat) / noise_psd - 1.0, EPS)))
        if flat is not None and np.isfinite(flat) else np.nan
    )

    cyclo_ok = bool(cyclo.get("success", False))
    cyclo_rs = float(cyclo["symbol_rate_hz"]) if cyclo_ok else float("nan")
    cyclo_phase = float(cyclo["peak_phase_rad"]) if cyclo_ok else float("nan")
    cyclo_mag = float(cyclo["peak_magnitude"]) if cyclo_ok else float("nan")
    cyclo_prom = float(cyclo["prominence_db"]) if cyclo_ok else float("nan")
    cyclo_tau_s = float(cyclo["timing_offset_s"]) if cyclo_ok else float("nan")
    cyclo_tau_samples = float(cyclo["timing_offset_samples"]) if cyclo_ok else float("nan")
    cyclo_reliable = bool(cyclo_ok and cyclo_prom >= cyclo_min_prominence_db)

    # OQPSK : la démodulation prélève I à l'instant symbole et Q à +T/2.
    # Le calage publié doit donc être celui de la voie I, et non celui de
    # l'enveloppe (qui peut tomber entre les deux voies).
    if mod["modulation"] == "OQPSK" and cyclo_ok:
        tau_i = float(cyclo.get("timing_offset_i_s", np.nan))
        if np.isfinite(tau_i):
            cyclo_tau_s = tau_i
            cyclo_tau_samples = float(
                (tau_i * fs) % (fs / max(cyclo_rs, EPS))
            )

    result = {
        "symbol_rate_hz": symbol_rate,
        "symbol_rate_method": symbol_rate_method,
        "psd_symbol_rate_hz": psd_symbol_rate,
        "cyclospectrum_success": cyclo_ok,
        "cyclospectrum_symbol_rate_hz": cyclo_rs,
        "cyclospectrum_peak_phase_rad": cyclo_phase,
        "cyclospectrum_peak_magnitude": cyclo_mag,
        "cyclospectrum_prominence_db": cyclo_prom,
        "cyclospectrum_peak_bin": int(cyclo.get("peak_bin", -1)) if cyclo_ok else -1,
        "cyclospectrum_bin_delta": float(cyclo.get("bin_delta", 0.0)) if cyclo_ok else float("nan"),
        "cyclospectrum_phase_reliable": cyclo_reliable,
        "cyclospectrum_search_low_hz": float(cyclo.get("search_low_hz", np.nan)) if cyclo_ok else float("nan"),
        "cyclospectrum_search_high_hz": float(cyclo.get("search_high_hz", np.nan)) if cyclo_ok else float("nan"),
        "cyclospectrum_statistic": cyclo.get("statistic", "envelope") if cyclo_ok else None,
        "cyclospectrum_cfo_corrected": bool(cyclo_cfo_corrected),
        "cyclospectrum_timing_i_s": (
            float(cyclo.get("timing_offset_i_s", np.nan)) if cyclo_ok else float("nan")
        ),
        "cyclospectrum_timing_q_s": (
            float(cyclo.get("timing_offset_q_s", np.nan)) if cyclo_ok else float("nan")
        ),
        "symbol_timing_offset_s": cyclo_tau_s,
        "symbol_timing_offset_samples": cyclo_tau_samples,
        "rolloff": ro["rolloff"],
        "rolloff_raw": ro["rolloff_raw"],
        "modulation": mod["modulation"],
        "modulation_confidence": mod["confidence"],
        "signal_kind": signal_kind,
        "modulation_source": mod.get("modulation_source", "moments"),
        "modulation_blind": mod["modulation"],
        "modulation_legacy": mod.get("modulation_blind_moments"),
        "modulation_conflict": bool(mod.get("modulation_conflict", False)),
        "modulation_constellation": mod.get("modulation_constellation"),
        "modulation_constellation_ks": mod.get(
            "modulation_constellation_ks", np.nan
        ),
        "modulation_constellation_variant": mod.get(
            "modulation_constellation_variant"
        ),
        "modulation_ring_ratios": list(
            mod.get("modulation_ring_ratios") or []
        ),
        "modulation_ring_counts": list(
            mod.get("modulation_ring_counts") or []
        ),
        "modulation_n_rings": mod.get("modulation_n_rings", np.nan),
        "modulation_ring_means": list(
            constellation.get("ring_means", [])
        ) if constellation.get("available") else [],
        "modulation_ring_weights": list(
            constellation.get("ring_weights", [])
        ) if constellation.get("available") else [],
        "modulation_timing_fraction": constellation.get(
            "timing_fraction", np.nan
        ),
        "modulation_sampling": constellation.get("sampling"),
        "modulation_n_symbols": constellation.get("n_symbols", 0),
        "ks_rayleigh": quality["ks_rayleigh"],
        "ring_fraction": quality["ring_fraction"],
        "kurtosis": quality["kurtosis"],
        "kurtosis_ci": quality["kurtosis_ci"],
        "psd_flatness": quality["psd_flatness"],
        "rolloff_saturated": bool(ro.get("saturated", False)),
        "rolloff_truncated": bool(
            rolloff_truncated or support_truncated
        ),
        "rolloff_locked": rolloff_locked,
        "rolloff_consistency": rolloff_consistency,
        "rolloff_guard_raw": (
            float(ro_guard["rolloff_raw"])
            if ro_guard.get("success") else np.nan
        ),
        "rolloff_edge_fraction": edge_fraction,
        "symbol_rate_consistency": symbol_rate_consistency,
        "support_width_hz": (
            float(support_width) if support_width is not None else np.nan
        ),
        "symbol_rate_center_offset_hz": center_offset,
        "snr_db": float(snr_db),
        "snr_psd_db": snr_psd_db,
        "m4": m4,
        "m4_corrected": m4_corrected,
        "p4_line": p4,
        "p8_line": p8,
        "p4_corrected": p4_corrected,
        "p8_corrected": p8_corrected,
        "iq_offset_ratio": (
            float(offset_ratio) if offset_ratio is not None else float("nan")
        ),
        "modulation_decision": mod["decision"],
        "modulation_ambiguous": bool(
            mod.get("modulation_ambiguous", False)
        ),
        "modulation_candidates": list(
            mod.get("modulation_candidates", [])
        ),
        "modulation_label": mod.get(
            "modulation_label", mod["modulation"]
        ),
        "timing_reliable": bool(timing_reliable),
        "phase_noise_available": bool(
            phase_noise.get("available", False)
        ),
        "phase_noise_linewidth_hz": float(
            phase_noise.get("linewidth_hz", np.nan)
        ),
        "phase_noise_linewidth_mth_hz": float(
            phase_noise.get("linewidth_mth_hz", np.nan)
        ),
        "phase_noise_order": int(phase_noise.get("order", 0)),
        "phase_noise_residual_cfo_hz": float(
            phase_noise.get("residual_cfo_hz", np.nan)
        ),
        "phase_noise_resolution_hz": float(
            phase_noise.get("resolution_hz", np.nan)
        ),
        "phase_noise_resolution_limited": bool(
            phase_noise.get("resolution_limited", False)
        ),
        "phase_noise_flag": bool(phase_noise.get("flag", False)),
        "modulation_p8_score": mod["p8_score"],
        "modulation_offset_score": mod["offset_score"],
        "modulation_rail_score": mod.get("rail_score", np.nan),
        "rail_prominence_db": (
            float(rail_prominence_db)
            if rail_prominence_db is not None else np.nan
        ),
        "rolloff_residual": ro["residual"],
        "rolloff_margin": ro["margin"],
        "modulation_margin": mod["margin"],
        "symbol_rate_success": bool(sr["success"]),
        "rolloff_success": bool(ro["success"]),
        "nperseg": int(nperseg_used),
        "n_samples": int(y.size),
        "cyclospectrum_n_samples_used": int(
            cyclo.get("n_samples_used", y.size)
        ) if cyclo_ok else int(y.size),
        "cyclospectrum_block_start_s": (
            float(cyclo.get("block_start_s", 0.0)) if cyclo_ok else 0.0
        ),
        "feature_n_samples": int(y_feat.size),
        "feature_n_symbols": float(
            y_feat.size * symbol_rate / fs if fs > 0.0 else 0.0
        ),
        "feature_block_start_s": float(feat_start / fs),
        "bandwidth_hz": bandwidth,
        # Traçabilité P4 : largeur raffinée et contamination adjacente
        # mesurée lors de la canalisation.  Un seuil de -20 dB sert de
        # drapeau de dégradation de confiance pour Rs/alpha.
        "bandwidth_refined_hz": carrier.get("bandwidth_refined_hz"),
        "bandwidth_refined_used": carrier.get("bandwidth_refined_used"),
        "channel_filter_bandwidth_hz": carrier.get(
            "channel_filter_bandwidth_hz"
        ),
        "channel_filter_reduced_by_neighbor": carrier.get(
            "channel_filter_reduced_by_neighbor"
        ),
        "adjacent_contamination_db": carrier.get(
            "adjacent_contamination_db"
        ),
        "adjacent_contamination_linear": carrier.get(
            "adjacent_contamination_linear"
        ),
        "adjacent_contamination_db_uncapped": carrier.get(
            "adjacent_contamination_db_uncapped"
        ),
        "adjacent_contamination_flag": bool(
            float(carrier.get("adjacent_contamination_linear") or 0.0)
            > 0.01
        ),
        # Séries conservées pour les figures uniquement.
        "_plot": {
            "f_hz": f,
            "psd": psd,
            "noise_psd": noise_psd,
            "center_offset_hz": center_offset,
            "grid_hz": ro["grid_hz"],
            "psd_grid": ro["psd"],
            "model": ro["model"],
            "cyclo_freqs_hz": cyclo.get("band_freqs_hz") if cyclo_ok else None,
            "cyclo_magnitude_db": cyclo.get("band_magnitude_db") if cyclo_ok else None,
            "cyclo_peak_hz": cyclo_rs,
            "cyclo_coarse_hz": psd_symbol_rate,
            "cyclo_prominence_db": cyclo_prom,
            "symbol_rate_method": symbol_rate_method,
        },
    }
    return result


def _carrier_output(
    carrier: Dict[str, Any],
    result: Dict[str, Any],
) -> Dict[str, Any]:
    """Fusionne le résultat d'analyse dans le dictionnaire de porteuse."""
    carrier_out = dict(carrier)
    # Une analyse réussie efface l'échec éventuel d'une exécution
    # précédente : sinon le JSON et le tableau final restent marqués en
    # erreur alors que les mesures sont présentes.
    carrier_out.pop("analysis_error", None)
    carrier_out.update({
        "measured_symbol_rate_hz": result["symbol_rate_hz"],
        "measured_rolloff": result["rolloff"],
        "measured_modulation": result["modulation"],
        "measured_modulation_confidence": result["modulation_confidence"],
        "modulation_label": result.get(
            "modulation_label", result["modulation"]
        ),
        "modulation_ambiguous": bool(
            result.get("modulation_ambiguous", False)
        ),
        "modulation_candidates": list(
            result.get("modulation_candidates", [])
        ),
        "symbol_timing_reliable": bool(
            result.get("cyclospectrum_phase_reliable", True)
        ),
        "phase_noise_flag": bool(result.get("phase_noise_flag", False)),
        "phase_noise_linewidth_hz": result.get(
            "phase_noise_linewidth_hz", np.nan
        ),
        "cyclospectrum_peak_phase_rad": result["cyclospectrum_peak_phase_rad"],
        "symbol_timing_offset_s": result["symbol_timing_offset_s"],
        "analysis": {
            "symbol_rate_hz": result["symbol_rate_hz"],
            "symbol_rate_method": result["symbol_rate_method"],
            "psd_symbol_rate_hz": result["psd_symbol_rate_hz"],
            "cyclospectrum_success": result["cyclospectrum_success"],
            "cyclospectrum_symbol_rate_hz": result["cyclospectrum_symbol_rate_hz"],
            "cyclospectrum_peak_phase_rad": result["cyclospectrum_peak_phase_rad"],
            "cyclospectrum_peak_magnitude": result["cyclospectrum_peak_magnitude"],
            "cyclospectrum_prominence_db": result["cyclospectrum_prominence_db"],
            "cyclospectrum_peak_bin": result["cyclospectrum_peak_bin"],
            "cyclospectrum_bin_delta": result["cyclospectrum_bin_delta"],
            "cyclospectrum_phase_reliable": result["cyclospectrum_phase_reliable"],
            "symbol_timing_reliable": result["cyclospectrum_phase_reliable"],
            "cyclospectrum_search_low_hz": result["cyclospectrum_search_low_hz"],
            "cyclospectrum_search_high_hz": result["cyclospectrum_search_high_hz"],
            "cyclospectrum_statistic": result.get("cyclospectrum_statistic"),
            "cyclospectrum_cfo_corrected": result.get("cyclospectrum_cfo_corrected"),
            "cyclospectrum_timing_i_s": result.get("cyclospectrum_timing_i_s"),
            "cyclospectrum_timing_q_s": result.get("cyclospectrum_timing_q_s"),
            "cyclospectrum_n_samples_used": result.get(
                "cyclospectrum_n_samples_used"
            ),
            "cyclospectrum_block_start_s": result.get(
                "cyclospectrum_block_start_s"
            ),
            "symbol_timing_offset_s": result["symbol_timing_offset_s"],
            "symbol_timing_offset_samples": result["symbol_timing_offset_samples"],
            "rolloff": result["rolloff"],
            "rolloff_raw": result["rolloff_raw"],
            "modulation": result["modulation"],
            "modulation_confidence": result["modulation_confidence"],
            "modulation_margin": result["modulation_margin"],
            "signal_kind": result.get("signal_kind"),
            "modulation_source": result.get("modulation_source"),
            "modulation_blind": result.get("modulation_blind"),
            "modulation_legacy": result.get("modulation_legacy"),
            "modulation_conflict": result.get("modulation_conflict"),
            "modulation_constellation": result.get("modulation_constellation"),
            "modulation_constellation_ks": result.get(
                "modulation_constellation_ks"
            ),
            "modulation_constellation_variant": result.get(
                "modulation_constellation_variant"
            ),
            "modulation_ring_ratios": result.get("modulation_ring_ratios", []),
            "modulation_ring_counts": result.get("modulation_ring_counts", []),
            "modulation_n_rings": result.get("modulation_n_rings"),
            "modulation_ring_means": result.get("modulation_ring_means"),
            "modulation_ring_weights": result.get("modulation_ring_weights"),
            "modulation_timing_fraction": result.get(
                "modulation_timing_fraction"
            ),
            "modulation_sampling": result.get("modulation_sampling"),
            "modulation_n_symbols": result.get("modulation_n_symbols"),
            "ks_rayleigh": result.get("ks_rayleigh"),
            "ring_fraction": result.get("ring_fraction"),
            "kurtosis": result.get("kurtosis"),
            "kurtosis_ci": result.get("kurtosis_ci"),
            "psd_flatness": result.get("psd_flatness"),
            "rolloff_saturated": result.get("rolloff_saturated"),
            "rolloff_truncated": result.get("rolloff_truncated"),
            "rolloff_locked": result.get("rolloff_locked"),
            "rolloff_consistency": result.get("rolloff_consistency"),
            "rolloff_guard_raw": result.get("rolloff_guard_raw"),
            "rolloff_edge_fraction": result.get("rolloff_edge_fraction"),
            "symbol_rate_consistency": result.get("symbol_rate_consistency"),
            "support_width_hz": result.get("support_width_hz"),
            "snr_db": result["snr_db"],
            "snr_psd_db": result["snr_psd_db"],
            "symbol_rate_center_offset_hz": result["symbol_rate_center_offset_hz"],
            "m4": result["m4"],
            "m4_corrected": result["m4_corrected"],
            "p4_line": result["p4_line"],
            "p8_line": result["p8_line"],
            "p4_corrected": result["p4_corrected"],
            "p8_corrected": result["p8_corrected"],
            "iq_offset_ratio": result["iq_offset_ratio"],
            "modulation_decision": result["modulation_decision"],
            "modulation_ambiguous": result.get("modulation_ambiguous", False),
            "modulation_candidates": result.get("modulation_candidates", []),
            "modulation_label": result.get(
                "modulation_label", result["modulation"]
            ),
            "timing_reliable": result.get("timing_reliable", True),
            "phase_noise_available": result.get(
                "phase_noise_available", False
            ),
            "phase_noise_linewidth_hz": result.get(
                "phase_noise_linewidth_hz", np.nan
            ),
            "phase_noise_linewidth_mth_hz": result.get(
                "phase_noise_linewidth_mth_hz", np.nan
            ),
            "phase_noise_order": result.get("phase_noise_order", 0),
            "phase_noise_residual_cfo_hz": result.get(
                "phase_noise_residual_cfo_hz", np.nan
            ),
            "phase_noise_resolution_hz": result.get(
                "phase_noise_resolution_hz", np.nan
            ),
            "phase_noise_resolution_limited": result.get(
                "phase_noise_resolution_limited", False
            ),
            "phase_noise_flag": result.get("phase_noise_flag", False),
            "rail_prominence_db": result.get("rail_prominence_db"),
            "modulation_rail_score": result.get("modulation_rail_score"),
            "modulation_p8_score": result["modulation_p8_score"],
            "modulation_offset_score": result["modulation_offset_score"],
            "rolloff_residual": result["rolloff_residual"],
            "rolloff_margin": result["rolloff_margin"],
            "nperseg": result["nperseg"],
            "n_samples": result["n_samples"],
            "feature_n_samples": result.get("feature_n_samples"),
            "feature_n_symbols": result.get("feature_n_symbols"),
            "feature_block_start_s": result.get("feature_block_start_s"),
            "bandwidth_refined_hz": result.get("bandwidth_refined_hz"),
            "bandwidth_refined_used": result.get("bandwidth_refined_used"),
            "channel_filter_bandwidth_hz": result.get(
                "channel_filter_bandwidth_hz"
            ),
            "channel_filter_reduced_by_neighbor": result.get(
                "channel_filter_reduced_by_neighbor"
            ),
            "adjacent_contamination_db": result.get(
                "adjacent_contamination_db"
            ),
            "adjacent_contamination_linear": result.get(
                "adjacent_contamination_linear"
            ),
            "adjacent_contamination_db_uncapped": result.get(
                "adjacent_contamination_db_uncapped"
            ),
            "adjacent_contamination_flag": result.get(
                "adjacent_contamination_flag"
            ),
            "method": (
                "cyclospectrum peak (parabolic interpolation) + "
                "SRRC template fit; classification hiérarchique "
                "m4/p4/p8 + énergie I/Q à T/2"
            ),
        },
        "_analysis_plot": result["_plot"],
    })
    return carrier_out


def _analyze_carrier_worker(
    payload: Tuple[Dict[str, Any], str, Optional[int], float, float, int, int],
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Point d'entrée picklable pour l'analyse parallèle d'une porteuse."""
    (
        carrier, base_dir, nperseg, cyclo_search_fraction,
        cyclo_min_prominence_db, cyclo_max_samples, feature_max_symbols,
    ) = payload
    try:
        result = analyze_carrier(
            carrier,
            base_dir,
            nperseg=nperseg,
            cyclo_search_fraction=cyclo_search_fraction,
            cyclo_min_prominence_db=cyclo_min_prominence_db,
            cyclo_max_samples=cyclo_max_samples,
            feature_max_symbols=feature_max_symbols,
        )
        return result, None
    except Exception as exc:  # pragma: no cover - dépend du système
        return None, str(exc)


def analyze_carriers(
    data: Dict[str, Any],
    base_dir: str,
    nperseg: Optional[int] = None,
    cyclo_search_fraction: float = DEFAULT_CYCLO_SEARCH_FRACTION,
    cyclo_min_prominence_db: float = DEFAULT_CYCLO_MIN_PROMINENCE_DB,
    cyclo_max_samples: int = DEFAULT_CYCLO_MAX_SAMPLES,
    feature_max_symbols: int = DEFAULT_FEATURE_MAX_SYMBOLS,
    jobs: int = 0,
    progress: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Analyse toutes les porteuses et enrichit les dictionnaires.

    Retourne ``(carriers_enrichis, metadata)``.
    """
    carriers = data.get("carriers", [])
    enriched: List[Dict[str, Any]] = []
    n_ok = 0
    n_failed = 0
    errors: List[Dict[str, Any]] = []

    payloads = [
        (
            carrier,
            base_dir,
            nperseg,
            cyclo_search_fraction,
            cyclo_min_prominence_db,
            cyclo_max_samples,
            feature_max_symbols,
        )
        for carrier in carriers
    ]

    n_cpu = os.cpu_count() or 1
    jobs_n = int(jobs) if jobs and int(jobs) > 0 else n_cpu
    jobs_n = max(1, min(jobs_n, len(carriers) or 1))
    use_parallel = jobs_n > 1 and len(carriers) > 1
    if use_parallel:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=jobs_n) as executor:
            outcomes = list(executor.map(_analyze_carrier_worker, payloads))
    else:
        outcomes = [_analyze_carrier_worker(payload) for payload in payloads]

    for idx, (carrier, (result, error)) in enumerate(zip(carriers, outcomes)):
        cid = int(carrier.get("id", idx))
        if result is None:
            n_failed += 1
            carrier_out = dict(carrier)
            carrier_out["analysis_error"] = error or "erreur inconnue"
            errors.append({"id": cid, "error": error or "erreur inconnue"})
            if progress:
                print(f"  [#{cid:02d}] ÉCHEC : {error}")
        else:
            carrier_out = _carrier_output(carrier, result)
            n_ok += 1
            if progress:
                print(
                    f"  [#{cid:02d}] Rs={result['symbol_rate_hz']/1e3:9.2f} kBd  "
                    f"({result['symbol_rate_method']}, pic "
                    f"{result['cyclospectrum_prominence_db']:5.1f} dB)  "
                    f"alpha={result['rolloff']:.2f} (brut {result['rolloff_raw']:.3f})  "
                    f"{result['modulation']:7s}  conf={result['modulation_confidence']:.2f}"
                )
        enriched.append(carrier_out)

    metadata = {
        "script": "analyze.py",
        "version": VERSION,
        "method": {
            "symbol_rate": (
                "pic du cyclospectre de |y|^2, interpolation parabolique ; "
                "repli sur la largeur à -3 dB de la PSD si la proéminence "
                "du pic est insuffisante"
            ),
            "rolloff": "ajustement du gabarit SRRC, recherche fine puis arrondi au jeu",
            "modulation": (
                "P2 : ajustement radial (GMM 1D + distance KS aux gabarits "
                "QPSK/8PSK/8APSK/16QAM/16APSK/32APSK/64APSK), fusionné avec les moments "
                "m4/p4/p8 et les raies I²/Q² pour l'ordre PSK"
            ),
            "signal_kind": (
                "P1 : distance KS à une Rayleigh, kurtosis et son IC, "
                "fraction annulaire 0,8–1,2, planarité PSD et proéminence "
                "cyclospectrale ; classes carrier/noise/unknown"
            ),
            "rolloff": (
                "ajustement du gabarit SRRC ; P3 : contre-essai sur bande "
                "réduite, saturation aux bornes et troncature du filtre "
                "signalées, valeur non verrouillée si incohérente"
            ),
        },
        "parameters": {
            "nperseg_rule": "min(4096, max(256, N//32))",
            "modulation_analysis_sps": ANALYSIS_SPS,
            "rolloff_grid": list(ROLLOFFS),
            "rolloff_search": [ROLLOFF_MIN, ROLLOFF_MAX, ROLLOFF_STEP],
            "rolloff_guard_fraction": ROLLOFF_GUARD_FRACTION,
            "rolloff_lock_tolerance": ROLLOFF_LOCK_TOLERANCE,
            "noise_ks_max": NOISE_KS_MAX,
            "noise_ring_fraction": NOISE_RING_FRACTION,
            "noise_ring_tolerance": NOISE_RING_TOLERANCE,
            "ambiguous_ks_max": AMBIGUOUS_KS_MAX,
            "noise_cyclo_prominence_db": NOISE_CYCLO_PROMINENCE_DB,
            "constellation_ks_good": CONSTELLATION_KS_GOOD,
            "constellation_ks_ambiguous": CONSTELLATION_KS_AMBIGUOUS,
            "constellation_ks_reject": CONSTELLATION_KS_REJECT,
            "constellation_templates": list(CONSTELLATION_TEMPLATES),
            "constellation_timing_steps": CONSTELLATION_TIMING_STEPS,
            "p4_like_threshold": P4_LIKE_THRESHOLD,
            "m4_16qam_threshold": M4_16QAM_THRESHOLD,
            "m4_8psk_max": M4_8PSK_MAX,
            "m4_16apsk_max": M4_16APSK_MAX,
            "p8_qpsk_threshold": P8_QPSK_THRESHOLD,
            "modulations": list(MODULATIONS),
            "cyclospectrum_search_fraction": float(cyclo_search_fraction),
            "cyclospectrum_min_prominence_db": float(cyclo_min_prominence_db),
            "cyclospectrum_max_samples": (
                int(cyclo_max_samples) if cyclo_max_samples else None
            ),
            "feature_max_symbols": (
                int(feature_max_symbols) if feature_max_symbols else None
            ),
        },
        "parallelization": {
            "jobs": int(jobs_n),
            "parallel": bool(use_parallel),
            "backend": "ProcessPoolExecutor" if use_parallel else "sequential",
        },
        "symbol_timing": {
            "phase_field": "cyclospectrum_peak_phase_rad",
            "phase_units": "radians",
            "offset_field": "symbol_timing_offset_s",
            "offset_units": (
                "secondes ; symbol_timing_offset_samples est en échantillons "
                "à la fréquence Fs_ch du canal"
            ),
            "window": "Hann symétrique, origine temporelle centrée",
            "formula": (
                "tau = (pi*Rs*(N-1)/Fs - phase) / (2*pi*Rs) mod 1/Rs"
            ),
            "note": (
                "tau est relatif au début du canal IQ ; une constante de "
                "phase liée à la mise en forme peut subsister et être "
                "absorbée par une boucle de rythme. Le cyclospectre peut "
                "être calculé sur un bloc central (P7) : tau est alors "
                "ramené à l'origine du canal via block_start_s, tandis que "
                "cyclospectrum_peak_phase_rad reste relatif au bloc."
            ),
        },
        "n_carriers": len(carriers),
        "n_analyzed": n_ok,
        "n_failed": n_failed,
        "errors": errors,
    }
    return enriched, metadata


# ---------------------------------------------------------------------------
# Sauvegarde et figure
# ---------------------------------------------------------------------------

def update_carriers_json(
    path: str,
    data: Dict[str, Any],
    carriers: List[Dict[str, Any]],
    metadata: Dict[str, Any],
) -> None:
    """Met à jour ``carriers.json`` de façon atomique.

    Les séries internes ``_analysis_plot`` sont retirées avant écriture.
    """
    clean_carriers = []
    for carrier in carriers:
        c = {k: v for k, v in carrier.items() if not k.startswith("_")}
        clean_carriers.append(c)

    data = dict(data)
    data["carriers"] = clean_carriers
    data["analysis"] = metadata

    directory = os.path.dirname(os.path.abspath(path)) or "."
    tmp_path = os.path.join(directory, f".{os.path.basename(path)}.tmp")
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    os.replace(tmp_path, path)


def plot_analysis(
    carriers: List[Dict[str, Any]],
    output_png: str,
    show: bool = False,
) -> None:
    """Trace la PSD mesurée et le gabarit SRRC ajusté pour chaque porteuse."""
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    results = [c.get("_analysis_plot") for c in carriers]
    n = len(carriers)
    if n == 0:
        return

    ncols = min(4, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(4.2 * ncols, 2.8 * nrows + 0.8),
        squeeze=False,
    )

    for idx, carrier in enumerate(carriers):
        row, col = divmod(idx, ncols)
        ax = axes[row][col]
        r = results[idx]
        if r is None:
            ax.text(0.5, 0.5, "analyse indisponible", ha="center", va="center")
            ax.set_axis_off()
            continue

        f_mhz = r["f_hz"] / 1e6
        psd_db = 10.0 * np.log10(np.maximum(r["psd"], EPS))
        ax.plot(f_mhz, psd_db, color="#2563eb", lw=0.8, label="PSD mesurée")

        if r["model"] is not None:
            # Le gabarit est ajusté en fréquence relative ; on le replace
            # autour du décalage résiduel du canal pour l'affichage.
            fg_mhz = (r["grid_hz"] + r["center_offset_hz"]) / 1e6
            model_db = 10.0 * np.log10(np.maximum(r["model"], EPS))
            ax.plot(fg_mhz, model_db, color="#dc2626", lw=1.0, ls="--",
                    label="gabarit SRRC")

        ax.axvline(r["center_offset_hz"] / 1e6, color="#111827", lw=0.7, ls=":")
        ax.set_xlim(-0.55 * carrier.get("bandwidth_hz", 1.0) / 1e6,
                    0.55 * carrier.get("bandwidth_hz", 1.0) / 1e6)
        ax.grid(alpha=0.25)
        ax.set_xlabel("Fréquence baseband (MHz)", fontsize=7)
        ax.set_ylabel("PSD (dB/Hz)", fontsize=7)
        ax.tick_params(labelsize=7)
        method = r.get("symbol_rate_method", "?")
        method_short = "cyclo" if method == "cyclospectrum" else "PSD"
        ax.set_title(
            f"#{carrier.get('id')}  Rs={carrier.get('measured_symbol_rate_hz', 0)/1e3:.1f} kBd "
            f"[{method_short}]  α={carrier.get('measured_rolloff', 0):.2f}\n"
            f"{carrier.get('measured_modulation', '?')}  "
            f"conf={carrier.get('measured_modulation_confidence', 0):.2f}",
            fontsize=8.5,
        )
        ax.legend(fontsize=6.5, loc="lower left")

    for idx in range(n, nrows * ncols):
        row, col = divmod(idx, ncols)
        axes[row][col].set_axis_off()

    fig.suptitle(
        "Caractérisation des porteuses : PSD mesurée et gabarit SRRC ajusté",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    fig.savefig(output_png, dpi=140)
    print(f"[figure] Analyse enregistrée dans {output_png}")

    if show:
        try:
            plt.show()
        except Exception as exc:
            print(f"[figure] Affichage interactif indisponible : {exc}")
    plt.close(fig)


def plot_cyclospectrum(
    carriers: List[Dict[str, Any]],
    output_png: str,
    show: bool = False,
) -> None:
    """Trace le cyclospectre autour de Rs pour chaque porteuse."""
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(carriers)
    if n == 0:
        return

    ncols = min(4, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(4.2 * ncols, 2.7 * nrows + 0.8),
        squeeze=False,
    )

    for idx, carrier in enumerate(carriers):
        row, col = divmod(idx, ncols)
        ax = axes[row][col]
        r = carrier.get("_analysis_plot")
        if r is None or r.get("cyclo_freqs_hz") is None:
            ax.text(0.5, 0.5, "cyclospectre indisponible",
                    ha="center", va="center")
            ax.set_axis_off()
            continue

        # Unité d'affichage : MHz pour les porteuses larges, kHz sinon.
        if r["cyclo_peak_hz"] >= 1e6:
            unit_scale = 1e6
            unit_label = "MHz"
        else:
            unit_scale = 1e3
            unit_label = "kHz"
        freqs_plot = np.asarray(r["cyclo_freqs_hz"]) / unit_scale
        mags_db = np.asarray(r["cyclo_magnitude_db"])
        peak_plot = r["cyclo_peak_hz"] / unit_scale
        coarse_plot = r["cyclo_coarse_hz"] / unit_scale

        # Zoom autour du pic : le lobe principal fait quelques bins.
        peak_idx = int(np.argmin(np.abs(freqs_plot - peak_plot)))
        half_zoom = 20
        lo = max(0, peak_idx - half_zoom)
        hi = min(freqs_plot.size, peak_idx + half_zoom + 1)
        f_zoom = freqs_plot[lo:hi]
        m_zoom = mags_db[lo:hi]
        m_smooth = gaussian_filter1d(m_zoom, sigma=1.5, mode="nearest")

        ax.plot(f_zoom, m_zoom, color="#9ca3af", lw=0.7, label="|U(f)| brut")
        ax.plot(f_zoom, m_smooth, color="#2563eb", lw=1.1, label="|U(f)| lissé")
        ax.axhline(0.0, color="#6b7280", lw=0.7, ls=":")
        ax.plot(
            [peak_plot],
            [mags_db[peak_idx]],
            "o", color="#dc2626", ms=4.5, label="pic interpolé",
        )
        ax.axvline(
            peak_plot,
            color="#dc2626", lw=1.0, ls="--",
        )
        ax.axvline(
            coarse_plot,
            color="#111827", lw=0.9, ls=":", label="Rs PSD grossier",
        )
        # Le trait du Rs grossier peut être hors du zoom ; on impose les
        # limites pour garder le pic centré et lisible.
        ax.set_xlim(float(f_zoom[0]), float(f_zoom[-1]))
        ax.ticklabel_format(axis="x", style="plain", useOffset=False)
        ax.grid(alpha=0.25)
        ax.set_xlabel(f"Fréquence cyclique ({unit_label})", fontsize=7)
        ax.set_ylabel("Cyclospectre relatif (dB)", fontsize=7)
        ax.tick_params(labelsize=7)
        method = r.get("symbol_rate_method", "?")
        ax.set_title(
            f"#{carrier.get('id')}  Rs={carrier.get('measured_symbol_rate_hz', 0)/1e3:.2f} kBd\n"
            f"pic={r.get('cyclo_prominence_db', float('nan')):.1f} dB  "
            f"[{method}]",
            fontsize=8.5,
        )
        ax.legend(fontsize=6.5, loc="lower left")

    for idx in range(n, nrows * ncols):
        row, col = divmod(idx, ncols)
        axes[row][col].set_axis_off()

    fig.suptitle(
        "Cyclospectre de |y|² : pic à Rs et interpolation parabolique",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    fig.savefig(output_png, dpi=140)
    print(f"[figure] Cyclospectre enregistré dans {output_png}")

    if show:
        try:
            plt.show()
        except Exception as exc:
            print(f"[figure] Affichage interactif indisponible : {exc}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Résumé terminal
# ---------------------------------------------------------------------------

def print_summary(
    carriers: List[Dict[str, Any]],
    metadata: Dict[str, Any],
    carriers_path: str,
    plot_path: Optional[str],
    cyclo_plot_path: Optional[str] = None,
) -> None:
    print()
    print("Analyse des porteuses terminée")
    print(f"  Porteuses traitées  : {metadata['n_carriers']:10d}")
    print(f"  Analyses réussies   : {metadata['n_analyzed']:10d}")
    print(f"  Échecs              : {metadata['n_failed']:10d}")
    par = metadata.get("parallelization", {})
    if par:
        print(
            f"  Traitement          : {par.get('backend', '?')} "
            f"({par.get('jobs', 1)} processus)"
        )
    print()
    if carriers:
        print(
            "  #    Fc (MHz)   B (MHz)   Rs (kBd)   Méthode   Pic(dB)  "
            "Rolloff   Modulation   Conf.   SNR (dB)"
        )
        print("-" * 112)
        for carrier in carriers:
            if "analysis_error" in carrier:
                print(
                    f"{carrier.get('id', 0):3d}   ERREUR : {carrier['analysis_error']}"
                )
                continue
            ana = carrier.get("analysis", {})
            method = ana.get("symbol_rate_method", "?")
            method_short = "cyclo" if method == "cyclospectrum" else "PSD"
            print(
                f"{carrier.get('id', 0):3d} "
                f"{carrier.get('center_freq_hz', 0.0)/1e6:10.4f} "
                f"{carrier.get('bandwidth_hz', 0.0)/1e6:9.4f} "
                f"{carrier.get('measured_symbol_rate_hz', 0.0)/1e3:10.2f} "
                f"{method_short:>9s} "
                f"{ana.get('cyclospectrum_prominence_db', float('nan')):8.1f} "
                f"{carrier.get('measured_rolloff', 0.0):9.2f} "
                f"{carrier.get('measured_modulation', '?'):>10s} "
                f"{carrier.get('measured_modulation_confidence', 0.0):7.2f} "
                f"{ana.get('snr_db', float('nan')):8.2f}"
            )
    else:
        print("  Aucune porteuse à analyser.")
    print()
    print(f"  JSON mis à jour     : {carriers_path}")
    if plot_path:
        print(f"  Figure PSD/gabarit  : {plot_path}")
    if cyclo_plot_path:
        print(f"  Figure cyclospectre : {cyclo_plot_path}")


# ---------------------------------------------------------------------------
# Interface en ligne de commande
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Caractérisation des porteuses : rythme symbole, rolloff et "
            "modulation à partir des IQ canalises."
        )
    )
    parser.add_argument("--carriers", default=DEFAULT_CARRIERS,
                        help=f"Fichier de détection/canalisation (défaut : {DEFAULT_CARRIERS})")
    parser.add_argument("--plot", default=DEFAULT_PLOT,
                        help=f"Figure PSD/gabarit (défaut : {DEFAULT_PLOT})")
    parser.add_argument("--cyclo-plot", default=DEFAULT_CYCLO_PLOT,
                        help=f"Figure du cyclospectre (défaut : {DEFAULT_CYCLO_PLOT})")
    parser.add_argument("--no-plot", action="store_true",
                        help="Ne génère aucune figure")
    parser.add_argument("--show", action="store_true",
                        help="Affiche la figure")
    parser.add_argument("--nperseg", type=int, default=None,
                        help="Longueur de segment Welch (défaut : N//32, max 4096)")
    parser.add_argument("--cyclo-search-percent", type=float,
                        default=100.0 * DEFAULT_CYCLO_SEARCH_FRACTION,
                        help=(
                            "Demi-largeur de recherche du pic cyclospectal, "
                            "en pourcentage du Rs PSD (défaut : "
                            f"{100.0 * DEFAULT_CYCLO_SEARCH_FRACTION:.1f})"
                        ))
    parser.add_argument("--cyclo-min-prominence-db", type=float,
                        default=DEFAULT_CYCLO_MIN_PROMINENCE_DB,
                        help=(
                            "Proéminence minimale du pic cyclospectal pour "
                            f"l'utiliser (défaut : "
                            f"{DEFAULT_CYCLO_MIN_PROMINENCE_DB:.1f} dB)"
                        ))
    parser.add_argument("--jobs", type=int, default=0,
                        help=(
                            "Nombre de processus d'analyse en parallèle "
                            "(0 = tous les cœurs, 1 = séquentiel)"
                        ))
    parser.add_argument("--cyclo-max-samples", type=int,
                        default=DEFAULT_CYCLO_MAX_SAMPLES,
                        help=(
                            "Nombre maximal d'échantillons pour la FFT du "
                            "cyclospectre (0 = pas de limite, défaut : "
                            f"{DEFAULT_CYCLO_MAX_SAMPLES})"
                        ))
    parser.add_argument("--feature-max-symbols", type=int,
                        default=DEFAULT_FEATURE_MAX_SYMBOLS,
                        help=(
                            "Nombre maximal de symboles pour les moments "
                            "d'ordre élevé (0 = pas de limite, défaut : "
                            f"{DEFAULT_FEATURE_MAX_SYMBOLS})"
                        ))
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

        if not args.quiet:
            print(f"[analyze] {len(data['carriers'])} porteuse(s) à analyser")

        carriers, metadata = analyze_carriers(
            data=data,
            base_dir=base_dir,
            nperseg=args.nperseg,
            cyclo_search_fraction=args.cyclo_search_percent / 100.0,
            cyclo_min_prominence_db=args.cyclo_min_prominence_db,
            cyclo_max_samples=args.cyclo_max_samples,
            feature_max_symbols=args.feature_max_symbols,
            jobs=args.jobs,
            progress=not args.quiet,
        )

        update_carriers_json(carriers_path, data, carriers, metadata)

        plot_path = None
        cyclo_plot_path = None
        if not args.no_plot:
            plot_path = args.plot
            if not os.path.isabs(plot_path):
                plot_path = os.path.join(base_dir, plot_path)
            try:
                plot_analysis(carriers, plot_path, show=args.show)
            except Exception as exc:
                print(f"[avertissement] Figure non générée : {exc}", file=sys.stderr)
                plot_path = None

            cyclo_plot_path = args.cyclo_plot
            if not os.path.isabs(cyclo_plot_path):
                cyclo_plot_path = os.path.join(base_dir, cyclo_plot_path)
            try:
                plot_cyclospectrum(carriers, cyclo_plot_path, show=False)
            except Exception as exc:
                print(
                    f"[avertissement] Figure cyclospectre non générée : {exc}",
                    file=sys.stderr,
                )
                cyclo_plot_path = None

        print_summary(carriers, metadata, carriers_path, plot_path, cyclo_plot_path)
    except Exception as exc:
        print(f"[erreur] {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
