#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
transponder.py
==============

Simulation du contenu d'un transpondeur satellite de télécommunication.

Le script génère un signal complexe (I/Q) composé de plusieurs porteuses
indépendantes, chacune étant :

  * modulée en QPSK, OQPSK, 8PSK, 8APSK, 16QAM, 16APSK, 32APSK ou
    64APSK ;
  * mise en forme par un filtre en racine de cosinus surélevé (SRRC) ;
    pour OQPSK, la voie Q est retardée d'un demi-symbole ;
  * placée à une fréquence centrale telle que les supports fréquentiels
    des porteuses soient disjoints ;
  * affectée d'un SNR tiré entre un minimum propre à la modulation
    (2 dB pour QPSK/OQPSK, 6 dB pour 8PSK, 10 dB pour 16APSK,
    12 dB pour 16QAM, 15 dB pour 32APSK) et ce minimum + 5 dB.
    Les plages sont donc 2–7, 6–11, 10–15, 12–17 et 15–20 dB.

Le transpondeur contient **10 à 30 porteuses par défaut** (1 à 30
possible via les bornes de tirage).  Le plancher de bruit peut
présenter de 1 à 4 ondulations d'amplitude totale comprise entre 0,5 et 3 dB
crête-à-crête.

Pour les porteuses **QPSK**, la répartition est imposée :
1/2 DVB-S, 1/4 DVB-S2/S2X et 1/4 QPSK non structuré.  Les porteuses DVB-S2/S2X
embarquent une PLFRAME (SOF + PLS, payload, pilotes) ; les porteuses DVB-S
utilisent la chaîne MPEG-TS / RS / entrelacement / codage convolutif / QPSK.
Cela permet de valider de bout en bout l'étape ``dvb_detect.py``.

Pour les autres modulations, ``--dvb-share`` (0,5 par défaut) règle la
fraction de porteuses portant un MODCOD DVB-S2/S2X.  ``--qpsk-mode`` permet
de forcer la classe des porteuses QPSK (``auto`` par défaut, ou ``dvbs``,
``dvbs2``, ``plain``).

Sorties
-------
  * signal.bin          : données I/Q entrelacées, little-endian, soit en
                          entiers signés 16 bits (``int16_le``), soit en
                          flottants 32 bits (``float32_le``) ;
  * acquisition.json    : descripteur d'acquisition (``f0_hz``,
                          ``sample_rate_hz``, fichier et format I/Q)
                          lisible par les étapes d'analyse, y compris pour
                          de vrais signaux ;
  * signal_params.json  : paramètres complets de la simulation ;
  * spectrum.png        : spectre moyenné du signal généré (également affiché).

Exemple
-------
    python3 transponder.py --duration 0.1 --seed 0
    python3 transponder.py --dvb-share 1.0 --dvb-standards S2,S2X
    python3 transponder.py --qpsk-mode dvbs --carriers 12

Le module peut aussi être importé :

    from transponder import simulate_transponder
    x, params, iq = simulate_transponder(duration=0.05, seed=42)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from fractions import Fraction
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import resample_poly, upfirdn, welch

from acquisition import (
    DEFAULT_DESCRIPTOR,
    DEFAULT_FORMAT,
    FORMAT_FLOAT32,
    FORMAT_INT16,
    build_descriptor,
    encode_iq,
    format_full_scale,
    normalize_format,
    save_descriptor,
)
from dvb_tables import S2_MODCOD_TABLE, S2X_MODCOD_TABLE

# ---------------------------------------------------------------------------
# Constantes et valeurs par défaut
# ---------------------------------------------------------------------------

VERSION = "1.0"

DEFAULT_DURATION = 0.1          # s
DEFAULT_F0 = 0.0                # Hz (signal simulé en bande de base)
DEFAULT_FS = 40.0e6             # Hz (acquisition type USRP, 40 Msps)
DEFAULT_BANDWIDTH = 40.0e6      # Hz
DEFAULT_IQ_FORMAT = DEFAULT_FORMAT  # int16_le ou float32_le
# Fraction de la pleine échelle utilisée pour le pic du signal int16.
# 0.5 laisse 6 dB de recul, ce qui évite toute saturation lors des
# traitements ultérieurs (filtrage, démodulation, etc.).
DEFAULT_PEAK_FRACTION = 0.5
# Marge utile minimale (en symboles) pour une détection DVB-S fiable après
# le démarrage de l'entrelaceur convolutif.  Il s'agit d'un seuil indicatif :
# en dessous, la détection peut échouer même si le signal est correct.
DVBS_MIN_USEFUL_SYMBOLS = 45000
MIN_CARRIERS = 10
MAX_CARRIERS = 30
# Bornes absolues pour les tirages explicites (une seule porteuse possible).
ABSOLUTE_MIN_CARRIERS = 1
ABSOLUTE_MAX_CARRIERS = 30
MIN_CARRIER_BW = 0.1e6          # Hz
MAX_CARRIER_BW = 5.0e6          # Hz
# Bornes de roll-off utilisées pour traduire une plage de débits symboles
# en plage de bandes occupées : B = Rs * (1 + alpha).
MIN_ROLLOFF_FOR_BW = 0.05
MAX_ROLLOFF_FOR_BW = 0.40
DEFAULT_MIN_SYMBOL_RATE_KBDAUD = round(
    MIN_CARRIER_BW / (1.0 + MAX_ROLLOFF_FOR_BW) / 1e3, 1
)
DEFAULT_MAX_SYMBOL_RATE_KBDAUD = round(
    MAX_CARRIER_BW / (1.0 + MIN_ROLLOFF_FOR_BW) / 1e3, 1
)
# SNR minimal dépendant de la modulation : les constellations d'ordre
# élevé ne sont pas exploitables aux mêmes niveaux de bruit que QPSK.
MIN_SNR_DB_BY_MODULATION = {
    "QPSK": 2.0,
    "OQPSK": 2.0,
    "8PSK": 6.0,
    "8APSK": 8.0,
    "16APSK": 10.0,
    "16QAM": 12.0,
    "32APSK": 15.0,
    "64APSK": 18.0,
}
MIN_SNR_DB = min(MIN_SNR_DB_BY_MODULATION.values())
# La plage de SNR est [SNR_min, SNR_min + SNR_SPAN_DB] pour chaque modulation.
SNR_SPAN_DB = 5.0
MAX_SNR_DB = max(MIN_SNR_DB_BY_MODULATION.values()) + SNR_SPAN_DB
DEFAULT_SNR_MIN_DB = MIN_SNR_DB
DEFAULT_SNR_MAX_DB = MAX_SNR_DB
ROLLOFFS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40)
# Roll-offs normalisés DVB-S et DVB-S2/S2X (0,35 est le maximum de la norme).
DVB_ROLLOFFS = (0.20, 0.25, 0.35)
MODULATIONS = (
    "QPSK", "OQPSK", "8PSK", "8APSK",
    "16QAM", "16APSK", "32APSK", "64APSK",
)

# Simulation optionnelle de porteuses DVB-S2 / DVB-S2X.  La fraction de
# porteuses portant un en-tête DVB est réglable ; par défaut, la moitié des
# porteuses embarque une PLFRAME.  Seules les modulations que le reste de la
# chaîne sait démoduler sont retenues.
DEFAULT_DVB_SHARE = 0.5
DVB_STANDARDS = ("S2", "S2X")
DVB_SUPPORTED_MODULATIONS = (
    "QPSK", "8PSK", "8APSK", "16APSK", "32APSK", "64APSK"
)

# Répartition imposée pour les porteuses QPSK :
#   1/2 DVB-S, 1/4 DVB-S2/S2X, 1/4 QPSK non structuré.
QPSK_MODES = ("auto", "dvbs", "dvbs2", "plain")
DEFAULT_QPSK_MODE = "auto"
QPSK_PROBABILITIES = {
    "dvbs": 0.50,
    "dvbs2": 0.25,
    "plain": 0.25,
}
DVBS_CODE_RATES = ("1/2", "2/3", "3/4", "5/6", "6/7", "7/8")

_DVBS_SIM_AVAILABLE: Optional[bool] = None


def dvbs_simulation_available() -> bool:
    """Indique si la chaîne DVB-S (CommPy, reedsolo) est importable."""
    global _DVBS_SIM_AVAILABLE
    if _DVBS_SIM_AVAILABLE is None:
        try:
            import simulateur_dvbs  # noqa: F401
            _DVBS_SIM_AVAILABLE = True
        except Exception:
            _DVBS_SIM_AVAILABLE = False
    return bool(_DVBS_SIM_AVAILABLE)

# Suréchantillonnage utilisé pour la génération des porteuses avant
# rééchantillonnage vers la fréquence d'échantillonnage finale.
GEN_SPS = 16
SRRC_SPAN = 64                  # en symboles

# PSD de bruit arbitraire. Le signal est normalisé en sortie ; seule la
# valeur relative du bruit et des porteuses importe.
NOISE_PSD = 1.0

EPS = 1e-30


# ---------------------------------------------------------------------------
# Utilitaires
# ---------------------------------------------------------------------------

def db_to_lin(db: float) -> float:
    """Conversion dB -> puissance linéaire."""
    return 10.0 ** (db / 10.0)


def constellation_points(modulation: str) -> np.ndarray:
    """Retourne les points de la constellation, normalisés à une puissance
    moyenne unitaire.

    Modulations disponibles : QPSK, OQPSK, 8PSK, 8APSK, 16QAM, 16APSK,
    32APSK, 64APSK.  OQPSK utilise la constellation QPSK ; le décalage d'un
    demi-symbole entre I et Q est appliqué lors de la mise en forme.
    Les constellations 8APSK / 64APSK utilisent par défaut respectivement
    la variante 2+4+2 100/180 et 8+16+20+20 7/9 ; les variantes exactes
    d'un MODCOD sont obtenues via ``dvb_modcod_constellation``.
    """
    modulation = modulation.upper().replace("-", "")

    if modulation == "QPSK":
        return np.array([1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j],
                        dtype=np.complex128) / np.sqrt(2.0)

    if modulation == "OQPSK":
        # Même constellation que QPSK ; le décalage I/Q est temporel.
        return constellation_points("QPSK")

    if modulation == "8PSK":
        return np.exp(1j * 2.0 * np.pi * np.arange(8) / 8.0)

    if modulation == "8APSK":
        points, _bits = dvbs2x_8apsk_2_4_2_points()
        return points

    if modulation == "64APSK":
        points, _bits = dvbs2x_64apsk_8_16_20_20_points()
        return points

    if modulation == "16QAM":
        # 16-QAM carré, niveaux I/Q {-3,-1,+1,+3}/sqrt(10), puissance
        # moyenne unitaire.  Ordre : I décroissant, puis Q décroissant.
        levels = np.array([3.0, 1.0, -1.0, -3.0]) / np.sqrt(10.0)
        points = [complex(i, q) for i in levels for q in levels]
        return np.array(points, dtype=np.complex128)

    if modulation == "16APSK":
        # 16APSK du standard DVB-S2 : anneau intérieur de 4 points,
        # anneau extérieur de 12 points, rapport de rayons gamma = 2.57.
        gamma = 2.57
        r1 = np.sqrt(16.0 / (4.0 + 12.0 * gamma ** 2))
        r2 = gamma * r1
        inner = r1 * np.exp(1j * 2.0 * np.pi * np.arange(4) / 4.0)
        outer = r2 * np.exp(1j * (2.0 * np.pi * np.arange(12) / 12.0
                                  + np.pi / 12.0))
        return np.concatenate((inner, outer))

    if modulation == "32APSK":
        # 32APSK à 3 anneaux (4 + 12 + 16), rapports de rayons
        # gamma1 = 2.84 et gamma2 = 5.27 (valeurs de type DVB-S2).
        # Anneau intérieur : 4 points à 0°, 90°, 180°, 270°.
        # Anneau médian   : 12 points à 15° + 30°k.
        # Anneau extérieur: 16 points à 22.5°k.
        gamma1 = 2.84
        gamma2 = 5.27
        r1 = np.sqrt(
            32.0 / (4.0 + 12.0 * gamma1 ** 2 + 16.0 * gamma2 ** 2)
        )
        r2 = gamma1 * r1
        r3 = gamma2 * r1
        inner = r1 * np.exp(1j * 2.0 * np.pi * np.arange(4) / 4.0)
        middle = r2 * np.exp(
            1j * (2.0 * np.pi * np.arange(12) / 12.0 + np.pi / 12.0)
        )
        outer = r3 * np.exp(1j * 2.0 * np.pi * np.arange(16) / 16.0)
        return np.concatenate((inner, middle, outer))

    raise ValueError(f"Modulation inconnue : {modulation}")


#: Constellations 32APSK DVB-S2X 4+8+4+16 (EN 302 307-2, Table 12d).
#: Chaque ligne donne (deux bits de tête, bit de queue, anneau, phases
#: pour (p,q) = (0,0), (0,1), (1,0), (1,1)), en unités de π.
DVB_S2X_32APSK_48416_ROWS = (
    ("00", 0, "R1", (1.0 / 4, 7.0 / 4, 3.0 / 4, 5.0 / 4)),
    ("00", 1, "R4", (7.0 / 16, 25.0 / 16, 9.0 / 16, 23.0 / 16)),
    ("01", 0, "R2", (1.0 / 12, 23.0 / 12, 11.0 / 12, 13.0 / 12)),
    ("01", 1, "R4", (1.0 / 16, 31.0 / 16, 15.0 / 16, 17.0 / 16)),
    ("10", 0, "R2", (5.0 / 12, 19.0 / 12, 7.0 / 12, 17.0 / 12)),
    ("10", 1, "R4", (5.0 / 16, 27.0 / 16, 11.0 / 16, 21.0 / 16)),
    ("11", 0, "R3", (1.0 / 4, 7.0 / 4, 3.0 / 4, 5.0 / 4)),
    ("11", 1, "R4", (3.0 / 16, 29.0 / 16, 13.0 / 16, 19.0 / 16)),
)


def dvbs2x_32apsk_4_8_4_16_points(
    gamma1: float = 2.6,
    gamma2: float = 2.99,
    gamma3: float = 5.6,
) -> tuple:
    """Constellation 32APSK DVB-S2X 4+8+4+16 et table de bits.

    ``gamma1``, ``gamma2`` et ``gamma3`` sont les rapports R2/R1, R3/R1 et
    R4/R1 du Tableau 12e : 2,6/2,99/5,6 pour 128/180, 2,6/2,86/5,6 pour
    132/180 (32APSK 11/15) et 2,8/3,08/5,6 pour 140/180.

    Retourne ``(points, bits)`` avec les points normalisés à une puissance
    moyenne unitaire et les étiquettes de 5 bits dans l'ordre des points,
    conformément au Tableau 12d.
    """
    radius = {
        "R1": 1.0,
        "R2": float(gamma1),
        "R3": float(gamma2),
        "R4": float(gamma3),
    }
    phases = ((0, 0), (0, 1), (1, 0), (1, 1))
    point_list = []
    bit_list = []
    for head, tail, ring, quarter_turns in DVB_S2X_32APSK_48416_ROWS:
        for (p, q), turns in zip(phases, quarter_turns):
            bit_list.append(f"{head}{p}{q}{tail}")
            point_list.append(
                radius[ring] * np.exp(1j * np.pi * float(turns))
            )
    points = np.asarray(point_list, dtype=np.complex128)
    points /= np.sqrt(np.mean(np.abs(points) ** 2))
    return points, tuple(bit_list)



#: Constellations 8APSK DVB-S2X (2+4+2, EN 302 307-2 Table 10a).
_DVBS2X_8APSK_2_4_2_RINGS = (1, 2, 2, 3, 1, 2, 2, 3)
_DVBS2X_8APSK_2_4_2_ANGLES = (
    1.0, 1.352, -1.352, 1.0, 0.0, -0.352, 0.352, 0.0,
)


def dvbs2x_8apsk_2_4_2_points(
    gamma1: float = 5.32,
    gamma2: float = 6.8,
) -> tuple:
    """Constellation 8APSK DVB-S2X 2+4+2 et table de bits (3 bits).

    ``gamma1`` = R2/R1 et ``gamma2`` = R3/R1 (Table 10b de
    l'EN 302 307-2) : 5,32/6,8 pour 8APSK 5/9-L (100/180) et
    6,39/8,0 pour 8APSK 26/45-L (104/180).
    """
    radii = (1.0, float(gamma1), float(gamma2))
    points = np.asarray([
        radii[ring - 1] * np.exp(1j * np.pi * angle)
        for ring, angle in zip(
            _DVBS2X_8APSK_2_4_2_RINGS,
            _DVBS2X_8APSK_2_4_2_ANGLES,
        )
    ], dtype=np.complex128)
    points /= np.sqrt(np.mean(np.abs(points) ** 2))
    bits = tuple(format(i, "03b") for i in range(8))
    return points, bits

_DVBS2X_64APSK_16_16_16_16_RINGS = "1111111111111111222222222222222244444444444444443333333333333333"
_DVBS2X_64APSK_16_16_16_16_ANGLES = (
    (1, 16), (3, 16), (7, 16), (5, 16), (15, 16), (13, 16), (9, 16), (11, 16),
    (31, 16), (29, 16), (25, 16), (27, 16), (17, 16), (19, 16), (23, 16), (21, 16),
    (1, 16), (3, 16), (7, 16), (5, 16), (15, 16), (13, 16), (9, 16), (11, 16),
    (31, 16), (29, 16), (25, 16), (27, 16), (17, 16), (19, 16), (23, 16), (21, 16),
    (1, 16), (3, 16), (7, 16), (5, 16), (15, 16), (13, 16), (9, 16), (11, 16),
    (31, 16), (29, 16), (25, 16), (27, 16), (17, 16), (19, 16), (23, 16), (21, 16),
    (1, 16), (3, 16), (7, 16), (5, 16), (15, 16), (13, 16), (9, 16), (11, 16),
    (31, 16), (29, 16), (25, 16), (27, 16), (17, 16), (19, 16), (23, 16), (21, 16),
)

_DVBS2X_64APSK_8_16_20_20_RINGS = "2423443324234433142314231423142324234433242344331423142314231423"
_DVBS2X_64APSK_8_16_20_20_ANGLES = (
    (25, 16), (7, 4), (27, 16), (7, 4), (31, 20), (33, 20), (31, 20), (33, 20),
    (23, 16), (5, 4), (21, 16), (5, 4), (29, 20), (27, 20), (29, 20), (27, 20),
    (13, 8), (37, 20), (29, 16), (37, 20), (15, 8), (39, 20), (31, 16), (39, 20),
    (11, 8), (23, 20), (19, 16), (23, 20), (9, 8), (21, 20), (17, 16), (21, 20),
    (7, 16), (1, 4), (5, 16), (1, 4), (9, 20), (7, 20), (9, 20), (7, 20),
    (9, 16), (3, 4), (11, 16), (3, 4), (11, 20), (13, 20), (11, 20), (13, 20),
    (3, 8), (3, 20), (3, 16), (3, 20), (1, 8), (1, 20), (1, 16), (1, 20),
    (5, 8), (17, 20), (13, 16), (17, 20), (7, 8), (19, 20), (15, 16), (19, 20),
)

_DVBS2X_64APSK_4_12_20_28_RINGS = "4444444444441111444444443333222244443333444422223333333333332222"
_DVBS2X_64APSK_4_12_20_28_ANGLES = (
    (1, 4), (7, 4), (3, 4), (5, 4), (13, 28), (43, 28), (15, 28), (41, 28),
    (1, 28), (55, 28), (27, 28), (29, 28), (1, 4), (7, 4), (3, 4), (5, 4),
    (9, 28), (47, 28), (19, 28), (37, 28), (11, 28), (45, 28), (17, 28), (39, 28),
    (1, 20), (39, 20), (19, 20), (21, 20), (1, 12), (23, 12), (11, 12), (13, 12),
    (5, 28), (51, 28), (23, 28), (33, 28), (9, 20), (31, 20), (11, 20), (29, 20),
    (3, 28), (53, 28), (25, 28), (31, 28), (5, 12), (19, 12), (7, 12), (17, 12),
    (1, 4), (7, 4), (3, 4), (5, 4), (7, 20), (33, 20), (13, 20), (27, 20),
    (3, 20), (37, 20), (17, 20), (23, 20), (1, 4), (7, 4), (3, 4), (5, 4),
)

def _dvbs2x_64apsk_from_tables(
    radii, ring_codes: str, angles) -> tuple:
    """Construit une 64APSK normalisée à partir des tables ETSI."""
    r = np.asarray(radii, dtype=np.float64)
    points = np.empty(64, dtype=np.complex128)
    for index, (ring, frac) in enumerate(zip(ring_codes, angles)):
        points[index] = r[int(ring) - 1] * np.exp(
            1j * np.pi * frac[0] / frac[1]
        )
    points /= np.sqrt(np.mean(np.abs(points) ** 2))
    bits = tuple(format(i, "06b") for i in range(64))
    return points, bits


def dvbs2x_64apsk_16_16_16_16_points(
    gamma1: float = 1.88,
    gamma2: float = 2.72,
    gamma3: float = 3.95,
) -> tuple:
    """64APSK DVB-S2X 16+16+16+16 (Table 13a ; 128/180)."""
    return _dvbs2x_64apsk_from_tables(
        (1.0, float(gamma1), float(gamma2), float(gamma3)),
        _DVBS2X_64APSK_16_16_16_16_RINGS,
        _DVBS2X_64APSK_16_16_16_16_ANGLES,
    )


def dvbs2x_64apsk_4_12_20_28_points(
    gamma1: float = 2.4,
    gamma2: float = 4.3,
    gamma3: float = 7.0,
) -> tuple:
    """64APSK DVB-S2X 4+12+20+28 (Table 13e ; 132/180)."""
    return _dvbs2x_64apsk_from_tables(
        (1.0, float(gamma1), float(gamma2), float(gamma3)),
        _DVBS2X_64APSK_4_12_20_28_RINGS,
        _DVBS2X_64APSK_4_12_20_28_ANGLES,
    )


def dvbs2x_64apsk_8_16_20_20_points(
    gamma1: float = 2.2,
    gamma2: float = 3.6,
    gamma3: float = 5.2,
) -> tuple:
    """64APSK DVB-S2X 8+16+20+20 (Table 13c ; 7/9, 4/5, 5/6)."""
    return _dvbs2x_64apsk_from_tables(
        (1.0, float(gamma1), float(gamma2), float(gamma3)),
        _DVBS2X_64APSK_8_16_20_20_RINGS,
        _DVBS2X_64APSK_8_16_20_20_ANGLES,
    )


def dvb_modcod_constellation(
    standard: str, modcod: int,
) -> Optional[tuple]:
    """Constellation exacte d'un MODCOD DVB-S2X 8APSK/64APSK.

    Retourne ``(points, bits)`` pour les MODCOD DVB-S2X dont la
    constellation est définie par une variante précise (8APSK-L,
    64APSK/64APSK-L), sinon ``None``.
    """
    if str(standard).upper() not in ("S2X", "DVB-S2X"):
        return None
    key = int(modcod)
    if key == 138:   # 8APSK 5/9-L  -> 2+4+2APSK 100/180
        return dvbs2x_8apsk_2_4_2_points(5.32, 6.8)
    if key == 140:   # 8APSK 26/45-L -> 2+4+2APSK 104/180
        return dvbs2x_8apsk_2_4_2_points(6.39, 8.0)
    if key == 184:   # 64APSK 32/45-L -> 16+16+16+16APSK 128/180
        return dvbs2x_64apsk_16_16_16_16_points(1.88, 2.72, 3.95)
    if key == 186:   # 64APSK 11/15 -> 4+12+20+28APSK 132/180
        return dvbs2x_64apsk_4_12_20_28_points(2.4, 4.3, 7.0)
    if key in (190, 194):  # 64APSK 7/9 et 4/5 -> 8+16+20+20
        return dvbs2x_64apsk_8_16_20_20_points(2.2, 3.6, 5.2)
    if key == 198:   # 64APSK 5/6 -> 8+16+20+20
        return dvbs2x_64apsk_8_16_20_20_points(2.2, 3.5, 5.0)
    if key == 178:   # 32APSK 32/45 -> 4+8+4+16 128/180
        return dvbs2x_32apsk_4_8_4_16_points(2.6, 2.99, 5.6)
    if key == 180:   # 32APSK 11/15 -> 4+8+4+16 132/180
        return dvbs2x_32apsk_4_8_4_16_points(2.6, 2.86, 5.6)
    if key == 182:   # 32APSK 7/9 -> 4+8+4+16 140/180
        return dvbs2x_32apsk_4_8_4_16_points(2.8, 3.08, 5.6)
    return None


def srrc_taps(sps: int, span: int, alpha: float) -> np.ndarray:
    """Filtre SRRC (Root Raised Cosine) normalisé à une énergie unitaire.

    Paramètres
    ----------
    sps : nombre d'échantillons par symbole.
    span : longueur du filtre en symboles (de part et d'autre).
    alpha : rolloff (0 < alpha <= 1).
    """
    if alpha < 0.0 or alpha > 1.0:
        raise ValueError("Le rolloff doit être compris entre 0 et 1.")

    n = span * sps
    t = np.arange(-n // 2, n // 2 + 1, dtype=np.float64) / sps

    # Formule générale du SRRC.
    num = (np.sin(np.pi * t * (1.0 - alpha))
           + 4.0 * alpha * t * np.cos(np.pi * t * (1.0 + alpha)))
    den = np.pi * t * (1.0 - (4.0 * alpha * t) ** 2)

    with np.errstate(divide="ignore", invalid="ignore"):
        h = num / den

    # t = 0
    h[np.abs(t) < 1e-12] = 1.0 - alpha + 4.0 * alpha / np.pi

    # Singularités t = +/- 1/(4 alpha)
    if alpha > 0.0:
        ts = 1.0 / (4.0 * alpha)
        limit = (alpha / np.sqrt(2.0)) * (
            (1.0 + 2.0 / np.pi) * np.sin(np.pi / (4.0 * alpha))
            + (1.0 - 2.0 / np.pi) * np.cos(np.pi / (4.0 * alpha))
        )
        for s in (-ts, ts):
            idx = np.where(np.isclose(t, s, atol=1e-12, rtol=0.0))[0]
            if idx.size:
                h[idx] = limit

    h /= np.sqrt(np.sum(h * h))
    return h


def _fraction_ratio(ratio: float, max_denominator: int = 1000) -> Fraction:
    """Approxime un rapport réel par une fraction de petit dénominateur."""
    return Fraction(float(ratio)).limit_denominator(max_denominator)


# ---------------------------------------------------------------------------
# Catalogue DVB-S2 / DVB-S2X utilisable par le simulateur de transpondeur
# ---------------------------------------------------------------------------

def _modulation_name_from_modcod(name: str) -> str:
    """Extrait le nom de modulation d'un libellé MODCOD (``QPSK 1/4``...)."""
    return str(name).split()[0].upper()


def dvb_modcod_candidates(
    allowed_modulations: Sequence[str],
    standards: Sequence[str] = DVB_STANDARDS,
) -> List[Dict[str, Any]]:
    """Liste les MODCOD DVB compatibles avec les modulations démodulables.

    Le projet sait démoduler QPSK, OQPSK, 8PSK, 8APSK, 16QAM, 16APSK,
    32APSK et 64APSK.  Les MODCOD DVB-S2X en 128APSK et 256APSK sont donc
    volontairement écartés de la simulation, mais restent détectables par
    ``dvb_detect.py`` sur un signal réel.
    """
    allowed = {str(m).upper() for m in allowed_modulations}
    wanted = {str(s).upper() for s in standards}
    candidates: List[Dict[str, Any]] = []

    if "S2" in wanted or "DVB-S2" in wanted:
        for modcod, (name, bps) in sorted(S2_MODCOD_TABLE.items()):
            modulation = _modulation_name_from_modcod(name)
            if modulation in DVB_SUPPORTED_MODULATIONS and modulation in allowed:
                candidates.append({
                    "standard": "S2",
                    "modcod": int(modcod),
                    "modcod_name": name,
                    "modulation": modulation,
                    "bits_per_symbol": int(bps),
                    "frame_type": "NORMAL",
                })

    if "S2X" in wanted or "DVB-S2X" in wanted:
        for pls, (name, bps, fec_type) in sorted(S2X_MODCOD_TABLE.items()):
            modulation = _modulation_name_from_modcod(name)
            if modulation in DVB_SUPPORTED_MODULATIONS and modulation in allowed:
                candidates.append({
                    "standard": "S2X",
                    "modcod": int(pls),
                    "modcod_name": name,
                    "modulation": modulation,
                    "bits_per_symbol": int(bps),
                    "frame_type": str(fec_type),
                })

    return candidates


def build_dvb_symbol_sequence(
    rng: np.random.Generator,
    n_symbols: int,
    spec: Dict[str, Any],
) -> np.ndarray:
    """Construit une suite de symboles DVB (en-têtes + payloads), sans bruit.

    Les trames sont concaténées jusqu'à couvrir ``n_symbols``.  Le
    simulateur de transpondeur ajoute ensuite le bruit propre à la
    porteuse et la mise en forme SRRC.
    """
    from simulator import DVB_Simulator

    standard = str(spec["standard"])
    modcod = int(spec["modcod"])
    pilots = int(spec.get("pilots", 0))
    frame_type = str(spec.get("frame_type", "NORMAL"))
    modulation = str(spec.get("modulation", "")).upper()
    exact = dvb_modcod_constellation(standard, modcod)
    if exact is not None:
        payload_constellation = exact[0]
    elif modulation:
        payload_constellation = constellation_points(modulation)
    else:
        payload_constellation = None

    seed = int(rng.integers(0, 2 ** 31 - 1))
    sim = DVB_Simulator(snr_db=np.inf, seed=seed)

    frames: List[np.ndarray] = []
    total = 0
    while total < n_symbols:
        frame = sim.build_frame(
            standard=standard,
            modcod=modcod,
            pilots=pilots,
            frame_type=frame_type,
            payload_constellation=payload_constellation,
        )
        frames.append(frame)
        total += int(frame.size)

    if not frames:
        return np.zeros(0, dtype=np.complex128)
    return np.concatenate(frames)[:n_symbols]


def build_dvbs_symbol_sequence(
    rng: np.random.Generator,
    n_symbols: int,
    spec: Dict[str, Any],
) -> np.ndarray:
    """Construit une suite de symboles QPSK DVB-S, sans bruit.

    La chaîne DVB-S (TS, embrouillage, RS, entrelacement, codage
    convolutif, poinçonnage, QPSK) est celle du projet ``détecteur_DVB-S``.
    Le nombre de paquets TS est augmenté jusqu'à couvrir ``n_symbols``.
    """
    from simulateur_dvbs import (
        DEINT_DELAY,
        build_dvbs_symbols,
        generate_ts_packets_rng,
    )

    code_rate = str(spec.get("code_rate", "1/2"))
    bit_shift = int(spec.get("bit_shift", 0))
    phase_deg = float(spec.get("phase_deg", 0.0))

    # Les FIFO de l'entrelaceur sont pré-remplis avec des octets aléatoires
    # (fill_rng) : le flux démarre directement sur des données aléatoires,
    # sans la longue suite de zéros qui créait une raie DC.  Aucun décalage
    # n'est introduit, donc l'alignement RS/sync du récepteur est conservé.
    # ``prime_bytes`` reste disponible pour un amorçage par rejet.
    prime_bytes = int(spec.get("prime_bytes", 0))

    # ``convolutional_interleave(..., flush=True)`` ajoute DEINT_DELAY octets
    # nuls en fin de flux pour vider les FIFO.  Ces zéros produisent une
    # longue suite de symboles identiques (donc une raie DC) s'ils tombent
    # dans la fenêtre livrée.  On exige donc de disposer de n_symbols utiles
    # *plus* toute la queue de flush, et on ne prélève que les n_symbols
    # premiers (données réelles).
    rate = float(Fraction(code_rate))
    flush_symbols = int(np.ceil(DEINT_DELAY * 8.0 * rate)) + 2 * SRRC_SPAN

    # Une trame de 8 paquets produit environ 25 à 31 ksymbols selon le
    # rendement.  On part d'une estimation large puis on double si besoin.
    n_frames = max(1, int(np.ceil(n_symbols / 20000.0)))
    symbols = np.zeros(0, dtype=np.complex128)
    for _ in range(10):
        ts_bytes = generate_ts_packets_rng(rng, n_frames)
        symbols = build_dvbs_symbols(
            ts_bytes,
            bit_shift=bit_shift,
            code_rate=code_rate,
            rng=rng,
            phase_deg=phase_deg,
            prime_bytes=prime_bytes,
            fill_rng=rng,
        )
        if symbols.size >= n_symbols + flush_symbols:
            break
        n_frames *= 2

    return symbols[:n_symbols]


# ---------------------------------------------------------------------------
# Allocation des porteuses dans la bande du transpondeur
# ---------------------------------------------------------------------------

def allocate_carriers(
    rng: np.random.Generator,
    n_carriers: int,
    band_bw: float = DEFAULT_BANDWIDTH,
    min_bw: float = MIN_CARRIER_BW,
    max_bw: float = MAX_CARRIER_BW,
    min_gap: float = 0.10e6,
    max_gap: float = 1.00e6,
    min_edge_guard: float = 0.50e6,
    max_attempts: int = 2000,
    modulations: Optional[Sequence[str]] = None,
    dvb_share: float = 0.0,
    dvb_standards: Sequence[str] = DVB_STANDARDS,
    qpsk_mode: str = DEFAULT_QPSK_MODE,
    snr_min_db: float = DEFAULT_SNR_MIN_DB,
    snr_max_db: float = DEFAULT_SNR_MAX_DB,
    dvb_pilots: str = "auto",
) -> List[Dict[str, Any]]:
    """Tire aléatoirement des largeurs de bande et des espacements, puis
    place les porteuses de façon à ce que leurs supports soient disjoints.

    La largeur de bande d'une porteuse est sa bande occupée
    ``Rs * (1 + rolloff)``.  Les porteuses sont réparties sur toute la
    bande du transpondeur, avec une marge de garde aux bords et des
    espacements aléatoires entre leurs supports.

    ``modulations`` permet de restreindre le tirage à un sous-ensemble
    (par exemple ``("OQPSK",)`` pour un test).
    """
    if not (ABSOLUTE_MIN_CARRIERS <= n_carriers <= ABSOLUTE_MAX_CARRIERS):
        raise ValueError(
            f"Le nombre de porteuses doit être compris entre "
            f"{ABSOLUTE_MIN_CARRIERS} et {ABSOLUTE_MAX_CARRIERS}."
        )

    snr_min_db = float(snr_min_db)
    snr_max_db = float(snr_max_db)
    if (
        not np.isfinite(snr_min_db)
        or not np.isfinite(snr_max_db)
        or snr_max_db < snr_min_db
    ):
        raise ValueError(
            "La plage de SNR est invalide "
            "(SNR min > SNR max ou valeur non finie)."
        )

    if modulations is None:
        allowed_modulations = tuple(MODULATIONS)
    else:
        allowed_modulations = tuple(str(m).upper() for m in modulations)
        if not allowed_modulations:
            raise ValueError("La liste des modulations est vide.")
        unknown = [m for m in allowed_modulations if m not in MODULATIONS]
        if unknown:
            raise ValueError(
                f"Modulations inconnues : {', '.join(unknown)}. "
                f"Disponibles : {', '.join(MODULATIONS)}."
            )

    dvb_share = float(dvb_share)
    if not (0.0 <= dvb_share <= 1.0):
        raise ValueError("La fraction de porteuses DVB doit être dans [0, 1].")

    qpsk_mode = str(qpsk_mode).lower()
    if qpsk_mode not in QPSK_MODES:
        raise ValueError(
            f"Mode QPSK inconnu : {qpsk_mode}. "
            f"Disponibles : {', '.join(QPSK_MODES)}."
        )

    dvb_pilots = str(dvb_pilots).lower()
    if dvb_pilots not in ("auto", "0", "1"):
        raise ValueError(
            "Le mode pilotes DVB doit valoir 'auto', '0' ou '1'."
        )

    # Candidats DVB-S2/S2X pour les porteuses non QPSK et pour la classe
    # QPSK « DVB-S2/S2X ».  Le mode QPSK impose la répartition
    # 1/2 DVB-S, 1/4 DVB-S2/S2X, 1/4 QPSK nu.
    dvb_candidates = dvb_modcod_candidates(allowed_modulations, dvb_standards)
    dvb_candidates_by_mod: Dict[str, List[Dict[str, Any]]] = {}
    for candidate in dvb_candidates:
        dvb_candidates_by_mod.setdefault(
            candidate["modulation"], []
        ).append(candidate)

    log_min = np.log(min_bw)
    log_max = np.log(max_bw)

    bws: Optional[np.ndarray] = None
    gaps: Optional[np.ndarray] = None

    # On tire des largeurs log-uniformes pour couvrir aussi bien les
    # porteuses étroites que les larges.  On rejette les tirages dont
    # l'encombrement total dépasse la bande disponible.
    for _ in range(max_attempts):
        cand_bws = np.exp(rng.uniform(log_min, log_max, size=n_carriers))
        cand_gaps = rng.uniform(min_gap, max_gap, size=max(0, n_carriers - 1))
        total = float(cand_bws.sum() + cand_gaps.sum())
        if total <= band_bw - 2.0 * min_edge_guard:
            bws, gaps = cand_bws, cand_gaps
            break

    if bws is None:
        # Repli déterministe si les tirages ont échoué : on réduit les
        # largeurs pour tenir dans la bande.
        gaps = np.full(max(0, n_carriers - 1), min_gap)
        available = band_bw - 2.0 * min_edge_guard - gaps.sum()
        bws = np.full(n_carriers, np.clip(available / n_carriers,
                                          min_bw, max_bw))

    # Répartition de l'espace libre (marges de garde et espaces entre
    # porteuses) pour étaler les porteuses sur toute la bande.  Les
    # intervalles libres sont tirés aléatoirement, ce qui évite de
    # regrouper toutes les porteuses dans un même sous-ensemble de la bande.
    total = float(bws.sum() + gaps.sum())
    free = max(0.0, band_bw - total - 2.0 * min_edge_guard)
    n_free_slots = n_carriers + 1  # bord gauche, N-1 gaps, bord droit
    weights = rng.uniform(0.2, 1.0, size=n_free_slots)
    weights /= weights.sum()
    extra = free * weights

    left = -band_bw / 2.0 + min_edge_guard + float(extra[0])

    carriers: List[Dict[str, Any]] = []
    for i in range(n_carriers):
        bw = float(bws[i])
        center = left + bw / 2.0
        left += bw

        modulation = str(rng.choice(allowed_modulations))
        dvb_spec: Optional[Dict[str, Any]] = None
        dvbs_spec: Optional[Dict[str, Any]] = None

        if modulation == "QPSK":
            # Répartition imposée des porteuses QPSK :
            #   1/2 DVB-S, 1/4 DVB-S2/S2X, 1/4 QPSK non structuré.
            if qpsk_mode == "auto":
                qpsk_class = str(rng.choice(
                    ("dvbs", "dvbs2", "plain"),
                    p=(
                        QPSK_PROBABILITIES["dvbs"],
                        QPSK_PROBABILITIES["dvbs2"],
                        QPSK_PROBABILITIES["plain"],
                    ),
                ))
            else:
                qpsk_class = qpsk_mode
        else:
            # Les autres modulations conservent l'ancien comportement :
            # une fraction ``dvb_share`` peut porter un MODCOD DVB-S2/S2X.
            qpsk_class = "plain"
            if (
                dvb_candidates_by_mod.get(modulation)
                and float(rng.random()) < dvb_share
            ):
                qpsk_class = "dvbs2"

        if qpsk_class == "dvbs" and not dvbs_simulation_available():
            # Dépendances CommPy/reedsolo absentes : repli QPSK non structuré
            # pour ne pas bloquer la simulation.
            qpsk_class = "plain"

        if qpsk_class == "dvbs":
            dvbs_spec = {
                "code_rate": str(rng.choice(DVBS_CODE_RATES)),
                "bit_shift": int(rng.integers(0, 8)),
                "phase_deg": 0.0,
            }
            rolloff = float(rng.choice(DVB_ROLLOFFS))
        elif qpsk_class == "dvbs2":
            candidates = dvb_candidates_by_mod.get(modulation, [])
            if candidates:
                pick = candidates[int(rng.integers(0, len(candidates)))]
                modulation = str(pick["modulation"])
                if dvb_pilots == "auto":
                    pilots = int(rng.integers(0, 2))
                else:
                    pilots = int(dvb_pilots)
                frame_type = str(pick["frame_type"])
                if pick["standard"] == "S2":
                    frame_type = (
                        "SHORT" if float(rng.random()) < 0.25 else "NORMAL"
                    )
                dvb_spec = {
                    "standard": str(pick["standard"]),
                    "modcod": int(pick["modcod"]),
                    "modcod_name": str(pick["modcod_name"]),
                    "modulation": modulation,
                    "bits_per_symbol": int(pick["bits_per_symbol"]),
                    "pilots": pilots,
                    "frame_type": frame_type,
                }
                rolloff = float(rng.choice(DVB_ROLLOFFS))
            else:
                rolloff = float(rng.choice(ROLLOFFS))
        else:
            rolloff = float(rng.choice(ROLLOFFS))

        # Plage SNR par modulation, encadrée par les bornes globales.
        nominal_min = float(MIN_SNR_DB_BY_MODULATION[modulation])
        nominal_max = float(nominal_min + SNR_SPAN_DB)
        min_snr_db = max(nominal_min, snr_min_db)
        max_snr_db = min(nominal_max, snr_max_db)
        if max_snr_db < min_snr_db:
            # La plage demandée est incompatible avec le minimum nominal
            # de la modulation : on applique la plage globale.
            min_snr_db = snr_min_db
            max_snr_db = snr_max_db
        snr_db = float(rng.uniform(min_snr_db, max_snr_db))
        phase = float(rng.uniform(0.0, 2.0 * np.pi))

        carrier = {
            "id": i,
            "center_freq_hz": center,
            "bandwidth_hz": bw,
            "occupied_band_hz": [center - bw / 2.0, center + bw / 2.0],
            "symbol_rate_hz": bw / (1.0 + rolloff),
            "rolloff": rolloff,
            "modulation": modulation,
            "snr_db": snr_db,
            "min_snr_db": min_snr_db,
            "max_snr_db": max_snr_db,
            "phase_rad": phase,
            "iq_offset_symbols": 0.5 if modulation == "OQPSK" else 0.0,
            "dvb": dvb_spec,
            "dvbs": dvbs_spec,
        }
        if dvb_spec is not None:
            carrier["dvb_standard"] = "DVB-" + dvb_spec["standard"]
            carrier["dvb_modcod"] = dvb_spec["modcod_name"]
            carrier["dvb_pilots"] = bool(dvb_spec["pilots"])
        if dvbs_spec is not None:
            carrier["dvbs_standard"] = "DVB-S"
            carrier["dvbs_code_rate"] = dvbs_spec["code_rate"]
            carrier["dvbs_bit_shift"] = int(dvbs_spec["bit_shift"])
        carriers.append(carrier)

        if i < len(gaps):
            # Espace de base + part de l'espace libre.
            left += float(gaps[i]) + float(extra[1 + i])

    return carriers


# ---------------------------------------------------------------------------
# Plancher de bruit ondulé
# ---------------------------------------------------------------------------

def design_noise_ripple(
    rng: np.random.Generator,
    band_bw: float = DEFAULT_BANDWIDTH,
) -> Dict[str, Any]:
    """Tire les paramètres du plancher de bruit ondulé.

    Le plancher comporte de 1 à 4 ondulations sinusoïdales.  L'amplitude
    totale crête-à-crête est tirée entre 0,5 et 3 dB.
    """
    n_undulations = int(rng.integers(1, 5))          # 1, 2, 3 ou 4
    cycles = rng.integers(1, 5, size=n_undulations)  # 1 à 4 ondulations
    phases = rng.uniform(0.0, 2.0 * np.pi, size=n_undulations)
    weights = rng.uniform(0.3, 1.0, size=n_undulations)
    weights /= weights.sum()
    ripple_pp_db = float(rng.uniform(0.5, 3.0))

    return {
        "n_undulations": n_undulations,
        "cycles": [int(c) for c in cycles],
        "phases_rad": [float(p) for p in phases],
        "weights": [float(w) for w in weights],
        "ripple_pp_db": ripple_pp_db,
        "bandwidth_hz": band_bw,
    }


def transponder_edge_taper(
    freqs: np.ndarray,
    band_bw: float,
    taper_hz: float = 0.20e6,
) -> np.ndarray:
    """Gabarit de bord de bande du transpondeur (transition en cosinus).

    Le gabarit vaut 1 dans la bande utile et rejoint 0 aux bords
    ±band_bw/2 sur une largeur ``taper_hz``.  Cette transition douce
    évite les rebonds spectraux d'un masque idéal.
    """
    a = np.abs(freqs)
    flat = max(0.0, band_bw / 2.0 - taper_hz)
    mask = np.zeros_like(a, dtype=np.float64)
    mask[a <= flat] = 1.0
    if taper_hz > 0.0:
        trans = (a > flat) & (a < band_bw / 2.0)
        mask[trans] = 0.5 * (
            1.0 + np.cos(np.pi * (a[trans] - flat) / taper_hz)
        )
    return mask


def noise_shape_from_ripple(
    freqs: np.ndarray,
    ripple: Dict[str, Any],
    band_bw: float = DEFAULT_BANDWIDTH,
    edge_taper_hz: float = 0.20e6,
) -> np.ndarray:
    """Construit le gabarit de PSD de bruit (sans unité) sur la grille FFT.

    Le gabarit vaut 0 hors de la bande du transpondeur et présente une
    transition douce aux bords.  Dans la bande utile, sa moyenne vaut 1,
    de sorte que la PSD moyenne vaut ``NOISE_PSD``.
    """
    in_band = np.abs(freqs) <= band_bw / 2.0
    shape = np.zeros_like(freqs, dtype=np.float64)

    if not np.any(in_band):
        return shape

    # Coordonnée normalisée 0..1 dans la bande.
    x = (freqs[in_band] + band_bw / 2.0) / band_bw

    base = np.zeros_like(x)
    for cycles, phase, weight in zip(
        ripple["cycles"], ripple["phases_rad"], ripple["weights"]
    ):
        base += weight * np.sin(2.0 * np.pi * cycles * x + phase)

    base -= base.mean()
    pp = float(base.max() - base.min())
    if pp > 0.0:
        base /= pp

    ripple_db = base * float(ripple["ripple_pp_db"])
    shape[in_band] = 10.0 ** (ripple_db / 10.0)

    # Moyenne unitaire dans la bande utile.
    mean_shape = float(shape[in_band].mean())
    if mean_shape > 0.0:
        shape[in_band] /= mean_shape

    # Transition douce aux bords du transpondeur.
    shape *= transponder_edge_taper(freqs, band_bw, edge_taper_hz)

    return shape


# ---------------------------------------------------------------------------
# Génération d'une porteuse
# ---------------------------------------------------------------------------

def generate_carrier(
    rng: np.random.Generator,
    symbol_rate: float,
    rolloff: float,
    modulation: str,
    fs: float,
    duration: float,
    phase: float = 0.0,
    sps_gen: int = GEN_SPS,
    span: int = SRRC_SPAN,
    dvb_spec: Optional[Dict[str, Any]] = None,
    dvbs_spec: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, float]:
    """Génère une porteuse complexe à bande de base, échantillonnée à ``fs``.

    Pour OQPSK, la voie Q est retardée d'un demi-symbole après la mise en
    forme SRRC.  Retourne le signal (de longueur ``round(duration * fs)``)
    et le rythme symbole effectif après rééchantillonnage.
    """
    if symbol_rate <= 0.0:
        raise ValueError("Le rythme symbole doit être positif.")

    h = srrc_taps(sps_gen, span, rolloff)
    points = constellation_points(modulation)
    if dvb_spec is not None:
        exact = dvb_modcod_constellation(
            str(dvb_spec.get("standard", "")),
            int(dvb_spec.get("modcod", -1)),
        )
        if exact is not None:
            points = exact[0]

    # Marge de symboles pour absorber le régime transitoire du filtre.
    n_sym = int(np.ceil(duration * symbol_rate)) + 2 * span
    if dvb_spec is not None:
        # Le centrage final retire environ ``span`` symboles au début.
        # On place donc une garde de payload avant la première PLFRAME
        # pour qu'un SOF complet reste dans le signal livré.
        guard = min(2 * span, max(0, n_sym - 1))
        n_dvb = max(0, n_sym - guard)
        dvb_symbols = build_dvb_symbol_sequence(rng, n_dvb, dvb_spec)
        prefix = points[rng.integers(0, len(points), size=guard)]
        symbols = np.concatenate([prefix, dvb_symbols])
        if symbols.size < n_sym:
            symbols = np.pad(
                symbols, (0, n_sym - symbols.size), mode="wrap"
            )
    elif dvbs_spec is not None:
        # Les FIFO de l'entrelaceur sont pré-remplis de données aléatoires
        # dans ``build_dvbs_symbol_sequence`` : plus de raie DC au démarrage,
        # sans décaler le flux ni casser l'alignement RS/sync.
        dvbs_symbols = build_dvbs_symbol_sequence(rng, n_sym, dvbs_spec)
        symbols = dvbs_symbols
        if symbols.size < n_sym:
            symbols = np.pad(
                symbols, (0, n_sym - symbols.size), mode="wrap"
            )
    else:
        symbols = points[rng.integers(0, len(points), size=n_sym)]

    # Mise en forme à sps_gen échantillons/symbole.  Les voies I et Q sont
    # filtrées séparément pour pouvoir appliquer le décalage OQPSK.
    y_i = upfirdn(h, symbols.real, up=sps_gen)
    y_q = upfirdn(h, symbols.imag, up=sps_gen)

    if modulation.upper().replace("-", "") == "OQPSK":
        # OQPSK : la voie Q est retardée d'un demi-symbole.  À sps_gen=16,
        # le décalage vaut exactement 8 échantillons.
        offset = int(round(sps_gen / 2.0))
        if offset > 0:
            y_q = np.concatenate(
                (np.zeros(offset, dtype=np.float64), y_q)
            )[:y_q.size]

    y = y_i + 1j * y_q
    y = y[(len(h) - 1) // 2:]  # compensation du retard du filtre

    fs_gen = symbol_rate * sps_gen
    ratio = _fraction_ratio(fs / fs_gen)
    y = resample_poly(y, ratio.numerator, ratio.denominator)

    n_samples = int(round(duration * fs))
    if len(y) < n_samples:
        # Cas limite : complète avec des zéros (ne devrait pas arriver).
        y = np.pad(y, (0, n_samples - len(y)))
    # Prélèvement centré : avec la marge de 2*span symboles, le début de la
    # fenêtre tombe après le transitoire du FIR (≈ span/2 symboles) et la
    # fin avant sa queue de filtrage.  Tous les états du FIR ont donc été
    # stimulés sur toute la portion livrée, DVB-S compris.  Le détecteur
    # DVB-S recherche désormais l'alignement bits/octets, il n'exige plus
    # que le flux commence sur le premier symbole de la chaîne d'émission.
    start = (len(y) - n_samples) // 2
    start = max(0, min(start, max(0, len(y) - n_samples)))
    y = y[start:start + n_samples]

    # Rythme symbole effectif dans la base de temps de sortie.
    rs_eff = (fs / sps_gen) * (ratio.denominator / ratio.numerator)

    if phase:
        y = y * np.exp(1j * phase)

    return y.astype(np.complex128, copy=False), float(rs_eff)


# ---------------------------------------------------------------------------
# Bruit
# ---------------------------------------------------------------------------

def generate_noise(
    rng: np.random.Generator,
    n_samples: int,
    fs: float,
    shape: np.ndarray,
    noise_psd: float = NOISE_PSD,
) -> np.ndarray:
    """Génère un bruit gaussien complexe dont la PSD suit ``shape``.

    ``shape`` est un gabarit sans unité défini sur la grille
    ``np.fft.fftfreq(n_samples, 1/fs)``.  La PSD résultante vaut
    ``noise_psd * shape`` (puissance/Hz).
    """
    # Bruit blanc complexe circulaire, E|G|^2 = 1.
    g = (rng.standard_normal(n_samples)
         + 1j * rng.standard_normal(n_samples)) / np.sqrt(2.0)

    # PSD discrète : puissance par bin = PSD * df, avec df = fs / N.
    # Le facteur N compense la normalisation 1/N de l'IFFT.
    amplitude = np.sqrt(n_samples * noise_psd * shape * fs)
    noise = np.fft.ifft(amplitude * g)
    return noise.astype(np.complex128, copy=False)


def dvbs_duration_warnings(
    carriers: Sequence[Dict[str, Any]],
    duration: float,
) -> List[str]:
    """Avertit si des porteuses DVB-S sont trop courtes pour la détection.

    Le démarrage de l'entrelaceur convolutif DVB-S consomme environ
    ``DEINT_DELAY`` octets, soit plusieurs dizaines de milliers de symboles.
    Si la capture est trop courte, il ne reste pas assez de symboles utiles
    pour que le détecteur DVB-S trouve plusieurs paquets TS consécutifs.
    On conseille alors d'allonger la durée plutôt que de filtrer le signal.
    """
    if not any(c.get("dvbs") for c in carriers):
        return []

    from simulateur_dvbs import DEINT_DELAY

    warnings: List[str] = []
    for carrier in carriers:
        spec = carrier.get("dvbs")
        if not spec:
            continue
        try:
            rate = Fraction(str(spec.get("code_rate", "1/2")))
        except (ValueError, ZeroDivisionError):
            continue
        symbol_rate = float(carrier.get("symbol_rate_hz") or 0.0)
        if symbol_rate <= 0.0:
            continue

        n_symbols = float(duration) * symbol_rate
        startup = float(DEINT_DELAY) * 4.0 / float(rate)
        usable = n_symbols - startup
        if usable < DVBS_MIN_USEFUL_SYMBOLS:
            cid = int(carrier.get("id", -1))
            warnings.append(
                f"Porteuse DVB-S #{cid:02d} ({rate}) : "
                f"~{n_symbols:,.0f} symboles, dont ~{startup:,.0f} "
                f"consommés par le démarrage de l'entrelaceur ; "
                f"marge utile ~{usable:,.0f} < "
                f"{DVBS_MIN_USEFUL_SYMBOLS:,.0f} symboles. "
                "Augmentez --duration (0,3 s ou plus conseillé) pour "
                "fiabiliser la détection DVB-S."
            )
    return warnings


# ---------------------------------------------------------------------------
# Simulation complète
# ---------------------------------------------------------------------------

def simulate_transponder(
    duration: float = DEFAULT_DURATION,
    fs: float = DEFAULT_FS,
    band_bw: float = DEFAULT_BANDWIDTH,
    n_carriers: Optional[int] = None,
    seed: Optional[int] = None,
    modulations: Optional[Sequence[str]] = None,
    dvb_share: float = DEFAULT_DVB_SHARE,
    dvb_standards: Sequence[str] = DVB_STANDARDS,
    qpsk_mode: str = DEFAULT_QPSK_MODE,
    f0: float = DEFAULT_F0,
    iq_format: str = DEFAULT_IQ_FORMAT,
    peak_fraction: float = DEFAULT_PEAK_FRACTION,
    min_symbol_rate_kbaud: float = DEFAULT_MIN_SYMBOL_RATE_KBDAUD,
    max_symbol_rate_kbaud: float = DEFAULT_MAX_SYMBOL_RATE_KBDAUD,
    min_carriers: int = MIN_CARRIERS,
    max_carriers: int = MAX_CARRIERS,
    snr_min_db: float = DEFAULT_SNR_MIN_DB,
    snr_max_db: float = DEFAULT_SNR_MAX_DB,
    dvb_pilots: str = "auto",
) -> Tuple[np.ndarray, Dict[str, Any], np.ndarray]:
    """Simule le signal complexe du transpondeur.

    Le signal est produit en bande de base ; ``f0`` est la fréquence
    centrale RF reportée dans le descripteur d'acquisition, à destination
    des étapes d'analyse.

    ``iq_format`` vaut ``int16_le`` (entiers signés 16 bits) ou
    ``float32_le`` (flottants 32 bits), toujours entrelacés I/Q et
    little-endian.  Pour l'int16, ``peak_fraction`` fixe le pic en fraction
    de la pleine échelle : ``0.5`` laisse 6 dB de recul et évite la
    saturation.  ``min_symbol_rate_kbaud`` et ``max_symbol_rate_kbaud``
    bornent les débits symboles tirés pour les porteuses simulées.
    ``min_carriers``/``max_carriers`` bornent le nombre de porteuses tiré
    lorsque ``n_carriers`` est absent.  ``snr_min_db``/``snr_max_db``
    encadrent les plages de SNR par modulation.

    Retourne ``(signal, parametres, iq)`` où ``signal`` est le signal
    complexe en virgule flottante, ``parametres`` un dictionnaire
    sérialisable en JSON et ``iq`` le tableau brut entrelacé I/Q prêt à
    être écrit dans ``signal.bin``.
    """
    if duration <= 0.0:
        raise ValueError("La durée doit être positive.")
    fmt = normalize_format(iq_format)
    if not (0.0 < float(peak_fraction) <= 1.0):
        raise ValueError("peak_fraction doit être dans ]0, 1].")

    min_rs_hz = float(min_symbol_rate_kbaud) * 1e3
    max_rs_hz = float(max_symbol_rate_kbaud) * 1e3
    if min_rs_hz <= 0.0 or max_rs_hz <= 0.0:
        raise ValueError("Les débits symboles doivent être positifs.")
    if min_rs_hz > max_rs_hz:
        raise ValueError(
            "Le débit symbole minimal doit être inférieur ou égal au maximal."
        )
    min_bw = min_rs_hz * (1.0 + MAX_ROLLOFF_FOR_BW)
    max_bw = max_rs_hz * (1.0 + MIN_ROLLOFF_FOR_BW)
    if min_bw > max_bw:
        raise ValueError(
            "La plage de débits symboles est incompatible avec les roll-off "
            "du simulateur."
        )

    if fs < band_bw:
        raise ValueError(
            "La fréquence d'échantillonnage doit être au moins égale à la "
            "bande du transpondeur (Fs >= BW)."
        )

    qpsk_mode = str(qpsk_mode).lower()
    if qpsk_mode not in QPSK_MODES:
        raise ValueError(
            f"Mode QPSK inconnu : {qpsk_mode}. "
            f"Disponibles : {', '.join(QPSK_MODES)}."
        )
    if qpsk_mode in ("auto", "dvbs") and not dvbs_simulation_available():
        print(
            "[avertissement] Chaîne DVB-S indisponible (CommPy/reedsolo) : "
            "les porteuses QPSK DVB-S seront simulées comme du QPSK non "
            "structuré.",
            file=sys.stderr,
        )

    rng = np.random.default_rng(seed)
    t0 = time.time()

    min_carriers = int(min_carriers)
    max_carriers = int(max_carriers)
    if (
        min_carriers < ABSOLUTE_MIN_CARRIERS
        or max_carriers > ABSOLUTE_MAX_CARRIERS
        or min_carriers > max_carriers
    ):
        raise ValueError(
            "La plage du nombre de porteuses doit être comprise entre "
            f"{ABSOLUTE_MIN_CARRIERS} et {ABSOLUTE_MAX_CARRIERS}, "
            "avec min ≤ max."
        )
    if n_carriers is None:
        n_carriers = int(rng.integers(min_carriers, max_carriers + 1))
    if not (ABSOLUTE_MIN_CARRIERS <= n_carriers <= ABSOLUTE_MAX_CARRIERS):
        raise ValueError(
            f"Le nombre de porteuses doit être compris entre "
            f"{ABSOLUTE_MIN_CARRIERS} et {ABSOLUTE_MAX_CARRIERS}."
        )

    n_samples = int(round(duration * fs))
    freqs = np.fft.fftfreq(n_samples, d=1.0 / fs)

    # 1) Placement des porteuses.
    carriers = allocate_carriers(
        rng, n_carriers, band_bw=band_bw, modulations=modulations,
        dvb_share=dvb_share, dvb_standards=dvb_standards,
        qpsk_mode=qpsk_mode, min_bw=min_bw, max_bw=max_bw,
        snr_min_db=snr_min_db, snr_max_db=snr_max_db,
        dvb_pilots=dvb_pilots,
    )

    # 2) Plancher de bruit ondulé.
    edge_taper_hz = 0.20e6
    ripple = design_noise_ripple(rng, band_bw=band_bw)
    shape = noise_shape_from_ripple(
        freqs, ripple, band_bw=band_bw, edge_taper_hz=edge_taper_hz
    )

    # 3) Bruit de fond.
    x = generate_noise(rng, n_samples, fs, shape, noise_psd=NOISE_PSD)

    # 4) Porteuses.
    n_index = np.arange(n_samples, dtype=np.float64)
    for c in carriers:
        bw = float(c["bandwidth_hz"])
        fc = float(c["center_freq_hz"])
        rs = float(c["symbol_rate_hz"])
        alpha = float(c["rolloff"])

        y, rs_eff = generate_carrier(
            rng=rng,
            symbol_rate=rs,
            rolloff=alpha,
            modulation=c["modulation"],
            fs=fs,
            duration=duration,
            phase=float(c["phase_rad"]),
            dvb_spec=c.get("dvb"),
            dvbs_spec=c.get("dvbs"),
        )

        # PSD locale de bruit dans la bande occupée de la porteuse.
        band_mask = np.abs(freqs - fc) <= bw / 2.0
        local_shape = float(shape[band_mask].mean()) if np.any(band_mask) else 1.0
        noise_power_in_band = NOISE_PSD * local_shape * bw
        target_power = db_to_lin(float(c["snr_db"])) * noise_power_in_band

        measured_power = float(np.mean(np.abs(y) ** 2))
        if measured_power <= 0.0:
            raise RuntimeError("Porteuse de puissance nulle.")
        y *= np.sqrt(target_power / measured_power)

        # Translation en fréquence.
        y *= np.exp(1j * 2.0 * np.pi * fc * n_index / fs)
        x += y

        # Paramètres effectifs (le rééchantillonnage introduit une erreur
        # relative négligeable, mais on la reporte dans le JSON).
        c["symbol_rate_requested_hz"] = rs
        c["symbol_rate_hz"] = rs_eff
        c["bandwidth_requested_hz"] = bw
        c["bandwidth_hz"] = rs_eff * (1.0 + alpha)
        c["occupied_band_hz"] = [fc - c["bandwidth_hz"] / 2.0,
                                 fc + c["bandwidth_hz"] / 2.0]
        c["power_lin"] = target_power
        c["noise_power_in_band_lin"] = noise_power_in_band
        c["local_noise_shape"] = local_shape

    dvbs_warnings = dvbs_duration_warnings(carriers, duration)

    # 5) Mise à l'échelle et encodage dans le format demandé.
    peak = float(max(np.max(np.abs(x.real)), np.max(np.abs(x.imag))))
    if peak <= 0.0:
        raise RuntimeError("Signal généré nul.")

    full_scale = format_full_scale(fmt)
    peak_fraction = float(peak_fraction)
    if fmt == FORMAT_FLOAT32:
        # Fichier flottant : pic normalisé à ``peak_fraction`` ; l'échelle
        # du descripteur vaut 1 (aucune conversion à la lecture).
        target = peak_fraction / peak
        scale = 1.0
    else:
        # Fichier int16 : on vise ``peak_fraction`` de la pleine échelle,
        # ce qui laisse un recul suffisant vis-à-vis de la saturation.
        scale = peak_fraction * full_scale / peak
        target = 1.0
    iq, _ = encode_iq(x * target, fmt, scale=scale, full_scale=full_scale)

    # 6) Paramètres de simulation.
    params: Dict[str, Any] = {
        "generator": "transponder.py",
        "version": VERSION,
        "seed": seed,
        "duration_s": duration,
        "f0_hz": float(f0),
        "sample_rate_hz": fs,
        "n_samples": n_samples,
        "symbol_rate_bounds_kbaud": {
            "min": float(min_symbol_rate_kbaud),
            "max": float(max_symbol_rate_kbaud),
        },
        "carriers_bounds": {
            "min": int(min_carriers),
            "max": int(max_carriers),
        },
        "snr_bounds_db": {
            "min": float(snr_min_db),
            "max": float(snr_max_db),
        },
        "dvb_pilots": str(dvb_pilots),
        "warnings": dvbs_warnings,
        "transponder": {
            "bandwidth_hz": band_bw,
            "band_start_hz": -band_bw / 2.0,
            "band_stop_hz": band_bw / 2.0,
            "edge_taper_hz": edge_taper_hz,
            "noise_floor": {
                "noise_psd": NOISE_PSD,
                "n_undulations": ripple["n_undulations"],
                "cycles": ripple["cycles"],
                "phases_rad": ripple["phases_rad"],
                "weights": ripple["weights"],
                "ripple_pp_db": ripple["ripple_pp_db"],
            },
        },
        "n_carriers": len(carriers),
        "allowed_modulations": (
            [str(m).upper() for m in modulations]
            if modulations is not None else list(MODULATIONS)
        ),
        "dvb": {
            "share_non_qpsk": float(dvb_share),
            "standards": [str(s).upper() for s in dvb_standards],
            "qpsk_mode": str(qpsk_mode),
            "qpsk_probabilities": dict(QPSK_PROBABILITIES),
            "n_carriers_dvb": sum(
                1 for c in carriers if c.get("dvb") is not None
            ),
            "n_carriers_dvbs": sum(
                1 for c in carriers if c.get("dvbs") is not None
            ),
            "warnings": dvbs_warnings,
        },
        "min_snr_db_by_modulation": dict(MIN_SNR_DB_BY_MODULATION),
        "max_snr_db_by_modulation": {
            m: float(v + SNR_SPAN_DB)
            for m, v in MIN_SNR_DB_BY_MODULATION.items()
        },
        "snr_span_db": float(SNR_SPAN_DB),
        "max_snr_db": float(MAX_SNR_DB),
        "carriers": carriers,
        "output": {
            "file": "signal.bin",
            "format": fmt,
            "interleaved_iq": True,
            "n_samples": n_samples,
            "n_bytes": int(iq.nbytes),
            "scale": scale,
            "full_scale": full_scale,
            "peak_abs": peak,
            "peak_fraction": peak_fraction,
        },
        "generation": {
            "gen_sps": GEN_SPS,
            "srrc_span_symbols": SRRC_SPAN,
            "elapsed_s": float(time.time() - t0),
        },
    }

    for warning in dvbs_warnings:
        print(f"[avertissement] {warning}", file=sys.stderr)

    return x, params, iq


# ---------------------------------------------------------------------------
# Écriture des fichiers
# ---------------------------------------------------------------------------

def _ensure_parent(path: str) -> None:
    """Crée le répertoire parent d'un fichier de sortie si nécessaire."""
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)


def save_iq(path: str, iq: np.ndarray) -> None:
    """Écrit un tableau I/Q entrelacé déjà encodé (int16 ou float32)."""
    _ensure_parent(path)
    iq.tofile(path)


def save_json(path: str, params: Dict[str, Any]) -> None:
    """Écrit les paramètres de simulation au format JSON."""
    _ensure_parent(path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(params, f, indent=2, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Affichage du spectre
# ---------------------------------------------------------------------------

def plot_averaged_spectrum(
    x: np.ndarray,
    fs: float,
    params: Dict[str, Any],
    output_png: str = "spectrum.png",
    nperseg: int = 8192,
    show: bool = True,
) -> None:
    """Calcule et affiche le spectre moyenné (Welch) du signal."""
    import matplotlib
    if not show or not os.environ.get("DISPLAY"):
        # Pas d'affichage interactif : on force un backend non graphique.
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    nper = max(16, min(nperseg, len(x)))
    f, pxx = welch(
        x,
        fs=fs,
        window="hann",
        nperseg=nper,
        noverlap=nper // 2,
        detrend=False,
        return_onesided=False,
        scaling="density",
    )
    order = np.argsort(f)
    f = f[order]
    pxx = pxx[order]
    pdb = 10.0 * np.log10(pxx + EPS)

    fig, ax = plt.subplots(figsize=(13, 6.5))
    ax.plot(f / 1e6, pdb, color="C0", linewidth=0.8,
            label="Spectre moyenné (Welch)")

    band_bw_mhz = params["transponder"]["bandwidth_hz"] / 1e6
    band = band_bw_mhz / 2.0
    ax.axvspan(-band, band, color="orange", alpha=0.06,
               label=f"Bande transpondeur ({band_bw_mhz:.0f} MHz)")

    # Les centres des porteuses ne sont pas tracés comme des traits
    # verticaux pleine hauteur : ils seraient confondus avec des raies
    # spectrales.  Le spectre de synthèse et la GUI les repèrent avec un
    # petit trait en haut de bande.

    # Échelle verticale lisible : on encadre la dynamique dans la bande
    # du transpondeur, les fuites hors bande étant volontairement coupées.
    in_band = np.abs(f) <= params["transponder"]["bandwidth_hz"] / 2.0
    pdb_band = pdb[in_band] if np.any(in_band) else pdb
    lo = float(np.percentile(pdb_band, 2.0)) - 6.0
    hi = float(np.percentile(pdb_band, 99.9)) + 8.0
    ax.set_ylim(lo, hi)

    ax.set_xlim(-fs / 2e6, fs / 2e6)
    ax.set_xlabel("Fréquence (MHz)")
    ax.set_ylabel("Densité spectrale de puissance (dB/Hz)")
    ax.set_title(
        f"Spectre moyenné du transpondeur simulé — "
        f"{params['n_carriers']} porteuses, "
        f"{params['duration_s'] * 1e3:.1f} ms"
    )
    ax.grid(True, which="both", alpha=0.25)
    fig.tight_layout()

    _ensure_parent(output_png)
    fig.savefig(output_png, dpi=150)
    print(f"[spectre] Figure sauvegardée dans {output_png}")
    if show:
        try:
            plt.show()
        except Exception as exc:  # environnement graphique indisponible
            print(f"[spectre] Affichage interactif indisponible : {exc}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Affichage récapitulatif
# ---------------------------------------------------------------------------

def print_summary(params: Dict[str, Any]) -> None:
    """Affiche un tableau récapitulatif des porteuses."""
    print()
    print("Transpondeur simulé")
    print("-------------------")
    print(f"  Durée            : {params['duration_s'] * 1e3:.3f} ms")
    print(f"  F0 (centre RF)   : {params.get('f0_hz', 0.0) / 1e6:.3f} MHz")
    print(f"  Fs               : {params['sample_rate_hz'] / 1e6:.3f} MHz")
    print(f"  Bande            : "
          f"{params['transponder']['bandwidth_hz'] / 1e6:.3f} MHz")
    bounds = params.get("symbol_rate_bounds_kbaud", {})
    if bounds:
        print(
            f"  Débits symboles  : {bounds.get('min', 0.0):.1f} – "
            f"{bounds.get('max', 0.0):.1f} kBd"
        )
    carrier_bounds = params.get("carriers_bounds", {})
    if carrier_bounds:
        print(
            f"  Porteuses (tirage): {carrier_bounds.get('min', 0)} – "
            f"{carrier_bounds.get('max', 0)}"
        )
    snr_bounds = params.get("snr_bounds_db", {})
    if snr_bounds:
        print(
            f"  SNR (bornes)     : {snr_bounds.get('min', 0.0):.1f} – "
            f"{snr_bounds.get('max', 0.0):.1f} dB"
        )
    print(f"  Format I/Q       : {params.get('output', {}).get('format', '?')}")
    print(f"  Échantillons     : {params['n_samples']}")
    print(f"  Nombre de porteuses : {params['n_carriers']}")
    print(f"  Ondulations bruit: "
          f"{params['transponder']['noise_floor']['n_undulations']} "
          f"({params['transponder']['noise_floor']['ripple_pp_db']:.2f} dB "
          f"crête-à-crête)")
    print()
    header = (f"{'#':>2}  {'Fc (MHz)':>10}  {'B (MHz)':>8}  "
              f"{'Rs (kBd)':>9}  {'rolloff':>7}  {'mod.':>7}  "
              f"{'SNR (dB)':>8}  {'DVB':>18}")
    print(header)
    print("-" * len(header))
    for c in params["carriers"]:
        dvb = c.get("dvb")
        dvbs = c.get("dvbs")
        dvb_text = ""
        if dvb:
            dvb_text = (
                f"DVB-{dvb['standard']} {dvb['modcod_name']}"
                f" P={dvb['pilots']}"
            )
        elif dvbs:
            dvb_text = f"DVB-S QPSK {dvbs['code_rate']}"
        print(f"{c['id']:>2}  {c['center_freq_hz'] / 1e6:>10.4f}  "
              f"{c['bandwidth_hz'] / 1e6:>8.4f}  "
              f"{c['symbol_rate_hz'] / 1e3:>9.3f}  "
              f"{c['rolloff']:>7.2f}  {c['modulation']:>7}  "
              f"{c['snr_db']:>8.2f}  {dvb_text:>18}")
    print()


# ---------------------------------------------------------------------------
# Point d'entrée
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Simulation d'un transpondeur satellite multi-porteuses."
    )
    parser.add_argument(
        "--duration", type=float, default=DEFAULT_DURATION,
        help=f"Durée du signal en secondes (défaut : {DEFAULT_DURATION})."
    )
    parser.add_argument(
        "--f0", type=float, default=DEFAULT_F0,
        help=(
            "Fréquence centrale RF de l'acquisition en Hz "
            f"(défaut : {DEFAULT_F0:.0f}, signal en bande de base)."
        )
    )
    parser.add_argument(
        "--fs", type=float, default=DEFAULT_FS,
        help=f"Fréquence d'échantillonnage en Hz (défaut : {DEFAULT_FS:.0f})."
    )
    parser.add_argument(
        "--format", dest="iq_format", default=DEFAULT_IQ_FORMAT,
        choices=(FORMAT_INT16, FORMAT_FLOAT32),
        help=(
            "Format du fichier I/Q : int16_le (entiers signés 16 bits) ou "
            f"float32_le (flottants 32 bits), little-endian "
            f"(défaut : {DEFAULT_IQ_FORMAT})."
        )
    )
    parser.add_argument(
        "--peak-fraction", type=float, default=DEFAULT_PEAK_FRACTION,
        help=(
            "Fraction de la pleine échelle visée pour le pic du signal "
            f"(défaut : {DEFAULT_PEAK_FRACTION:g}, soit 6 dB de recul). "
            "S'applique surtout à int16_le ; float32_le est normalisé à "
            "cette même fraction."
        )
    )
    parser.add_argument(
        "--bandwidth", type=float, default=DEFAULT_BANDWIDTH,
        help=f"Bande du transpondeur en Hz (défaut : {DEFAULT_BANDWIDTH:.0f})."
    )
    parser.add_argument(
        "--min-symbol-rate-kbaud", type=float,
        default=DEFAULT_MIN_SYMBOL_RATE_KBDAUD,
        help=(
            "Débit symbole minimal des porteuses en kBd "
            f"(défaut : {DEFAULT_MIN_SYMBOL_RATE_KBDAUD:.1f})."
        )
    )
    parser.add_argument(
        "--max-symbol-rate-kbaud", type=float,
        default=DEFAULT_MAX_SYMBOL_RATE_KBDAUD,
        help=(
            "Débit symbole maximal des porteuses en kBd "
            f"(défaut : {DEFAULT_MAX_SYMBOL_RATE_KBDAUD:.1f})."
        )
    )
    parser.add_argument(
        "--carriers", type=int, default=None,
        help=(
            f"Nombre exact de porteuses ({ABSOLUTE_MIN_CARRIERS} à "
            f"{ABSOLUTE_MAX_CARRIERS}, défaut : aléatoire entre "
            "--carriers-min et --carriers-max)."
        )
    )
    parser.add_argument(
        "--carriers-min", type=int, default=MIN_CARRIERS,
        help=(
            "Nombre minimal de porteuses tiré lorsque --carriers est "
            f"absent (défaut : {MIN_CARRIERS})."
        )
    )
    parser.add_argument(
        "--carriers-max", type=int, default=MAX_CARRIERS,
        help=(
            "Nombre maximal de porteuses tiré lorsque --carriers est "
            f"absent (défaut : {MAX_CARRIERS})."
        )
    )
    parser.add_argument(
        "--snr-min-db", type=float, default=DEFAULT_SNR_MIN_DB,
        help=(
            "Borne inférieure globale de SNR en dB "
            f"(défaut : {DEFAULT_SNR_MIN_DB:g})."
        )
    )
    parser.add_argument(
        "--snr-max-db", type=float, default=DEFAULT_SNR_MAX_DB,
        help=(
            "Borne supérieure globale de SNR en dB "
            f"(défaut : {DEFAULT_SNR_MAX_DB:g})."
        )
    )
    parser.add_argument(
        "--modulations", type=str, default=None,
        help=(
            "Liste de modulations séparées par des virgules, parmi "
            f"{', '.join(MODULATIONS)} (défaut : toutes)."
        )
    )
    parser.add_argument(
        "--seed", type=int, default=1973,
        help="Graine du générateur aléatoire (défaut : 1973)."
    )
    parser.add_argument(
        "--dvb-share", type=float, default=DEFAULT_DVB_SHARE,
        help=(
            "Fraction des porteuses NON QPSK portant un MODCOD "
            f"DVB-S2/S2X (défaut : {DEFAULT_DVB_SHARE:g}). "
            "Les QPSK suivent --qpsk-mode."
        )
    )
    parser.add_argument(
        "--dvb-standards", type=str, default="S2,S2X",
        help=(
            "Normes DVB-S2/S2X simulées, séparées par des virgules "
            "(S2, S2X ; défaut : S2,S2X)."
        )
    )
    parser.add_argument(
        "--dvb-pilots", type=str, default="auto", choices=("auto", "0", "1"),
        help=(
            "Pilotes DVB-S2/S2X : 'auto' (tirage aléatoire, défaut), "
            "'0' (aucun) ou '1' (toujours). Dans le simulateur, les "
            "symboles de pilote sont aléatoires comme le payload : seuls "
            "le SOF, le PLS, la modulation de payload et la longueur de "
            "trame sont représentatifs."
        )
    )
    parser.add_argument(
        "--qpsk-mode", type=str, default=DEFAULT_QPSK_MODE,
        choices=QPSK_MODES,
        help=(
            "Répartition des porteuses QPSK : auto = 1/2 DVB-S, "
            "1/4 DVB-S2/S2X, 1/4 QPSK non structuré (défaut) ; "
            "dvbs, dvbs2 ou plain forcent une classe."
        )
    )
    parser.add_argument(
        "--output", type=str, default="signal.bin",
        help="Fichier de sortie I/Q (défaut : signal.bin)."
    )
    parser.add_argument(
        "--json", type=str, default="signal_params.json",
        help="Fichier JSON des paramètres (défaut : signal_params.json)."
    )
    parser.add_argument(
        "--descriptor", type=str, default=DEFAULT_DESCRIPTOR,
        help=(
            "Descripteur d'acquisition JSON, avec F0 et Fs "
            f"(défaut : {DEFAULT_DESCRIPTOR})."
        )
    )
    parser.add_argument(
        "--spectrum", type=str, default="spectrum.png",
        help="Fichier PNG du spectre (défaut : spectrum.png)."
    )
    parser.add_argument(
        "--nperseg", type=int, default=8192,
        help="Longueur de segment pour le spectre moyenné (défaut : 8192)."
    )
    parser.add_argument(
        "--no-show", action="store_true",
        help="Ne pas ouvrir de fenêtre d'affichage du spectre."
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)

    modulations = None
    if args.modulations:
        modulations = [
            m.strip().upper().replace("-", "")
            for m in args.modulations.split(",")
            if m.strip()
        ]
        if not modulations:
            print("[erreur] --modulations ne contient aucune modulation.",
                  file=sys.stderr)
            return 1

    dvb_standards = [
        s.strip().upper().replace("DVB-", "")
        for s in args.dvb_standards.split(",")
        if s.strip()
    ]
    unknown_standards = [s for s in dvb_standards if s not in DVB_STANDARDS]
    if unknown_standards or not dvb_standards:
        print(
            "[erreur] --dvb-standards doit contenir S2 et/ou S2X.",
            file=sys.stderr,
        )
        return 1
    if not (0.0 <= args.dvb_share <= 1.0):
        print("[erreur] --dvb-share doit être dans [0, 1].", file=sys.stderr)
        return 1
    if not (0.0 < args.peak_fraction <= 1.0):
        print("[erreur] --peak-fraction doit être dans ]0, 1].", file=sys.stderr)
        return 1
    if args.carriers is not None and not (
        ABSOLUTE_MIN_CARRIERS <= args.carriers <= ABSOLUTE_MAX_CARRIERS
    ):
        print(
            f"[erreur] --carriers doit être compris entre "
            f"{ABSOLUTE_MIN_CARRIERS} et {ABSOLUTE_MAX_CARRIERS}.",
            file=sys.stderr,
        )
        return 1
    if not (
        ABSOLUTE_MIN_CARRIERS
        <= args.carriers_min
        <= args.carriers_max
        <= ABSOLUTE_MAX_CARRIERS
    ):
        print(
            "[erreur] --carriers-min/--carriers-max doivent vérifier "
            f"{ABSOLUTE_MIN_CARRIERS} ≤ min ≤ max ≤ "
            f"{ABSOLUTE_MAX_CARRIERS}.",
            file=sys.stderr,
        )
        return 1
    if args.snr_max_db < args.snr_min_db:
        print(
            "[erreur] --snr-min-db doit être inférieur ou égal à "
            "--snr-max-db.",
            file=sys.stderr,
        )
        return 1

    print("[1/3] Simulation du transpondeur...")
    try:
        x, params, iq = simulate_transponder(
            duration=args.duration,
            fs=args.fs,
            band_bw=args.bandwidth,
            n_carriers=args.carriers,
            seed=args.seed,
            modulations=modulations,
            dvb_share=args.dvb_share,
            dvb_standards=dvb_standards,
            qpsk_mode=args.qpsk_mode,
            f0=args.f0,
            iq_format=args.iq_format,
            peak_fraction=args.peak_fraction,
            min_symbol_rate_kbaud=args.min_symbol_rate_kbaud,
            max_symbol_rate_kbaud=args.max_symbol_rate_kbaud,
            min_carriers=args.carriers_min,
            max_carriers=args.carriers_max,
            snr_min_db=args.snr_min_db,
            snr_max_db=args.snr_max_db,
            dvb_pilots=args.dvb_pilots,
        )
    except (ValueError, RuntimeError) as exc:
        print(f"[erreur] {exc}", file=sys.stderr)
        return 1

    print(f"[2/3] Écriture de {args.output}, {args.json} et {args.descriptor}...")
    save_iq(args.output, iq)
    params["output"]["file"] = args.output
    save_json(args.json, params)

    # Descripteur d'acquisition minimal : il ne dépend pas du simulateur et
    # pourra être fourni tel quel pour un enregistrement issu d'un USRP.
    descriptor = build_descriptor(
        f0_hz=args.f0,
        sample_rate_hz=args.fs,
        signal_file=args.output,
        format=params["output"]["format"],
        n_samples=params["n_samples"],
        scale=params["output"]["scale"],
        full_scale=params["output"]["full_scale"],
        bandwidth_hz=args.bandwidth,
        source="simulation",
    )
    save_descriptor(args.descriptor, descriptor)

    print("[3/3] Calcul du spectre moyenné...")
    plot_averaged_spectrum(
        x, args.fs, params,
        output_png=args.spectrum,
        nperseg=args.nperseg,
        show=not args.no_show,
    )

    print_summary(params)
    print(
        f"Fichiers générés : {args.output}, {args.json}, "
        f"{args.descriptor}, {args.spectrum}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
