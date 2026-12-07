#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
acquisition.py
==============

Descripteur d'acquisition I/Q.

Le fichier ``acquisition.json`` décrit les conditions dans lesquelles un
enregistrement I/Q a été réalisé, indépendamment du simulateur :

  * ``f0_hz``           : fréquence centrale RF de l'acquisition ;
  * ``sample_rate_hz``  : fréquence d'échantillonnage ``Fs``.

Pour le simulateur, le signal est produit en bande de base (``f0_hz = 0``)
et échantillonné à ``Fs = 40 Msps``.  Pour un numériseur RF réel (USRP,
par exemple), ``f0_hz`` est la fréquence d'accord du récepteur et ``Fs`` la
cadence d'échantillonnage effective.

Le module sert de point d'entrée commun aux étapes d'analyse : les scripts
``detect.py``, ``channelize.py`` et ``summarize.py`` peuvent lire
indifféremment un descripteur d'acquisition ou l'ancien
``signal_params.json`` de simulation.  Le descripteur est volontairement
minimal ; les champs optionnels (format, échelle int16, bande d'analyse)
permettent de traiter aussi bien les signaux simulés que les acquisitions
réelles.

Deux formats de fichier I/Q sont pris en charge, tous deux **entrelacés
I/Q** et **little-endian** :

  * ``int16_le``   : entiers signés 16 bits (``I0, Q0, I1, Q1, ...``) ;
  * ``float32_le`` : flottants 32 bits (``I0, Q0, I1, Q1, ...``), c'est-à-dire
    un tableau ``complex64`` sans en-tête.

Le module fournit aussi les primitives de lecture/écriture associées, afin
que toutes les étapes partagent la même interprétation du descripteur.

Exemple
-------
    from acquisition import build_descriptor, save_descriptor
    desc = build_descriptor(
        f0_hz=0.0, sample_rate_hz=40e6,
        signal_file="signal.bin", format="int16_le",
    )
    save_descriptor("acquisition.json", desc)

    from acquisition import load_acquisition, read_iq_file
    params = load_acquisition("acquisition.json")
    fs = params["sample_rate_hz"]
    x = read_iq_file("signal.bin", params["output"]["format"],
                     scale=params["output"]["scale"])
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------

DEFAULT_DESCRIPTOR = "acquisition.json"
DEFAULT_SIGNAL_FILE = "signal.bin"

FORMAT_INT16 = "int16_le"
FORMAT_FLOAT32 = "float32_le"
DEFAULT_FORMAT = FORMAT_INT16

DEFAULT_FULL_SCALE = 32767.0
FLOAT_FULL_SCALE = 1.0

DESCRIPTOR_KIND = "acquisition"
DESCRIPTOR_VERSION = "1.0"

# Alias acceptés pour rester compatible avec les métadonnées de numériseurs
# et avec les descripteurs produits par les versions précédentes.
_FORMAT_ALIASES = {
    "int16": FORMAT_INT16,
    "int16_le": FORMAT_INT16,
    "int16le": FORMAT_INT16,
    "int16_le_interleaved_iq": FORMAT_INT16,
    "i16": FORMAT_INT16,
    "s16": FORMAT_INT16,
    "ci16": FORMAT_INT16,
    "short": FORMAT_INT16,
    "float32": FORMAT_FLOAT32,
    "float32_le": FORMAT_FLOAT32,
    "float32le": FORMAT_FLOAT32,
    "float32_le_interleaved_iq": FORMAT_FLOAT32,
    "float": FORMAT_FLOAT32,
    "f32": FORMAT_FLOAT32,
    "complex64": FORMAT_FLOAT32,
    "complex64_le": FORMAT_FLOAT32,
    "c8": FORMAT_FLOAT32,
    "cf32": FORMAT_FLOAT32,
}


# ---------------------------------------------------------------------------
# Formats I/Q
# ---------------------------------------------------------------------------

def normalize_format(format: Optional[str]) -> str:
    """Retourne le nom canonique du format I/Q.

    Les deux valeurs canoniques sont ``int16_le`` et ``float32_le``.  Les
    alias usuels (``int16_le_interleaved_iq``, ``complex64``, ``f32``, ...)
    sont acceptés.
    """
    if format is None or str(format).strip() == "":
        return DEFAULT_FORMAT

    key = str(format).strip().lower().replace("-", "_")
    if key in _FORMAT_ALIASES:
        return _FORMAT_ALIASES[key]

    # Tolérance sur les variantes suffixées (ex. "int16_le_iq").
    if key.startswith(("int16", "i16", "s16")):
        return FORMAT_INT16
    if key.startswith(("float32", "complex64", "f32", "cf32")):
        return FORMAT_FLOAT32

    raise ValueError(
        f"Format I/Q non pris en charge : {format!r} "
        f"(attendu : {FORMAT_INT16} ou {FORMAT_FLOAT32})."
    )


def is_float_format(format: Optional[str]) -> bool:
    """Indique si le format I/Q est en virgule flottante 32 bits."""
    return normalize_format(format) == FORMAT_FLOAT32


def iq_dtype(format: Optional[str]) -> np.dtype:
    """Retourne le dtype NumPy little-endian d'un format I/Q."""
    if is_float_format(format):
        return np.dtype("<f4")
    return np.dtype("<i2")


def encode_iq(
    x: np.ndarray,
    format: Optional[str] = None,
    *,
    scale: Optional[float] = None,
    full_scale: Optional[float] = None,
) -> Tuple[np.ndarray, float]:
    """Encode un signal complexe en tableau entrelacé I/Q.

    Pour ``int16_le``, ``scale`` est le facteur appliqué avant arrondi et
    saturation ; pour ``float32_le``, le signal est écrit tel quel et le
    facteur retourné vaut ``1.0``.

    Retourne ``(raw, effective_scale)``.
    """
    fmt = normalize_format(format)
    x = np.asarray(x)

    if fmt == FORMAT_FLOAT32:
        raw = np.empty(2 * x.size, dtype="<f4")
        raw[0::2] = x.real
        raw[1::2] = x.imag
        return raw, 1.0

    factor = float(scale) if scale is not None else float(
        full_scale if full_scale is not None else DEFAULT_FULL_SCALE
    )
    if not np.isfinite(factor) or factor <= 0.0:
        raise ValueError("Facteur d'échelle int16 invalide.")

    re = np.clip(np.rint(x.real * factor), -32768.0, 32767.0)
    im = np.clip(np.rint(x.imag * factor), -32768.0, 32767.0)
    raw = np.empty(2 * x.size, dtype="<i2")
    raw[0::2] = re.astype("<i2")
    raw[1::2] = im.astype("<i2")
    return raw, factor


def write_iq_file(
    path: str,
    x: np.ndarray,
    format: Optional[str] = None,
    *,
    scale: Optional[float] = None,
    full_scale: Optional[float] = None,
) -> float:
    """Écrit un signal complexe dans un fichier I/Q entrelacé.

    Retourne le facteur d'échelle effectif (``1.0`` pour ``float32_le``).
    """
    raw, effective_scale = encode_iq(
        x, format, scale=scale, full_scale=full_scale
    )
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    raw.tofile(path)
    return effective_scale


def read_iq_file(
    path: str,
    format: Optional[str] = None,
    *,
    scale: Optional[float] = None,
    full_scale: Optional[float] = None,
) -> np.ndarray:
    """Lit un fichier I/Q entrelacé et retourne un signal complexe.

    Le signal retourné est en ``complex128`` et normalisé : les codes
    ``int16`` sont divisés par ``scale`` ; les flottants sont divisés par
    ``scale`` (``1.0`` par défaut).
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Fichier I/Q introuvable : {path}")

    fmt = normalize_format(format)
    raw = np.fromfile(path, dtype=iq_dtype(fmt))
    if raw.size == 0:
        raise ValueError(f"Fichier I/Q vide : {path}")
    if raw.size % 2 != 0:
        raise ValueError(
            f"Nombre impair de valeurs dans {path} ; les échantillons I/Q "
            "doivent être entrelacés par paires."
        )

    if fmt == FORMAT_FLOAT32:
        factor = 1.0 if scale is None else float(scale)
        if not np.isfinite(factor) or factor <= 0.0:
            factor = 1.0
    else:
        factor = float(
            scale if scale is not None
            else (full_scale if full_scale is not None else DEFAULT_FULL_SCALE)
        )
        if not np.isfinite(factor) or factor <= 0.0:
            raise ValueError("Facteur d'échelle int16 invalide.")

    x = (
        raw[0::2].astype(np.float64)
        + 1j * raw[1::2].astype(np.float64)
    ) / factor
    return x.astype(np.complex128, copy=False)


def enforce_declared_samples(
    x: np.ndarray,
    n_samples: Optional[int],
    *,
    source: str = "fichier I/Q",
) -> Tuple[np.ndarray, Optional[str]]:
    """Limite ``x`` au nombre d'échantillons déclaré dans le descripteur.

    ``n_samples`` décrit la durée exacte de la capture : c'est lui qui fait
    foi pour l'analyse.  Si le fichier contient davantage d'échantillons
    (padding, en-tête, captures concaténées, fichier non tronqué), seuls les
    ``n_samples`` premiers sont analysés.  Si le fichier en contient moins,
    une erreur est levée : l'analyse porterait sinon silencieusement sur
    moins de données que déclaré.

    Retourne ``(x_limite, message)``.  ``message`` vaut ``None`` quand rien
    n'a été tronqué ; il est destiné à être affiché par l'appelant.
    """
    if n_samples is None:
        return x, None

    try:
        n_expected = int(n_samples)
    except (TypeError, ValueError):
        raise ValueError(
            f"n_samples invalide dans le descripteur : {n_samples!r}."
        ) from None
    if n_expected <= 0:
        raise ValueError(
            f"n_samples doit être positif (valeur reçue : {n_expected})."
        )

    n_file = int(x.size)
    if n_file < n_expected:
        raise ValueError(
            f"{source} : {n_file} échantillons seulement, alors que le "
            f"descripteur en déclare {n_expected}. Fichier tronqué ou "
            "n_samples incohérent."
        )
    if n_file > n_expected:
        return x[:n_expected], (
            f"{source} : {n_file} échantillons dans le fichier, "
            f"{n_expected} déclarés ; analyse limitée aux {n_expected} "
            "premiers."
        )
    return x, None


def format_full_scale(format: Optional[str]) -> float:
    """Pleine échelle par défaut associée à un format I/Q."""
    return FLOAT_FULL_SCALE if is_float_format(format) else DEFAULT_FULL_SCALE


# ---------------------------------------------------------------------------
# Construction et écriture
# ---------------------------------------------------------------------------

def build_descriptor(
    f0_hz: float,
    sample_rate_hz: float,
    *,
    signal_file: str = DEFAULT_SIGNAL_FILE,
    format: str = DEFAULT_FORMAT,
    n_samples: Optional[int] = None,
    scale: Optional[float] = None,
    full_scale: Optional[float] = None,
    bandwidth_hz: Optional[float] = None,
    source: str = "simulation",
) -> Dict[str, Any]:
    """Construit un descripteur d'acquisition sérialisable en JSON.

    ``signal_file`` est le nom du fichier I/Q (obligatoire dans le
    descripteur).  ``format`` vaut ``int16_le`` ou ``float32_le``.
    ``bandwidth_hz`` est la bande d'analyse utile ; à défaut, on considère
    que toute la bande de Nyquist est exploitable (``bandwidth_hz = Fs``),
    ce qui est le comportement attendu pour une acquisition réelle.
    """
    f0 = float(f0_hz)
    fs = float(sample_rate_hz)
    if fs <= 0.0:
        raise ValueError("La fréquence d'échantillonnage Fs doit être positive.")

    fmt = normalize_format(format)

    bw = float(bandwidth_hz) if bandwidth_hz is not None else fs
    if bw <= 0.0:
        raise ValueError("La bande d'analyse doit être positive.")
    if bw > fs:
        raise ValueError(
            f"Bande d'analyse ({bw/1e6:.3f} MHz) supérieure à Fs "
            f"({fs/1e6:.3f} MHz)."
        )

    full = float(
        full_scale if full_scale is not None else format_full_scale(fmt)
    )
    if full <= 0.0:
        raise ValueError("La pleine échelle doit être positive.")

    if scale is not None:
        effective_scale = float(scale)
    elif fmt == FORMAT_FLOAT32:
        effective_scale = FLOAT_FULL_SCALE
    else:
        effective_scale = full
    if effective_scale <= 0.0:
        raise ValueError("Le facteur d'échelle doit être positif.")

    descriptor: Dict[str, Any] = {
        "descriptor": DESCRIPTOR_KIND,
        "version": DESCRIPTOR_VERSION,
        "f0_hz": f0,
        "sample_rate_hz": fs,
        "format": fmt,
        "signal_file": str(signal_file or DEFAULT_SIGNAL_FILE),
        "bandwidth_hz": bw,
        "source": str(source),
        "scale": effective_scale,
        "full_scale": full,
    }
    if n_samples is not None:
        descriptor["n_samples"] = int(n_samples)
    return descriptor


def save_descriptor(path: str, descriptor: Dict[str, Any]) -> None:
    """Écrit un descripteur d'acquisition au format JSON."""
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(descriptor, fh, indent=2, ensure_ascii=False)
        fh.write("\n")


# ---------------------------------------------------------------------------
# Lecture et normalisation
# ---------------------------------------------------------------------------

def _first_float(
    data: Dict[str, Any],
    keys: tuple,
    default: Optional[float] = None,
) -> Optional[float]:
    """Retourne le premier champ numérique trouvé parmi ``keys``."""
    for key in keys:
        if key not in data or data[key] is None:
            continue
        try:
            return float(data[key])
        except (TypeError, ValueError):
            continue
    return default


def is_descriptor(data: Dict[str, Any]) -> bool:
    """Indique si ``data`` ressemble à un descripteur d'acquisition.

    Un fichier ``signal_params.json`` de simulation contient un bloc
    ``transponder`` ; il n'est donc pas considéré comme un descripteur,
    même s'il expose aussi ``sample_rate_hz``.
    """
    if not isinstance(data, dict):
        return False
    if "transponder" in data:
        return False
    if str(data.get("descriptor", "")).lower() == DESCRIPTOR_KIND:
        return True
    return any(
        key in data
        for key in (
            "f0_hz", "center_frequency_hz", "center_freq_hz", "f0",
            "sample_rate_hz", "fs_hz", "sample_rate", "fs",
        )
    )


def normalize_descriptor(data: Dict[str, Any]) -> Dict[str, Any]:
    """Normalise les noms de champs d'un descripteur.

    Plusieurs conventions sont acceptées pour faciliter l'import de
    métadonnées issues d'un numériseur RF :

      * ``f0_hz``, ``center_frequency_hz``, ``center_freq_hz`` ou ``f0`` ;
      * ``sample_rate_hz``, ``fs_hz``, ``sample_rate`` ou ``fs``.

    Retourne un dictionnaire avec les clés canoniques ``f0_hz``,
    ``sample_rate_hz``, ``bandwidth_hz``, ``format``, ``signal_file``,
    ``scale`` et ``full_scale``.
    """
    if not isinstance(data, dict):
        raise ValueError("Descripteur d'acquisition invalide.")

    f0 = _first_float(
        data, ("f0_hz", "center_frequency_hz", "center_freq_hz", "f0"), 0.0
    )
    fs = _first_float(
        data, ("sample_rate_hz", "fs_hz", "sample_rate", "fs"), None
    )
    if fs is None or fs <= 0.0:
        raise ValueError(
            "sample_rate_hz (ou fs_hz) absent ou invalide dans le descripteur."
        )

    bandwidth = _first_float(
        data,
        ("bandwidth_hz", "analysis_bandwidth_hz", "transponder_bandwidth_hz"),
        None,
    )
    if bandwidth is None:
        bandwidth = fs
    if bandwidth <= 0.0 or bandwidth > fs:
        raise ValueError(
            f"Bande d'analyse invalide ({bandwidth}) pour Fs={fs}."
        )

    fmt = normalize_format(
        data.get("format")
        or data.get("iq_format")
        or data.get("sample_format")
    )

    full_scale = _first_float(
        data,
        ("full_scale", "int16_full_scale", "peak_full_scale"),
        format_full_scale(fmt),
    )
    if full_scale is None or full_scale <= 0.0:
        full_scale = format_full_scale(fmt)

    scale = _first_float(data, ("scale", "int16_scale", "iq_scale"), None)
    if scale is None or scale <= 0.0:
        scale = FLOAT_FULL_SCALE if fmt == FORMAT_FLOAT32 else full_scale

    signal_file = (
        data.get("signal_file")
        or data.get("iq_file")
        or data.get("file")
        or DEFAULT_SIGNAL_FILE
    )

    n_samples = data.get("n_samples")
    if n_samples is not None:
        try:
            n_samples = int(n_samples)
        except (TypeError, ValueError):
            n_samples = None

    return {
        "f0_hz": float(f0),
        "sample_rate_hz": float(fs),
        "bandwidth_hz": float(bandwidth),
        "scale": float(scale),
        "full_scale": float(full_scale),
        "n_samples": n_samples,
        "format": fmt,
        "signal_file": str(signal_file),
        "source": str(data.get("source", "acquisition")),
    }


def descriptor_to_params(
    descriptor: Dict[str, Any],
    *,
    path: Optional[str] = None,
) -> Dict[str, Any]:
    """Convertit un descripteur normalisé en dictionnaire type ``params``.

    Le reste de la chaîne (détection, canalisation, synthèse) attend une
    structure proche de ``signal_params.json``.  On expose donc les mêmes
    clés, avec ``f0_hz`` en plus.
    """
    norm = normalize_descriptor(descriptor)
    params: Dict[str, Any] = {
        "generator": "acquisition",
        "f0_hz": norm["f0_hz"],
        "sample_rate_hz": norm["sample_rate_hz"],
        "n_samples": norm["n_samples"],
        "format": norm["format"],
        "signal_file": norm["signal_file"],
        "transponder": {"bandwidth_hz": norm["bandwidth_hz"]},
        "output": {
            "file": norm["signal_file"],
            "format": norm["format"],
            "scale": norm["scale"],
            "full_scale": norm["full_scale"],
        },
        "acquisition": {
            "descriptor_file": os.path.basename(path) if path else None,
            "source": norm["source"],
        },
    }
    return params


def load_acquisition(path: str) -> Dict[str, Any]:
    """Charge un descripteur ou des paramètres de simulation.

    Le fichier peut être :

      * un descripteur ``acquisition.json`` (``f0_hz`` + ``sample_rate_hz``) ;
      * un ancien ``signal_params.json`` de simulation.

    Dans les deux cas, la valeur retournée expose ``f0_hz``,
    ``sample_rate_hz``, ``transponder.bandwidth_hz``, ``format``,
    ``signal_file`` et ``output.scale``.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Fichier d'acquisition introuvable : {path}")

    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)

    if not isinstance(data, dict):
        raise ValueError(f"Contenu JSON invalide : {path}")

    if "transponder" in data:
        # Ancien format de simulation : on complète les champs manquants.
        params = dict(data)
        params.setdefault("f0_hz", 0.0)
        output = params.setdefault("output", {})

        fmt = normalize_format(
            output.get("format")
            or params.get("format")
            or data.get("format")
        )
        output["format"] = fmt
        params.setdefault("format", fmt)

        output.setdefault("full_scale", format_full_scale(fmt))
        if not output.get("scale"):
            output["scale"] = (
                FLOAT_FULL_SCALE if fmt == FORMAT_FLOAT32
                else output.get("full_scale", DEFAULT_FULL_SCALE)
            )
        params.setdefault(
            "signal_file",
            output.get("file") or params.get("signal_file") or DEFAULT_SIGNAL_FILE,
        )
        output.setdefault("file", params["signal_file"])
        params.setdefault(
            "acquisition",
            {"descriptor_file": os.path.basename(path), "source": "simulation"},
        )
        return params

    return descriptor_to_params(data, path=path)
