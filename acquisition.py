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

Exemple
-------
    from acquisition import build_descriptor, save_descriptor
    desc = build_descriptor(f0_hz=0.0, sample_rate_hz=40e6)
    save_descriptor("acquisition.json", desc)

    from acquisition import load_acquisition
    params = load_acquisition("acquisition.json")
    fs = params["sample_rate_hz"]
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------

DEFAULT_DESCRIPTOR = "acquisition.json"
DEFAULT_FORMAT = "int16_le_interleaved_iq"
DEFAULT_FULL_SCALE = 32767.0
DESCRIPTOR_KIND = "acquisition"
DESCRIPTOR_VERSION = "1.0"


# ---------------------------------------------------------------------------
# Construction et écriture
# ---------------------------------------------------------------------------

def build_descriptor(
    f0_hz: float,
    sample_rate_hz: float,
    *,
    signal_file: Optional[str] = None,
    format: str = DEFAULT_FORMAT,
    n_samples: Optional[int] = None,
    scale: Optional[float] = None,
    full_scale: float = DEFAULT_FULL_SCALE,
    bandwidth_hz: Optional[float] = None,
    source: str = "simulation",
) -> Dict[str, Any]:
    """Construit un descripteur d'acquisition sérialisable en JSON.

    ``bandwidth_hz`` est la bande d'analyse utile.  À défaut, on considère
    que toute la bande de Nyquist est exploitable (``bandwidth_hz = Fs``),
    ce qui est le comportement attendu pour une acquisition réelle.
    """
    f0 = float(f0_hz)
    fs = float(sample_rate_hz)
    if fs <= 0.0:
        raise ValueError("La fréquence d'échantillonnage Fs doit être positive.")

    bw = float(bandwidth_hz) if bandwidth_hz is not None else fs
    if bw <= 0.0:
        raise ValueError("La bande d'analyse doit être positive.")
    if bw > fs:
        raise ValueError(
            f"Bande d'analyse ({bw/1e6:.3f} MHz) supérieure à Fs "
            f"({fs/1e6:.3f} MHz)."
        )

    descriptor: Dict[str, Any] = {
        "descriptor": DESCRIPTOR_KIND,
        "version": DESCRIPTOR_VERSION,
        "f0_hz": f0,
        "sample_rate_hz": fs,
        "format": str(format),
        "bandwidth_hz": bw,
        "source": str(source),
    }
    if signal_file is not None:
        descriptor["signal_file"] = str(signal_file)
    if n_samples is not None:
        descriptor["n_samples"] = int(n_samples)
    if scale is not None:
        descriptor["scale"] = float(scale)
    descriptor["full_scale"] = float(full_scale)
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
    ``sample_rate_hz``, ``bandwidth_hz``, ``scale`` et ``full_scale``.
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

    full_scale = _first_float(
        data, ("full_scale", "int16_full_scale"), DEFAULT_FULL_SCALE
    )
    if full_scale is None or full_scale <= 0.0:
        full_scale = DEFAULT_FULL_SCALE

    scale = _first_float(data, ("scale", "int16_scale"), None)
    if scale is None or scale <= 0.0:
        scale = full_scale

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
        "format": str(data.get("format", DEFAULT_FORMAT)),
        "signal_file": data.get("signal_file"),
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
        "transponder": {"bandwidth_hz": norm["bandwidth_hz"]},
        "output": {
            "format": norm["format"],
            "scale": norm["scale"],
            "full_scale": norm["full_scale"],
        },
        "acquisition": {
            "descriptor_file": os.path.basename(path) if path else None,
            "source": norm["source"],
        },
    }
    if norm["signal_file"] is not None:
        params["output"]["file"] = norm["signal_file"]
    return params


def load_acquisition(path: str) -> Dict[str, Any]:
    """Charge un descripteur ou des paramètres de simulation.

    Le fichier peut être :

      * un descripteur ``acquisition.json`` (``f0_hz`` + ``sample_rate_hz``) ;
      * un ancien ``signal_params.json`` de simulation.

    Dans les deux cas, la valeur retournée expose ``f0_hz``,
    ``sample_rate_hz``, ``transponder.bandwidth_hz`` et ``output.scale``.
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
        output.setdefault("full_scale", DEFAULT_FULL_SCALE)
        if not output.get("scale"):
            output["scale"] = output.get("full_scale", DEFAULT_FULL_SCALE)
        params.setdefault(
            "acquisition",
            {"descriptor_file": os.path.basename(path), "source": "simulation"},
        )
        return params

    return descriptor_to_params(data, path=path)
