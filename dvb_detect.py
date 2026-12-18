#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
dvb_detect.py
=============

Détection DVB-S / DVB-DSNG / DVB-S2 / DVB-S2X sur les porteuses déjà
démodulées.

Cette étape s'exécute **après** ``demodulate.py``.  Elle relit, pour chaque
porteuse, les symboles synchronisés à un échantillon par symbole
(``symbols/carrier_XX.iq``, complex64 little-endian).

Trois détecteurs sont enchaînés :

  1. détecteur d'en-tête PL (SOF + PLS) DVB-S2/DVB-S2X, sur toutes les
     porteuses ;
  2. si le premier échoue et que la porteuse est classée **QPSK**, détecteur
     DVB-S (chaîne MPEG-TS / Viterbi / RS) issu du projet
     ``détecteur_DVB-S`` ; le rendement QPSK 6/7, spécifique à l'extension
     DVB-DSNG / DVB-S/DSNG, est publié avec ``dvb_standard="DVB-DSNG"`` ;
  3. si le DVB-S2/S2X a échoué, détecteur **DVB-DSNG** (EN 301 210) pour les
     porteuses 8PSK et 16QAM, et pour les QPSK uniquement après échec du
     détecteur DVB-S.

Lorsqu'une structure DVB valide est trouvée, la caractérisation de la
porteuse est enrichie avec :

  * ``dvb_standard`` : ``"DVB-S"``, ``"DVB-DSNG"``, ``"DVB-S2"`` ou
                       ``"DVB-S2X"`` ;
  * ``dvb_modcod``   : MODCOD DVB-S2/S2X (ex. ``"QPSK 11/20"``) ou
                       ``"<modulation> <rendement>"`` pour DVB-S/DVB-DSNG ;
  * ``dvb_code_rate``: rendement DVB-S/DVB-DSNG (1/2, 2/3, 3/4, 5/6, 6/7
                       ou 7/8 ; 8PSK 2/3, 5/6, 8/9 ; 16QAM 3/4, 7/8) ;
  * ``dvb_pilots``   : présence de pilotes (DVB-S2/S2X, ``None`` en
                       DVB-S/DVB-DSNG) ;
  * ``dvb_majority_*`` : caractéristiques du PLS majoritaire (MODCOD, type
                       de trame, FECFRAME, pilotes) ;
  * ``dvb_multi_pls`` / ``dvb_dummy_present`` : flags MULTI (plusieurs PLS
                       non dummy) et DUMMY (au moins une trame dummy) ;
  * ``dvb_frames_file`` : inventaire JSON des trames DVB-S2/S2X de la
                       porteuse (index SOF, longueur, MODCOD, type, pilotes) ;
  * ``is_dvb``       : indicateur booléen de détection ;
  * ``dvb``          : bloc détaillé (métrique PLS, marge, SOF, type de
                       FECFRAME, score DVB-S, paquets TS...).

Pour une porteuse DVB-S ou DVB-DSNG, les trames MPEG-TS décodées sont
écrites dans le répertoire de run sous
``dvb_s_ts/carrier_XX/carrier_XX.ts`` ; le chemin relatif est reporté dans
``dvb.ts_file``.

Pour une porteuse qui n'est pas DVB, les champs ``dvb_*`` valent ``None`` et
``is_dvb`` vaut ``False``.

Exemple
-------
    python3 dvb_detect.py
    python3 dvb_detect.py --carriers carriers.json --pfa 1e-6
    python3 dvb_detect.py --no-dvbs --quiet

Le module peut aussi être importé :

    from dvb_detect import detect_carriers_dvb
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from detector import DVB_Detector
from dvb_tables import DUMMY_FRAME_LEN

try:
    import detecteur_dvbs as dvbs_detector
    DVBS_AVAILABLE = True
    DVBS_IMPORT_ERROR = None
except Exception as exc:  # dépendances commpy/reedsolo éventuellement absentes
    dvbs_detector = None  # type: ignore
    DVBS_AVAILABLE = False
    DVBS_IMPORT_ERROR = str(exc)

try:
    import detecteur_dsngh as dsngh_detector
    DSNGH_AVAILABLE = True
    DSNGH_IMPORT_ERROR = None
except Exception as exc:  # dépend de detecteur_dvbs (commpy/reedsolo)
    dsngh_detector = None  # type: ignore
    DSNGH_AVAILABLE = False
    DSNGH_IMPORT_ERROR = str(exc)

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------

VERSION = "1.1"

DEFAULT_CARRIERS = "carriers.json"
DEFAULT_PFA = 1e-6
DEFAULT_RM_METRIC_RATIO = 0.55
DEFAULT_DVBS_MIN_SYMBOLS = 8000
DEFAULT_TS_DIR = "dvb_s_ts"
DEFAULT_FRAMES_DIR = "dvb_frames"

# P3 : roll-offs normalisés DVB.  DVB-S impose 0,35 ; DVB-S2/S2X utilisent
# 0,20, 0,25 ou 0,35.  La valeur mesurée reste publiée comme résidu.
DVB_NORMATIVE_ROLLOFFS = (0.20, 0.25, 0.35)
DVB_S_NORMATIVE_ROLLOFF = 0.35
ROLLOFF_SNAP_TOLERANCE = 0.05

EPS = 1e-30


# ---------------------------------------------------------------------------
# Lecture / écriture
# ---------------------------------------------------------------------------

def load_carriers(path: str = DEFAULT_CARRIERS) -> Dict[str, Any]:
    """Charge ``carriers.json``."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Fichier carriers.json introuvable : {path}")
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


def _relpath_for_json(path: str, base_dir: str) -> str:
    """Chemin relatif portable pour le JSON."""
    try:
        rel = os.path.relpath(os.path.abspath(path), start=os.path.abspath(base_dir))
    except ValueError:
        rel = os.path.abspath(path)
    return rel.replace(os.sep, "/")


def _update_carriers_json(
    path: str,
    data: Dict[str, Any],
    carriers: List[Dict[str, Any]],
    metadata: Dict[str, Any],
) -> None:
    """Écrit ``carriers.json`` de façon atomique."""
    clean = [
        {k: v for k, v in carrier.items() if not k.startswith("_")}
        for carrier in carriers
    ]
    data = dict(data)
    data["carriers"] = clean
    data["dvb_detection"] = metadata

    directory = os.path.dirname(os.path.abspath(path)) or "."
    tmp_path = os.path.join(directory, f".{os.path.basename(path)}.tmp")
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    os.replace(tmp_path, path)


def _write_carrier_frames_json(
    frames: Sequence[Dict[str, Any]],
    carrier_id: int,
    standard: str,
    symbols_file: Optional[str],
    frames_dir: str,
    base_dir: str,
) -> str:
    """Écrit l'inventaire des trames DVB-S2/S2X d'une porteuse.

    Un fichier par porteuse (``dvb_frames/carrier_XX.json``) contient,
    pour chaque trame détectée, l'index du premier symbole du SOF, la
    longueur totale de la trame (SOF + PLS + payload + pilotes), le
    MODCOD, le type de trame et la présence de pilotes.
    """
    os.makedirs(frames_dir, exist_ok=True)
    frames_path = os.path.join(
        frames_dir, f"carrier_{carrier_id:02d}.json"
    )
    payload = {
        "script": "dvb_detect.py",
        "carrier_id": int(carrier_id),
        "standard": standard,
        "symbols_file": symbols_file,
        "n_frames": int(len(frames)),
        "frames": list(frames),
    }
    tmp_path = f"{frames_path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    os.replace(tmp_path, frames_path)
    return frames_path


def _ts_null_packet_stats(
    ts_bytes: Optional[bytes],
) -> Tuple[int, int, Optional[float]]:
    """Compte les paquets TS et les null packets (PID = 0x1FFF).

    Retourne ``(n_paquets_total, n_null_packets, ratio)`` où ``ratio`` est
    ``None`` si aucun paquet n'est disponible.  Un paquet n'est considéré
    comme un null packet que si son octet de synchronisation vaut 0x47 et
    que les 13 bits de PID valent 0x1FFF.
    """
    if not ts_bytes:
        return 0, 0, None
    n_packets = len(ts_bytes) // 188
    if n_packets <= 0:
        return 0, 0, None
    n_null = 0
    for index in range(n_packets):
        offset = index * 188
        if ts_bytes[offset] != 0x47:
            continue
        pid = ((ts_bytes[offset + 1] & 0x1F) << 8) | ts_bytes[offset + 2]
        if pid == 0x1FFF:
            n_null += 1
    return n_packets, n_null, float(n_null) / float(n_packets)


def _write_ts_frames(
    ts_bytes: bytes,
    carrier_id: int,
    ts_dir: str,
) -> str:
    """Écrit les trames MPEG-TS décodées d'une porteuse DVB-S.

    Le répertoire de run contient un sous-répertoire par porteuse
    (``carrier_XX``) afin d'identifier immédiatement la porteuse d'origine.
    Retourne le chemin absolu du fichier ``.ts`` écrit.
    """
    carrier_dir = os.path.join(ts_dir, f"carrier_{carrier_id:02d}")
    os.makedirs(carrier_dir, exist_ok=True)
    ts_path = os.path.join(carrier_dir, f"carrier_{carrier_id:02d}.ts")
    with open(ts_path, "wb") as fh:
        fh.write(ts_bytes)
    return ts_path


# ---------------------------------------------------------------------------
# Lecture des symboles démodulés
# ---------------------------------------------------------------------------

def _symbols_path_for_carrier(
    carrier: Dict[str, Any],
    base_dir: str,
    symbols_dir: Optional[str] = None,
) -> Optional[str]:
    """Retourne le chemin du fichier de symboles d'une porteuse."""
    if symbols_dir:
        cid = int(carrier.get("id", 0))
        candidate = os.path.join(symbols_dir, f"carrier_{cid:02d}.iq")
        if os.path.isfile(candidate):
            return candidate

    demod = carrier.get("demodulation", {}) or {}
    path = demod.get("symbols_file")
    resolved = _resolve_path(base_dir, path)
    if resolved and os.path.isfile(resolved):
        return resolved

    # Repli : convention de nommage de demodulate.py.
    cid = int(carrier.get("id", 0))
    candidate = os.path.join(base_dir, "symbols", f"carrier_{cid:02d}.iq")
    if os.path.isfile(candidate):
        return candidate
    return None


def read_symbols(path: str) -> np.ndarray:
    """Lit un fichier complex64 little-endian sans en-tête."""
    z = np.fromfile(path, dtype="<c8")
    if z.size == 0:
        raise ValueError(f"Fichier de symboles vide : {path}")
    return z.astype(np.complex128, copy=False)


# ---------------------------------------------------------------------------
# Détection sur une porteuse
# ---------------------------------------------------------------------------

def _reconcile_dvb_with_analysis(
    carrier_out: Dict[str, Any],
    result: Dict[str, Any],
    detected: bool,
) -> None:
    """P2/P3 : fusionne le PLS DVB et cale le roll-off sur les normes.

    - Si un en-tête DVB-S2/S2X, une détection DVB-S ou DVB-DSNG valide
      donne la modulation, elle devient la valeur publiée ;
      ``modulation_blind`` conserve le classifieur aveugle et
      ``modulation_conflict`` signale un désaccord.
    - Le roll-off est ramené à 0,20/0,25/0,35 (0,35 forcé pour DVB-S) ; le
      résidu par rapport à la mesure est publié et la valeur n'est
      verrouillée que si le résidu reste faible.
    """
    analysis = dict(carrier_out.get("analysis") or {})
    blind = analysis.get("modulation_blind") or carrier_out.get(
        "measured_modulation"
    )
    analysis["modulation_blind"] = blind

    if detected:
        # Une trame dummy (MODCOD 0D) n'a pas de modulation de charge
        # utile : les 36 slots sont non modulés.  On ne remplace donc pas
        # la modulation mesurée par l'analyse.
        if not result.get("dummy"):
            dvb_modulation = str(
                result.get("modulation") or ""
            ).upper().replace("-", "")
            if dvb_modulation:
                source = (
                    "dvb_dsngh"
                    if result.get("standard") == "DVB-DSNG"
                    else "dvb_pls"
                )
                analysis["modulation_source"] = source
                analysis["modulation"] = dvb_modulation
                analysis["modulation_conflict"] = bool(
                    blind and blind != "?" and blind != dvb_modulation
                )
                carrier_out["measured_modulation"] = dvb_modulation
                carrier_out["modulation_label"] = dvb_modulation
                analysis["modulation_label"] = dvb_modulation
                carrier_out["modulation_source"] = source
                carrier_out["modulation_blind"] = blind
                carrier_out["modulation_conflict"] = bool(
                    analysis["modulation_conflict"]
                )
        else:
            analysis["modulation_source"] = "dvb_dummy"
            analysis["dvb_dummy"] = True
            carrier_out["dvb_dummy"] = True
            carrier_out["modulation_source"] = "dvb_dummy"

        raw = analysis.get("rolloff_raw")
        if raw is not None and np.isfinite(float(raw)):
            raw = float(raw)
            if result.get("standard") == "DVB-S":
                snapped = DVB_S_NORMATIVE_ROLLOFF
            else:
                snapped = min(
                    DVB_NORMATIVE_ROLLOFFS,
                    key=lambda alpha: abs(alpha - raw),
                )
            residual = raw - snapped
            # Idempotence : une seconde exécution ne doit pas remplacer la
            # mesure d'origine par la valeur déjà calée.
            analysis["rolloff_measured"] = analysis.get(
                "rolloff_measured", analysis.get("rolloff")
            )
            analysis["rolloff_dvb_normative"] = float(snapped)
            analysis["rolloff_dvb_residual"] = float(residual)
            analysis["rolloff_source"] = "dvb_normative"
            analysis["rolloff"] = float(snapped)
            analysis["rolloff_saturated"] = False
            # Un en-tête DVB fixe la valeur normative, mais le verrou de
            # mesure reste refusé si le filtre de canal tronquait déjà la
            # transition SRRC.
            analysis["rolloff_locked"] = bool(
                abs(residual) <= ROLLOFF_SNAP_TOLERANCE
                and not analysis.get("rolloff_truncated", False)
            )
            carrier_out["measured_rolloff"] = float(snapped)
            carrier_out["rolloff_measured"] = analysis["rolloff_measured"]
            carrier_out["rolloff_source"] = "dvb_normative"
            carrier_out["rolloff_residual"] = float(residual)
            carrier_out["rolloff_locked"] = bool(
                analysis["rolloff_locked"]
            )

    carrier_out["analysis"] = analysis


def _empty_result(reason: str) -> Dict[str, Any]:
    return {
        "detected": False,
        "standard": "AUTRE",
        "modcod": None,
        "modcod_key": None,
        "dummy": False,
        "frame_type": None,
        "modcod_list": [],
        "modcod_counts": {},
        "n_pls_accepted": 0,
        "multi_modcod": False,
        "frames": [],
        "n_frames": 0,
        "majority_modcod": None,
        "majority_frame_type": None,
        "majority_fec_type": None,
        "majority_pilots": None,
        "dummy_present": False,
        "multi_pls": False,
        "modulation": None,
        "pilots": None,
        "fec_type": None,
        "code_rate": None,
        "metric": None,
        "margin": None,
        "start_symbol": None,
        "peak": None,
        "rotation": None,
        "expected_frame_len": None,
        "next_sof": None,
        "n_candidates": 0,
        "score": None,
        "bit_shift": None,
        "total_sync": None,
        "n_ts_packets": None,
        "n_null_packets": None,
        "null_packet_ratio": None,
        "n_dummy_frames": None,
        "dummy_frame_ratio": None,
        "ts_file": None,
        "n_ts_bytes": None,
        "reason": reason,
    }


def detect_one(
    detector: DVB_Detector,
    symbols: np.ndarray,
    max_candidates: Optional[int] = None,
) -> Dict[str, Any]:
    """Lance le détecteur DVB sur une suite de symboles synchronisés."""
    old_max = detector.max_candidates
    if max_candidates is not None:
        detector.max_candidates = int(max_candidates)
    try:
        standard, modcod, pilots, debug = detector.detect(iq_complex=symbols)
    finally:
        detector.max_candidates = old_max

    best = debug.get("best")
    detected = standard in ("DVB-S2", "DVB-S2X") and best is not None
    is_dummy = bool(detected and best and best.get("dummy"))
    frames = list(debug.get("frames", [])) if detected else []
    n_frames = int(len(frames))
    n_dummy_frames = int(sum(
        1 for frame in frames if frame.get("dummy")
    )) if detected else 0
    dummy_frame_ratio = (
        float(n_dummy_frames) / float(n_frames)
        if detected and n_frames > 0 else None
    )
    result: Dict[str, Any] = {
        "detected": bool(detected),
        "standard": standard,
        "modcod": modcod if detected else None,
        "modcod_key": best.get("modcod") if best else None,
        "modcod_list": (
            list(debug.get("modcod_list", [])) if detected else []
        ),
        "modcod_counts": (
            dict(debug.get("modcod_counts", {})) if detected else {}
        ),
        "n_pls_accepted": (
            int(debug.get("n_pls_accepted", 0)) if detected else 0
        ),
        "multi_modcod": bool(
            detected and len(debug.get("modcod_list", [])) > 1
        ),
        "frames": frames,
        "n_frames": n_frames if detected else 0,
        "n_dummy_frames": n_dummy_frames if detected else None,
        "dummy_frame_ratio": dummy_frame_ratio,
        "majority_modcod": (
            (debug.get("majority_pls") or {}).get("modcod")
            if detected else None
        ),
        "majority_frame_type": (
            (debug.get("majority_pls") or {}).get("frame_type")
            if detected else None
        ),
        "majority_fec_type": (
            (debug.get("majority_pls") or {}).get("fec_type")
            if detected else None
        ),
        "majority_pilots": (
            (debug.get("majority_pls") or {}).get("pilots")
            if detected else None
        ),
        "dummy_present": bool(
            detected and debug.get("dummy_present")
        ),
        "multi_pls": bool(detected and debug.get("multi_pls")),
        "dummy": is_dummy,
        "frame_type": (
            best.get("frame_type", "normal") if detected and best else None
        ),
        "modulation": (
            None if is_dummy
            else (str(modcod).split()[0] if detected and modcod else None)
        ),
        "pilots": bool(pilots) if detected and pilots is not None else None,
        "fec_type": (
            "DUMMY" if is_dummy
            else (best.get("fec_type") if best else None)
        ),
        "metric": float(best["metric"]) if best else None,
        "margin": None,
        "start_symbol": int(best["start"]) if best else None,
        "peak": float(best["peak"]) if best else None,
        "rotation": int(best["rotation"]) if best else None,
        "expected_frame_len": (
            int(best["expected_frame_len"])
            if best and best.get("expected_frame_len") is not None else None
        ),
        "next_sof": bool(best.get("next_sof")) if best else None,
        "n_candidates": int(debug.get("n_candidates", 0)),
        "n_null_packets": None,
        "null_packet_ratio": None,
        "ts_file": None,
        "n_ts_bytes": None,
        "reason": debug.get("reason"),
    }

    # La marge est portée par le candidat accepté correspondant au meilleur.
    if best is not None:
        for candidate in debug.get("candidates", []):
            if (
                candidate.get("accepted")
                and candidate.get("start") == best.get("start")
            ):
                result["margin"] = float(candidate.get("margin", 0.0))
                break
    return result


def detect_dvbs_one(symbols: np.ndarray) -> Dict[str, Any]:
    """Lance le détecteur DVB-S (QPSK + MPEG-TS) sur des symboles synchronisés.

    Ce détecteur est utilisé uniquement lorsque la détection DVB-S2/S2X a
    échoué et que la porteuse est un QPSK.  Il identifie le rendement de
    codage et extrait le flux MPEG-TS, mais ne renseigne ni MODCOD ni pilotes
    (notions propres à DVB-S2/S2X).  Les rendements de l'EN 300 421
    (1/2, 2/3, 3/4, 5/6, 7/8) sont publiés en ``DVB-S`` ; le rendement 6/7
    de l'extension DVB-DSNG / DVB-S/DSNG est publié en ``DVB-DSNG``.
    """
    result = _empty_result(None)
    result["detector"] = "DVB-S"

    if not DVBS_AVAILABLE:
        result["reason"] = (
            "détecteur DVB-S indisponible : "
            f"{DVBS_IMPORT_ERROR or 'dépendances manquantes'}"
        )
        return result

    dvbs = dvbs_detector.detect_symbols(symbols, verbose=False, screening=True)
    detected = bool(dvbs.is_dvbs)
    if detected and dvbs.ts_bytes is not None:
        n_ts_packets, n_null_packets, null_packet_ratio = (
            _ts_null_packet_stats(dvbs.ts_bytes)
        )
    else:
        n_ts_packets, n_null_packets, null_packet_ratio = 0, 0, None
    code_rate = dvbs.code_rate
    standard = (
        dvbs_detector.qpsk_standard_for_rate(code_rate)
        if detected else "AUTRE"
    )
    detector_name = "DVB-DSNG" if standard == "DVB-DSNG" else "DVB-S"
    result.update({
        "detected": detected,
        "standard": standard,
        "detector": detector_name,
        # Pour DVB-S/DVB-DSNG, le couple modulation/rendement joue le rôle
        # du MODCOD.
        "modcod": f"QPSK {code_rate}" if detected and code_rate else None,
        "modcod_key": None,
        "modulation": "QPSK" if detected else None,
        "pilots": None,
        "fec_type": None,
        "code_rate": code_rate if detected else None,
        "metric": None,
        "margin": None,
        "start_symbol": (
            int(dvbs.start) if detected and dvbs.start is not None else None
        ),
        "peak": None,
        "rotation": (
            int(dvbs.phase) if detected and dvbs.phase is not None else None
        ),
        "expected_frame_len": None,
        "next_sof": None,
        "n_candidates": None,
        "reason": None if detected else "aucune structure DVB-S valide",
        "score": int(dvbs.score),
        "bit_shift": (
            int(dvbs.bit_shift) if dvbs.bit_shift is not None else None
        ),
        "iq_inverted": (
            bool(dvbs.iq_inverted) if detected else None
        ),
        "total_sync": int(dvbs.total_sync),
        "n_ts_packets": int(n_ts_packets),
        "n_null_packets": (
            int(n_null_packets) if detected else None
        ),
        "null_packet_ratio": (
            null_packet_ratio if detected else None
        ),
        "n_dummy_frames": None,
        "dummy_frame_ratio": None,
        # Octets bruts conservés pour l'écriture disque, retirés avant JSON.
        "_ts_bytes": dvbs.ts_bytes if detected else None,
    })
    return result


def detect_dsngh_one(
    symbols: np.ndarray,
    modulation: str,
) -> Dict[str, Any]:
    """Lance le détecteur DVB-DSNG (8PSK, 16QAM ou QPSK) sur des symboles.

    Le DVB-DSNG est un repli : pour 8PSK et 16QAM, il est tenté après
    l'échec du détecteur DVB-S2/S2X ; pour QPSK, il n'est tenté qu'après
    l'échec du détecteur DVB-S (le QPSK DVB-DSNG étant identique au DVB-S).
    """
    result = _empty_result(None)
    result["detector"] = "DVB-DSNG"

    if not DSNGH_AVAILABLE:
        result["reason"] = (
            "détecteur DVB-DSNG indisponible : "
            f"{DSNGH_IMPORT_ERROR or 'dépendances manquantes'}"
        )
        return result

    dsngh = dsngh_detector.detect_symbols(
        symbols, modulation=modulation, verbose=False, screening=True
    )
    detected = bool(dsngh.is_dsngh)
    ts_bytes = dsngh.ts_bytes if detected else None
    if detected and ts_bytes is not None:
        n_ts_packets, n_null_packets, null_packet_ratio = (
            _ts_null_packet_stats(ts_bytes)
        )
    else:
        n_ts_packets, n_null_packets, null_packet_ratio = 0, 0, None
    mod = str(dsngh.modulation or modulation).upper().replace("-", "")
    code_rate = dsngh.code_rate
    result.update({
        "detected": detected,
        "standard": "DVB-DSNG" if detected else "AUTRE",
        "modcod": (
            f"{mod} {code_rate}" if detected and code_rate else None
        ),
        "modcod_key": None,
        "modulation": mod if detected else None,
        "pilots": None,
        "fec_type": None,
        "code_rate": code_rate if detected else None,
        "metric": None,
        "margin": None,
        "start_symbol": None,
        "peak": None,
        "rotation": (
            float(dsngh.rotation_deg)
            if detected and dsngh.rotation_deg is not None else None
        ),
        "iq_inverted": (
            bool(dsngh.iq_inverted) if detected else None
        ),
        "dsngh_group_offset": (
            int(dsngh.group_offset)
            if detected and dsngh.group_offset is not None else None
        ),
        "expected_frame_len": None,
        "next_sof": None,
        "n_candidates": None,
        "reason": (
            None if detected else "aucune structure DVB-DSNG valide"
        ),
        "score": int(dsngh.score),
        "total_sync": int(dsngh.total_sync),
        "rs_packets_ok": int(dsngh.rs_packets_ok),
        "n_ts_packets": int(n_ts_packets),
        "n_null_packets": (
            int(n_null_packets) if detected else None
        ),
        "null_packet_ratio": (
            null_packet_ratio if detected else None
        ),
        "n_dummy_frames": None,
        "dummy_frame_ratio": None,
        # Octets bruts conservés pour l'écriture disque, retirés avant JSON.
        "_ts_bytes": ts_bytes,
    })
    return result


# ---------------------------------------------------------------------------
# Traitement de toutes les porteuses
# ---------------------------------------------------------------------------

def _detect_carrier_worker(payload: Tuple[Any, ...]) -> Dict[str, Any]:
    """Détection DVB d'une porteuse (point d'entrée picklable).

    Retourne un dictionnaire d'issue contenant le résultat DVB, le chemin des
    symboles, les octets TS éventuels et les indicateurs d'essais effectifs.
    """
    (
        idx, carrier, base_dir, symbols_dir, pfa, rm_metric_ratio,
        max_candidates, dvbs, dsngh, dvbs_min_symbols,
    ) = payload
    cid = int(carrier.get("id", idx))
    symbols_path = _symbols_path_for_carrier(
        carrier, base_dir, symbols_dir=symbols_dir
    )
    outcome: Dict[str, Any] = {
        "result": None,
        "symbols_path": symbols_path,
        "error": None,
        "n_symbols": 0,
        "dvbs_run": False,
        "dsngh_run": False,
        "ts_bytes": None,
        "no_symbols": False,
    }
    if symbols_path is None:
        outcome["result"] = _empty_result(
            "fichier de symboles introuvable"
        )
        outcome["no_symbols"] = True
        return outcome

    modulation = str(
        carrier.get("measured_modulation", "")
    ).upper().replace("-", "")
    try:
        detector = DVB_Detector(pfa=pfa, rm_metric_ratio=rm_metric_ratio)
        if max_candidates is not None:
            detector.max_candidates = int(max_candidates)

        symbols = read_symbols(symbols_path)
        outcome["n_symbols"] = int(symbols.size)
        result = detect_one(
            detector, symbols, max_candidates=max_candidates
        )
        result["detector"] = "DVB-S2/S2X"
        ts_bytes: Optional[bytes] = None
        dvbs_run = False
        dsngh_run = False

        # Second recours DVB-S pour les QPSK uniquement.
        if not result.get("detected") and dvbs and modulation == "QPSK":
            result["dvbs_attempted"] = True
            if not DVBS_AVAILABLE:
                result["dvbs_reason"] = (
                    "détecteur DVB-S indisponible : "
                    f"{DVBS_IMPORT_ERROR or 'dépendances manquantes'}"
                )
            elif symbols.size < int(dvbs_min_symbols):
                result["dvbs_reason"] = (
                    "flux trop court pour DVB-S "
                    f"({symbols.size} < {int(dvbs_min_symbols)} symboles)"
                )
            else:
                dvbs_run = True
                dvbs_result = detect_dvbs_one(symbols)
                dvbs_ts = dvbs_result.pop("_ts_bytes", None)
                if dvbs_result.get("detected"):
                    result = dvbs_result
                    result["detector"] = (
                        "DVB-DSNG"
                        if result.get("standard") == "DVB-DSNG"
                        else "DVB-S"
                    )
                    result["dvbs_attempted"] = True
                    ts_bytes = dvbs_ts
                else:
                    result["dvbs_attempted"] = True
                    result["dvbs_reason"] = dvbs_result.get("reason")

        # Repli DVB-DSNG : 8PSK/16QAM après échec DVB-S2/S2X, et QPSK
        # après échec du DVB-S.  Le QPSK DVB-DSNG étant identique au DVB-S
        # (même détecteur déterministe), on ne le rejoue pas lorsqu'un
        # essai DVB-S vient déjà d'échouer sur les mêmes symboles.
        if (
            not result.get("detected")
            and dsngh
            and modulation in ("QPSK", "8PSK", "16QAM")
        ):
            if modulation == "QPSK" and dvbs_run:
                result["dsngh_reason"] = (
                    "DVB-DSNG QPSK identique au DVB-S déjà tenté "
                    "sans succès"
                )
            else:
                result["dsngh_attempted"] = True
                if not DSNGH_AVAILABLE:
                    result["dsngh_reason"] = (
                        "détecteur DVB-DSNG indisponible : "
                        f"{DSNGH_IMPORT_ERROR or 'dépendances manquantes'}"
                    )
                elif symbols.size < int(dvbs_min_symbols):
                    result["dsngh_reason"] = (
                        "flux trop court pour DVB-DSNG "
                        f"({symbols.size} < {int(dvbs_min_symbols)} symboles)"
                    )
                else:
                    dsngh_run = True
                    dsngh_result = detect_dsngh_one(symbols, modulation)
                    dsngh_ts = dsngh_result.pop("_ts_bytes", None)
                    if dsngh_result.get("detected"):
                        result = dsngh_result
                        result["detector"] = "DVB-DSNG"
                        result["dsngh_attempted"] = True
                        ts_bytes = dsngh_ts
                    else:
                        result["dsngh_attempted"] = True
                        result["dsngh_reason"] = dsngh_result.get(
                            "reason"
                        )

        outcome.update({
            "result": result,
            "dvbs_run": dvbs_run,
            "dsngh_run": dsngh_run,
            "ts_bytes": ts_bytes if result.get("detected") else None,
        })
    except Exception as exc:  # porteuse non bloquante
        outcome["result"] = _empty_result(
            f"erreur de détection : {exc}"
        )
        outcome["error"] = str(exc)
    return outcome


def detect_carriers_dvb(
    data: Dict[str, Any],
    base_dir: str,
    symbols_dir: Optional[str] = None,
    pfa: float = DEFAULT_PFA,
    rm_metric_ratio: float = DEFAULT_RM_METRIC_RATIO,
    max_candidates: Optional[int] = None,
    dvbs: bool = True,
    dsngh: bool = True,
    dvbs_min_symbols: int = DEFAULT_DVBS_MIN_SYMBOLS,
    ts_dir: Optional[str] = None,
    frames_dir: Optional[str] = None,
    progress: bool = True,
    jobs: int = 0,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Enrichit chaque porteuse avec le résultat de la détection DVB.

    La détection DVB-S2/S2X est tentée sur toutes les porteuses.  Si elle
    échoue :

    - sur une porteuse QPSK, le détecteur DVB-S est lancé en second recours
      (``dvbs=True``), puis le détecteur DVB-DSNG QPSK si le DVB-S échoue ;
    - sur une porteuse 8PSK ou 16QAM, le détecteur DVB-DSNG est lancé
      (``dsngh=True``).

    Les détections sont réparties sur ``jobs`` processus (0 = tous les cœurs,
    1 = séquentiel).  Les trames MPEG-TS d'une porteuse DVB-S ou DVB-DSNG
    sont écrites dans ``ts_dir/carrier_XX/carrier_XX.ts`` (par défaut
    ``dvb_s_ts`` sous le répertoire de run).
    """
    if ts_dir is None:
        ts_dir = os.path.join(base_dir, DEFAULT_TS_DIR)
    elif ts_dir and not os.path.isabs(ts_dir):
        ts_dir = os.path.join(base_dir, ts_dir)

    if frames_dir is None:
        frames_dir = os.path.join(base_dir, DEFAULT_FRAMES_DIR)
    elif frames_dir and not os.path.isabs(frames_dir):
        frames_dir = os.path.join(base_dir, frames_dir)

    carriers = data.get("carriers", [])
    enriched: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []
    n_detected = 0
    n_s2 = 0
    n_s2x = 0
    n_dummy = 0
    n_multi_modcod = 0
    n_frames_files = 0
    n_dvbs = 0
    n_dvbs_attempts = 0
    n_dsngh = 0
    n_dsngh_attempts = 0
    n_no_symbols = 0
    n_ts_written = 0

    payloads = [
        (
            idx, carrier, base_dir, symbols_dir, pfa, rm_metric_ratio,
            max_candidates, dvbs, dsngh, dvbs_min_symbols,
        )
        for idx, carrier in enumerate(carriers)
    ]
    n_cpu = os.cpu_count() or 1
    jobs_n = int(jobs) if jobs and int(jobs) > 0 else n_cpu
    jobs_n = max(1, min(jobs_n, len(carriers) or 1))
    use_parallel = jobs_n > 1 and len(carriers) > 1
    if use_parallel:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=jobs_n) as executor:
            outcomes = list(
                executor.map(_detect_carrier_worker, payloads)
            )
    else:
        outcomes = [_detect_carrier_worker(payload) for payload in payloads]

    for idx, (carrier, outcome) in enumerate(zip(carriers, outcomes)):
        cid = int(carrier.get("id", idx))
        carrier_out = dict(carrier)
        result = outcome["result"]
        symbols_path = outcome.get("symbols_path")
        if outcome.get("no_symbols"):
            n_no_symbols += 1
        if outcome.get("error"):
            errors.append({"id": cid, "error": outcome["error"]})
        if outcome.get("dvbs_run"):
            n_dvbs_attempts += 1
        if outcome.get("dsngh_run"):
            n_dsngh_attempts += 1

        ts_bytes = outcome.get("ts_bytes")
        if (
            result.get("detected")
            and result.get("standard") in ("DVB-S", "DVB-DSNG")
            and ts_bytes and ts_dir
        ):
            ts_path = _write_ts_frames(ts_bytes, cid, ts_dir)
            result["ts_file"] = _relpath_for_json(ts_path, base_dir)
            result["n_ts_bytes"] = len(ts_bytes)
            n_ts_written += 1

        if symbols_path is not None:
            result["symbols_file"] = _relpath_for_json(
                symbols_path, base_dir
            )
            result["n_symbols_analyzed"] = int(
                outcome.get("n_symbols") or 0
            )

        # Inventaire des trames DVB-S2/S2X : un fichier JSON par porteuse,
        # écrit même si aucune trame n'a été acceptée.
        if (
            result.get("detected")
            and result.get("standard") in ("DVB-S2", "DVB-S2X")
        ):
            try:
                frames_path = _write_carrier_frames_json(
                    result.get("frames") or [],
                    cid,
                    str(result.get("standard")),
                    result.get("symbols_file"),
                    frames_dir,
                    base_dir,
                )
                result["frames_file"] = _relpath_for_json(
                    frames_path, base_dir
                )
                n_frames_files += 1
            except OSError as exc:
                result["frames_file"] = None
                result["frames_error"] = str(exc)
                errors.append({
                    "id": cid,
                    "error": f"inventaire des trames : {exc}",
                })

        detected = bool(result.get("detected"))
        carrier_out["is_dvb"] = detected
        carrier_out["dvb_standard"] = (
            result["standard"] if detected else None
        )
        carrier_out["dvb_modcod"] = result["modcod"] if detected else None
        carrier_out["dvb_modcod_list"] = (
            list(result.get("modcod_list") or []) if detected else None
        )
        carrier_out["dvb_modcod_counts"] = (
            dict(result.get("modcod_counts") or {})
            if detected else None
        )
        carrier_out["dvb_multi_modcod"] = bool(
            detected and result.get("multi_modcod")
        )
        carrier_out["dvb_multi_pls"] = bool(
            detected and result.get("multi_pls")
        )
        carrier_out["dvb_dummy_present"] = bool(
            detected and result.get("dummy_present")
        )
        carrier_out["dvb_n_frames"] = (
            int(result.get("n_frames", 0)) if detected else 0
        )
        standard_detected = (
            str(result.get("standard") or "") if detected else ""
        )
        is_legacy = standard_detected in ("DVB-S", "DVB-DSNG")
        is_s2 = standard_detected in ("DVB-S2", "DVB-S2X")
        carrier_out["dvb_n_ts_packets"] = (
            int(result.get("n_ts_packets") or 0) if is_legacy else None
        )
        carrier_out["dvb_n_null_packets"] = (
            int(result["n_null_packets"])
            if is_legacy and result.get("n_null_packets") is not None
            else None
        )
        carrier_out["dvb_null_packet_ratio"] = (
            result.get("null_packet_ratio") if is_legacy else None
        )
        carrier_out["dvb_n_dummy_frames"] = (
            int(result["n_dummy_frames"])
            if is_s2 and result.get("n_dummy_frames") is not None
            else None
        )
        carrier_out["dvb_dummy_frame_ratio"] = (
            result.get("dummy_frame_ratio") if is_s2 else None
        )
        carrier_out["dvb_frames_file"] = (
            result.get("frames_file") if detected else None
        )
        carrier_out["dvb_majority_modcod"] = (
            result.get("majority_modcod") if detected else None
        )
        carrier_out["dvb_majority_frame_type"] = (
            result.get("majority_frame_type") if detected else None
        )
        carrier_out["dvb_majority_fec_type"] = (
            result.get("majority_fec_type") if detected else None
        )
        carrier_out["dvb_majority_pilots"] = (
            result.get("majority_pilots") if detected else None
        )
        carrier_out["dvb_modulation"] = (
            result["modulation"] if detected else None
        )
        carrier_out["dvb_code_rate"] = (
            result.get("code_rate") if detected else None
        )
        carrier_out["dvb_iq_inverted"] = (
            result.get("iq_inverted") if detected else None
        )
        carrier_out["dvb_dsngh_group_offset"] = (
            result.get("dsngh_group_offset") if detected else None
        )
        carrier_out["dvb_rs_packets_ok"] = (
            result.get("rs_packets_ok") if detected else None
        )
        carrier_out["dvb_pilots"] = result["pilots"] if detected else None
        carrier_out["dvb_fec_type"] = (
            result.get("fec_type") if detected else None
        )
        carrier_out["dvb_dummy"] = (
            bool(result.get("dummy")) if detected else False
        )
        carrier_out["dvb_frame_type"] = (
            result.get("frame_type") if detected else None
        )
        carrier_out["dvb_frame_len"] = (
            result.get("expected_frame_len") if detected else None
        )
        carrier_out["dvb"] = result
        _reconcile_dvb_with_analysis(carrier_out, result, detected)

        if detected:
            n_detected += 1
            if result.get("dummy_present") or result.get("dummy"):
                n_dummy += 1
            if result.get("multi_pls"):
                n_multi_modcod += 1
            if result["standard"] == "DVB-S":
                n_dvbs += 1
            elif result["standard"] == "DVB-DSNG":
                n_dsngh += 1
            elif result["standard"] == "DVB-S2":
                n_s2 += 1
            elif result["standard"] == "DVB-S2X":
                n_s2x += 1

        enriched.append(carrier_out)

        if progress:
            if detected and result["standard"] in ("DVB-S", "DVB-DSNG"):
                print(
                    f"  [#{cid:02d}] {result['standard']:8s} "
                    f"{str(result['modcod']):14s}  "
                    f"score={result['score']}  "
                    f"TS={result['n_ts_packets']} paquets"
                )
            elif detected:
                frame = "dummy" if result.get("dummy") else "normale"
                print(
                    f"  [#{cid:02d}] {result['standard']:7s}  "
                    f"{str(result['modcod']):14s}  "
                    f"pilotes={'oui' if result['pilots'] else 'non':3s}  "
                    f"metric={result['metric']:.3f}  "
                    f"trame={frame:7s} SOF@{result['start_symbol']}"
                )
                if result["standard"] in ("DVB-S2", "DVB-S2X"):
                    majority = result.get("majority_modcod") or "?"
                    m_pilots = result.get("majority_pilots")
                    pilot_text = (
                        "?" if m_pilots is None
                        else ("oui" if m_pilots else "non")
                    )
                    flags = []
                    if result.get("dummy_present"):
                        flags.append("DUMMY")
                    if result.get("multi_pls"):
                        flags.append("MULTI")
                    flag_text = (
                        "  " + " ".join(f"[{f}]" for f in flags)
                        if flags else ""
                    )
                    print(
                        f"       PLS majoritaire : {majority} · "
                        f"trame {result.get('majority_fec_type') or '?'} · "
                        f"pilotes {pilot_text}{flag_text} · "
                        f"{result.get('n_frames', 0)} trame(s)"
                    )
            else:
                reason = result.get("reason") or "pas d'en-tête DVB"
                dvbs_reason = result.get("dvbs_reason")
                if dvbs_reason:
                    reason = f"{reason} ; DVB-S: {dvbs_reason}"
                dsngh_reason = result.get("dsngh_reason")
                if dsngh_reason:
                    reason = f"{reason} ; DVB-DSNG: {dsngh_reason}"
                print(f"  [#{cid:02d}] AUTRE    ({reason})")

    metadata = {
        "script": "dvb_detect.py",
        "version": VERSION,
        "method": (
            "DVB-S2/S2X : corrélation SOF + décodage souple du PLS "
            "(Reed-Muller), phase SOF quantifiée sur k*pi/4 ; "
            "DVB-S : chaîne Viterbi/RS/MPEG-TS en second recours QPSK ; "
            "DVB-DSNG : treillis pragmatique 8PSK/16QAM (EN 301 210), "
            "repli après DVB-S2/S2X et, pour QPSK, après DVB-S"
        ),
        "parameters": {
            "pfa": float(pfa),
            "rm_metric_ratio": float(rm_metric_ratio),
            "dvb_normative_rolloffs": list(DVB_NORMATIVE_ROLLOFFS),
            "dvb_s_normative_rolloff": DVB_S_NORMATIVE_ROLLOFF,
            "rolloff_snap_tolerance": ROLLOFF_SNAP_TOLERANCE,
            "max_candidates": (
                int(max_candidates) if max_candidates is not None else None
            ),
            "dvbs_enabled": bool(dvbs),
            "dsngh_enabled": bool(dsngh),
            "dvbs_min_symbols": int(dvbs_min_symbols),
            "dvbs_available": bool(DVBS_AVAILABLE),
            "dvbs_import_error": DVBS_IMPORT_ERROR,
            "dsngh_available": bool(DSNGH_AVAILABLE),
            "dsngh_import_error": DSNGH_IMPORT_ERROR,
            "ts_dir": _relpath_for_json(ts_dir, base_dir) if ts_dir else None,
            "frames_dir": (
                _relpath_for_json(frames_dir, base_dir)
                if frames_dir else None
            ),
        },
        "n_carriers": len(carriers),
        "n_symbols_analyzed": int(sum(
            int(c.get("dvb", {}).get("n_symbols_analyzed") or 0)
            for c in enriched
        )),
        "n_detected": int(n_detected),
        "n_dvb_s": int(n_dvbs),
        "n_dvb_dsngh": int(n_dsngh),
        "n_dvb_s2": int(n_s2),
        "n_dvb_s2x": int(n_s2x),
        "n_dummy": int(n_dummy),
        "n_multi_modcod": int(n_multi_modcod),
        "n_frames_files": int(n_frames_files),
        "dummy_frame_len": int(DUMMY_FRAME_LEN),
        "n_dvbs_attempts": int(n_dvbs_attempts),
        "n_dsngh_attempts": int(n_dsngh_attempts),
        "n_ts_written": int(n_ts_written),
        "n_no_symbols": int(n_no_symbols),
        "n_errors": len(errors),
        "parallelization": {
            "jobs": int(jobs_n),
            "parallel": bool(use_parallel),
            "backend": (
                "ProcessPoolExecutor" if use_parallel else "sequential"
            ),
        },
        "errors": errors,
    }
    return enriched, metadata


# ---------------------------------------------------------------------------
# Résumé terminal
# ---------------------------------------------------------------------------

def print_summary(
    carriers: List[Dict[str, Any]],
    metadata: Dict[str, Any],
    carriers_path: str,
) -> None:
    print()
    print("Détection DVB-S / DVB-DSNG / DVB-S2 / DVB-S2X terminée")
    print(f"  Porteuses traitées   : {metadata['n_carriers']:10d}")
    print(f"  En-têtes DVB trouvés : {metadata['n_detected']:10d}")
    print(f"    dont DVB-S         : {metadata['n_dvb_s']:10d}")
    print(f"    dont DVB-DSNG      : {metadata.get('n_dvb_dsngh', 0):10d}")
    print(f"    dont DVB-S2        : {metadata['n_dvb_s2']:10d}")
    print(f"    dont DVB-S2X       : {metadata['n_dvb_s2x']:10d}")
    print(f"    dont porteuses dummy: {metadata.get('n_dummy', 0):9d}")
    print(f"    dont VCM/ACM       : {metadata.get('n_multi_modcod', 0):10d}")
    print(f"  Essais DVB-S         : {metadata['n_dvbs_attempts']:10d}")
    print(f"  Essais DVB-DSNG      : {metadata.get('n_dsngh_attempts', 0):10d}")
    print(f"  Trames TS écrites    : {metadata.get('n_ts_written', 0):10d}")
    ts_dir = (metadata.get("parameters") or {}).get("ts_dir")
    if ts_dir:
        print(f"  Répertoire TS        : {ts_dir}")
    print(
        f"  Fichiers de trames   : "
        f"{metadata.get('n_frames_files', 0):10d}"
    )
    frames_dir = (metadata.get("parameters") or {}).get("frames_dir")
    if frames_dir:
        print(f"  Répertoire trames    : {frames_dir}")
    print(f"  Sans symboles        : {metadata['n_no_symbols']:10d}")
    print(f"  Erreurs              : {metadata['n_errors']:10d}")
    print()
    if carriers:
        print("  #    Modulation   Nsym      Norme     MODCOD              Pilotes   Métrique")
        print("-" * 96)
        for carrier in carriers:
            cid = int(carrier.get("id", 0))
            mod = str(carrier.get("measured_modulation", "?"))
            demod = carrier.get("demodulation", {}) or {}
            nsym = int(demod.get("n_symbols", 0) or 0)
            dvb = carrier.get("dvb", {}) or {}
            if dvb.get("detected"):
                if dvb.get("standard") in ("DVB-S", "DVB-DSNG"):
                    metric = f"score={dvb.get('score', 0)}"
                    pilots = "n/a"
                else:
                    metric = f"{dvb.get('metric', 0.0):8.3f}"
                    pilots = "oui" if dvb.get("pilots") else "non"
                print(
                    f"{cid:3d}  {mod:>10s}  {nsym:8d}  "
                    f"{dvb.get('standard', '?'):9s} "
                    f"{str(dvb.get('modcod', '?')):19s} "
                    f"{pilots:7s} {metric}"
                )
                modcods = dvb.get("modcod_list") or []
                if len(modcods) > 1 or "DUMMY" in modcods:
                    counts = dvb.get("modcod_counts") or {}
                    detail = ", ".join(
                        f"{name}×{int(counts.get(name, 1))}"
                        for name in modcods
                    )
                    non_dummy_names = [
                        name for name in modcods if name != "DUMMY"
                    ]
                    if len(non_dummy_names) > 1:
                        kind = "VCM/ACM"
                    elif "DUMMY" in modcods:
                        kind = "dummy"
                    else:
                        kind = "PLS"
                    print(f"       MODCODs PLS ({kind}) : {detail}")
            else:
                reason = str(dvb.get("reason") or "pas d'en-tête")
                dvbs_reason = dvb.get("dvbs_reason")
                if dvbs_reason:
                    reason += f" ; DVB-S: {dvbs_reason}"
                dsngh_reason = dvb.get("dsngh_reason")
                if dsngh_reason:
                    reason += f" ; DVB-DSNG: {dsngh_reason}"
                print(
                    f"{cid:3d}  {mod:>10s}  {nsym:8d}  "
                    f"{'AUTRE':9s} {reason}"
                )
    else:
        print("  Aucune porteuse à analyser.")
    print()
    print(f"  JSON mis à jour      : {carriers_path}")


# ---------------------------------------------------------------------------
# Interface en ligne de commande
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Détection DVB-S2/DVB-S2X puis DVB-S (second recours QPSK) et "
            "DVB-DSNG (8PSK/16QAM, ou QPSK après échec DVB-S) sur les "
            "symboles démodulés des porteuses."
        )
    )
    parser.add_argument("--carriers", default=DEFAULT_CARRIERS,
                        help=f"Fichier carriers.json (défaut : {DEFAULT_CARRIERS})")
    parser.add_argument("--symbols-dir", default=None,
                        help="Répertoire des fichiers carrier_XX.iq "
                             "(défaut : chemins de carriers.json)")
    parser.add_argument("--pfa", type=float, default=DEFAULT_PFA,
                        help=f"Probabilité de fausse alarme SOF (défaut : {DEFAULT_PFA:g})")
    parser.add_argument("--rm-metric-ratio", type=float,
                        default=DEFAULT_RM_METRIC_RATIO,
                        help=("Corrélation PLS minimale (défaut : "
                              f"{DEFAULT_RM_METRIC_RATIO:g})"))
    parser.add_argument("--max-candidates", type=int, default=None,
                        help="Nombre de pics SOF examinés (défaut : détecteur)")
    parser.add_argument("--no-dvbs", action="store_true",
                        help="Désactive le second recours DVB-S sur les QPSK")
    parser.add_argument("--no-dsngh", action="store_true",
                        help=("Désactive le repli DVB-DSNG (8PSK/16QAM et "
                              "QPSK après échec DVB-S)"))
    parser.add_argument("--dvbs-min-symbols", type=int,
                        default=DEFAULT_DVBS_MIN_SYMBOLS,
                        help=("Nombre minimal de symboles pour tenter DVB-S "
                              "ou DVB-DSNG "
                              f"(défaut : {DEFAULT_DVBS_MIN_SYMBOLS})"))
    parser.add_argument("--ts-dir", default=DEFAULT_TS_DIR,
                        help=("Répertoire des trames MPEG-TS DVB-S/DVB-DSNG, "
                              "relatif au répertoire de run "
                              f"(défaut : {DEFAULT_TS_DIR})"))
    parser.add_argument("--frames-dir", default=DEFAULT_FRAMES_DIR,
                        help=("Répertoire des inventaires JSON de trames "
                              "DVB-S2/S2X, relatif au répertoire de run "
                              f"(défaut : {DEFAULT_FRAMES_DIR})"))
    parser.add_argument("--jobs", type=int, default=0,
                        help=("Nombre de processus de détection en parallèle "
                              "(0 = tous les cœurs, 1 = séquentiel)"))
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

        if not (0.0 < args.pfa < 1.0):
            raise ValueError("--pfa doit être dans ]0, 1[.")
        if not (0.0 <= args.rm_metric_ratio <= 1.0):
            raise ValueError("--rm-metric-ratio doit être dans [0, 1].")
        if args.dvbs_min_symbols < 0:
            raise ValueError("--dvbs-min-symbols doit être positif ou nul.")

        symbols_dir = args.symbols_dir
        if symbols_dir is not None and not os.path.isabs(symbols_dir):
            symbols_dir = os.path.join(base_dir, symbols_dir)

        ts_dir = args.ts_dir
        if ts_dir and not os.path.isabs(ts_dir):
            ts_dir = os.path.join(base_dir, ts_dir)

        frames_dir = args.frames_dir
        if frames_dir and not os.path.isabs(frames_dir):
            frames_dir = os.path.join(base_dir, frames_dir)

        if not args.quiet:
            print(f"[dvb_detect] {len(data['carriers'])} porteuse(s) à analyser")

        carriers, metadata = detect_carriers_dvb(
            data=data,
            base_dir=base_dir,
            symbols_dir=symbols_dir,
            pfa=args.pfa,
            rm_metric_ratio=args.rm_metric_ratio,
            max_candidates=args.max_candidates,
            dvbs=not args.no_dvbs,
            dsngh=not args.no_dsngh,
            dvbs_min_symbols=args.dvbs_min_symbols,
            ts_dir=ts_dir,
            frames_dir=frames_dir,
            progress=not args.quiet,
            jobs=args.jobs,
        )

        _update_carriers_json(carriers_path, data, carriers, metadata)
        print_summary(carriers, metadata, carriers_path)
    except Exception as exc:
        print(f"[erreur] {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
