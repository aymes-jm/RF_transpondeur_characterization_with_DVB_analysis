#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_dvb_modcod_list.py
=======================

Vérifie l'inventaire des MODCOD décodés dans le PLS pour les cas
VCM/ACM et les trames dummy DVB-S2 :

- plusieurs trames de MODCOD différents dans un même flux → liste
  `modcod_list` et compteurs `modcod_counts` ;
- une trame dummy est publiée sous le nom **DUMMY** ;
- l'inventaire des trames donne l'index SOF, la longueur totale, le
  MODCOD, le type de trame et les pilotes ;
- le PLS majoritaire et les flags `DUMMY` / `MULTI` sont cohérents ;
- l'intégration `dvb_detect.detect_carriers_dvb` écrit un fichier
  `dvb_frames/carrier_XX.json` et expose `dvb_modcod_list`,
  `dvb_modcod_counts`, `dvb_majority_*`, `dvb_multi_pls` et
  `dvb_dummy_present`.

Exécution :
    python3 test_dvb_modcod_list.py
"""

from __future__ import annotations

import json
import os
import tempfile
from typing import Any, Dict

import numpy as np

import dvb_detect as Dvb
from detector import DVB_Detector
from dvb_tables import (
    DUMMY_FRAME_LEN,
    HEADER_LEN,
    SLOT_LEN,
    S2_MODCOD_TABLE,
    encode_pls_s2,
    frame_length,
    modulate_plheader,
)


# Séquence PLS de référence pour QPSK 1/2, FECFRAME normal, sans pilotes.
# MODCOD 4D selon EN 302 307-1 Table 12 ; mot de code (64 bits, déjà
# scramblé) identique à l'implémentation de référence GNU Radio
# ``dvbs2_physical_cc_impl.cc`` (b_64_8_code).
PLS_QPSK_1_2_NORMAL = (
    "0111000101100010100000110011011001010011101111010010110100000101"
)


def check_modcod_indexing() -> bool:
    """Garde-fou contre le décalage MODCOD 0-based / 1-based."""
    print("\n=== Indexation MODCOD normative (Table 12) ===")
    bits = "".join(str(int(b)) for b in encode_pls_s2(4, 0, 0))
    ok = (
        S2_MODCOD_TABLE.get(4, (None,))[0] == "QPSK 1/2"
        and S2_MODCOD_TABLE.get(1, (None,))[0] == "QPSK 1/4"
        and 0 not in S2_MODCOD_TABLE
        and bits == PLS_QPSK_1_2_NORMAL
        and frame_length("S2", 0, False) == DUMMY_FRAME_LEN
    )
    print(
        f"  {'OK' if ok else 'ÉCHEC'}    MODCOD 4={S2_MODCOD_TABLE.get(4)} "
        f"PLS={bits[:16]}… "
        f"dummy(0)={frame_length('S2', 0, False)}"
    )
    return ok


def _payload(n_symbols: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.exp(
        1j * (rng.integers(0, 4, n_symbols) * np.pi / 2.0 + np.pi / 4.0)
    )


def _frame(
    modcod: int,
    seed: int,
    pilots: int = 0,
    standard: str = "DVB-S2",
) -> np.ndarray:
    std_key = "S2X" if standard.upper().startswith("DVB-S2X") else "S2"
    total = frame_length(std_key, modcod, bool(pilots), "NORMAL")
    if total is None:
        raise ValueError(f"MODCOD inconnu : {modcod}")
    header, _ = modulate_plheader(
        standard, modcod, 0, pilots
    )
    payload = _payload(int(total) - HEADER_LEN, seed)
    frame = np.concatenate([header, payload])
    assert frame.size == int(total)
    return frame


def _dummy_frame(standard: str = "DVB-S2") -> np.ndarray:
    header, _ = modulate_plheader(standard, 0, 0, 0)
    payload = np.ones(36 * SLOT_LEN, dtype=np.complex128)
    frame = np.concatenate([header, payload])
    assert frame.size == DUMMY_FRAME_LEN
    return frame


def check_vcm_list() -> bool:
    print("\n=== VCM : trois MODCOD dans le même flux ===")
    frames = [
        _frame(1, seed=10),    # QPSK 1/4
        _frame(12, seed=11),   # 8PSK 3/5
        _frame(18, seed=12),   # 16APSK 2/3
    ]
    stream = np.concatenate(frames)
    detector = DVB_Detector(pfa=1e-6)
    standard, name, pilots, debug = detector.detect(iq_complex=stream)
    modcods = list(debug.get("modcod_list") or [])
    counts = dict(debug.get("modcod_counts") or {})
    expected = {"QPSK 1/4", "8PSK 3/5", "16APSK 2/3"}
    ok = (
        standard == "DVB-S2"
        and expected.issubset(set(modcods))
        and all(int(counts.get(item, 0)) >= 1 for item in expected)
        and int(debug.get("n_pls_accepted", 0)) >= 3
    )
    print(
        f"  {'OK' if ok else 'ÉCHEC'}    liste={modcods} "
        f"comptes={counts} acceptés={debug.get('n_pls_accepted')}"
    )
    return ok


def check_dummy_in_list() -> bool:
    print("\n=== Liste : trames normales + dummy ===")
    stream = np.concatenate([
        _frame(1, seed=20),
        _dummy_frame(),
        _frame(1, seed=21),
        _dummy_frame(),
    ])
    detector = DVB_Detector(pfa=1e-6)
    _standard, _name, _pilots, debug = detector.detect(iq_complex=stream)
    modcods = list(debug.get("modcod_list") or [])
    counts = dict(debug.get("modcod_counts") or {})
    ok = (
        "DUMMY" in modcods
        and "QPSK 1/4" in modcods
        and int(counts.get("DUMMY", 0)) >= 1
        and int(counts.get("QPSK 1/4", 0)) >= 1
    )
    print(
        f"  {'OK' if ok else 'ÉCHEC'}    liste={modcods} "
        f"comptes={counts}"
    )
    return ok


def check_s2x_vcm_list() -> bool:
    print("\n=== DVB-S2X : trois MODCOD dans le même flux ===")
    frames = [
        _frame(132, seed=50, standard="DVB-S2X"),  # QPSK 13/45
        _frame(142, seed=51, standard="DVB-S2X"),  # 8PSK 23/36
        _frame(148, seed=52, standard="DVB-S2X"),  # 16APSK 1/2-L
    ]
    stream = np.concatenate(frames)
    detector = DVB_Detector(pfa=1e-6)
    standard, name, pilots, debug = detector.detect(iq_complex=stream)
    modcods = list(debug.get("modcod_list") or [])
    expected = {"QPSK 13/45", "8PSK 23/36", "16APSK 1/2-L"}
    ok = (
        standard == "DVB-S2X"
        and expected.issubset(set(modcods))
        and int(debug.get("n_pls_accepted", 0)) >= 3
    )
    print(
        f"  {'OK' if ok else 'ÉCHEC'}    liste={modcods} "
        f"acceptés={debug.get('n_pls_accepted')}"
    )
    return ok


def check_s2x_dummy() -> bool:
    print("\n=== DVB-S2X : trames dummy PLS 0 ===")
    stream = np.concatenate([
        _dummy_frame(standard="DVB-S2X"),
        _dummy_frame(standard="DVB-S2X"),
    ])
    detector = DVB_Detector(pfa=1e-6)
    standard, name, pilots, debug = detector.detect(iq_complex=stream)
    best = debug.get("best") or {}
    modcods = list(debug.get("modcod_list") or [])
    counts = dict(debug.get("modcod_counts") or {})
    ok = (
        standard == "DVB-S2X"
        and name == "DUMMY"
        and best.get("dummy") is True
        and int(best.get("expected_frame_len", 0)) == DUMMY_FRAME_LEN
        and "DUMMY" in modcods
        and int(counts.get("DUMMY", 0)) >= 1
    )
    print(
        f"  {'OK' if ok else 'ÉCHEC'}    norme={standard} modcod={name} "
        f"liste={modcods} comptes={counts}"
    )
    return ok


def check_frame_inventory() -> bool:
    print("\n=== Inventaire des trames (SOF, longueur, pilotes) ===")
    frames = [
        _frame(1, seed=60, pilots=1),    # QPSK 1/4 avec pilotes
        _frame(12, seed=61),             # 8PSK 3/5 sans pilotes
        _dummy_frame(),                  # dummy
        _frame(1, seed=62, pilots=1),    # QPSK 1/4 avec pilotes
    ]
    raw_frames = [
        ("QPSK 1/4", "normal", True, int(frames[0].size)),
        ("8PSK 3/5", "normal", False, int(frames[1].size)),
        ("DUMMY", "dummy", False, int(DUMMY_FRAME_LEN)),
        ("QPSK 1/4", "normal", True, int(frames[3].size)),
    ]
    stream = np.concatenate(frames)
    detector = DVB_Detector(pfa=1e-6)
    _standard, _name, _pilots, debug = detector.detect(iq_complex=stream)
    inventory = list(debug.get("frames") or [])

    expected_starts = []
    offset = 0
    for _modcod, _type, _pilots_flag, length in raw_frames:
        expected_starts.append(offset)
        offset += length

    ok = (
        len(inventory) == len(raw_frames)
        and int(debug.get("n_frames", -1)) == len(raw_frames)
        and int(debug.get("n_dummy_frames", -1)) == 1
        and abs(float(debug.get("dummy_frame_ratio", -1.0)) - 0.25) < 1e-12
    )
    if ok:
        for item, (modcod, ftype, pilots, length), start in zip(
            inventory, raw_frames, expected_starts
        ):
            ok = ok and (
                int(item.get("sof_symbol_index", -1)) == start
                and int(item.get("frame_len_symbols", -1)) == length
                and item.get("modcod") == modcod
                and item.get("frame_type") == ftype
                and bool(item.get("pilots")) is bool(pilots)
                and int(item.get("frame_len_symbols", 0)) > HEADER_LEN
            )
            if not ok:
                break
    print(
        f"  {'OK' if ok else 'ÉCHEC'}    {len(inventory)} trame(s) : "
        + ", ".join(
            f"{f.get('modcod')}@{f.get('sof_symbol_index')}"
            f"/{f.get('frame_len_symbols')}"
            f"{' pilotes' if f.get('pilots') else ''}"
            for f in inventory
        )
    )
    return ok


def check_majority_flags() -> bool:
    print("\n=== PLS majoritaire et flags DUMMY / MULTI ===")
    detector = DVB_Detector(pfa=1e-6)

    multi_stream = np.concatenate([
        _frame(1, seed=70),
        _frame(12, seed=71),
        _frame(1, seed=72),
        _dummy_frame(),
    ])
    _s, _n, _p, multi_debug = detector.detect(iq_complex=multi_stream)
    multi_major = dict(multi_debug.get("majority_pls") or {})

    dummy_stream = np.concatenate([
        _frame(1, seed=73),
        _dummy_frame(),
    ])
    _s, _n, _p, dummy_debug = detector.detect(iq_complex=dummy_stream)
    dummy_major = dict(dummy_debug.get("majority_pls") or {})

    pure_stream = np.concatenate([
        _frame(1, seed=74),
        _frame(1, seed=75),
    ])
    _s, _n, _p, pure_debug = detector.detect(iq_complex=pure_stream)

    all_dummy_stream = np.concatenate([
        _dummy_frame(),
        _dummy_frame(),
    ])
    _s, _n, _p, all_dummy_debug = detector.detect(
        iq_complex=all_dummy_stream
    )
    all_dummy_major = dict(
        all_dummy_debug.get("majority_pls") or {}
    )

    ok = (
        multi_major.get("modcod") == "QPSK 1/4"
        and int(multi_major.get("count", 0)) == 2
        and multi_debug.get("dummy_present") is True
        and multi_debug.get("multi_pls") is True
        and dummy_major.get("modcod") == "QPSK 1/4"
        and dummy_debug.get("dummy_present") is True
        and dummy_debug.get("multi_pls") is False
        and pure_debug.get("dummy_present") is False
        and pure_debug.get("multi_pls") is False
        and all_dummy_major.get("modcod") == "DUMMY"
        and all_dummy_debug.get("dummy_present") is True
        and all_dummy_debug.get("multi_pls") is False
        and int(multi_debug.get("n_dummy_frames", -1)) == 1
        and int(multi_debug.get("n_frames", -1)) == 4
        and abs(float(multi_debug.get("dummy_frame_ratio", -1.0)) - 0.25) < 1e-12
        and abs(float(dummy_debug.get("dummy_frame_ratio", -1.0)) - 0.5) < 1e-12
        and abs(float(pure_debug.get("dummy_frame_ratio", -1.0))) < 1e-12
        and abs(float(all_dummy_debug.get("dummy_frame_ratio", -1.0)) - 1.0) < 1e-12
    )
    print(
        f"  {'OK' if ok else 'ÉCHEC'}    multi={multi_major.get('modcod')}"
        f"×{multi_major.get('count')} dummy={multi_debug.get('dummy_present')}"
        f" multi_flag={multi_debug.get('multi_pls')} ; "
        f"dummy seul={dummy_major.get('modcod')}"
        f" multi_flag={dummy_debug.get('multi_pls')} ; "
        f"pur={pure_debug.get('dummy_present')}/"
        f"{pure_debug.get('multi_pls')} ; "
        f"100% dummy={all_dummy_major.get('modcod')}"
    )
    return ok


def check_frames_json() -> bool:
    print("\n=== Fichier JSON des trames par porteuse ===")
    directory = tempfile.mkdtemp(prefix="dvb_frames_")
    symbols_dir = os.path.join(directory, "symbols")
    os.makedirs(symbols_dir, exist_ok=True)
    frames = [
        _frame(1, seed=80, pilots=1),
        _frame(1, seed=81, pilots=1),
        _dummy_frame(),
    ]
    np.concatenate(frames).astype(np.complex64).tofile(
        os.path.join(symbols_dir, "carrier_00.iq")
    )
    data: Dict[str, Any] = {
        "source": {"f0_hz": 0.0, "sample_rate_hz": 1.0e6},
        "carriers": [{
            "id": 0,
            "measured_modulation": "QPSK",
            "measured_symbol_rate_hz": 1.0e6,
            "demodulation": {"symbols_file": "symbols/carrier_00.iq"},
        }],
    }
    carriers, metadata = Dvb.detect_carriers_dvb(
        data, directory, progress=False, dvbs=False
    )
    carrier = carriers[0]
    rel_path = carrier.get("dvb_frames_file")
    frames_path = (
        os.path.join(directory, str(rel_path)) if rel_path else None
    )
    payload = None
    if frames_path and os.path.isfile(frames_path):
        with open(frames_path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)

    expected_starts = [0, int(frames[0].size),
                       int(frames[0].size + frames[1].size)]
    expected_lens = [int(frames[0].size), int(frames[1].size),
                     int(DUMMY_FRAME_LEN)]
    expected_pilots = [True, True, False]
    stored = (payload or {}).get("frames") or []
    ok = (
        payload is not None
        and int(payload.get("carrier_id", -1)) == 0
        and payload.get("standard") == "DVB-S2"
        and int(payload.get("n_frames", 0)) == len(frames)
        and len(stored) == len(frames)
        and carrier.get("dvb_majority_modcod") == "QPSK 1/4"
        and carrier.get("dvb_dummy_present") is True
        and carrier.get("dvb_multi_pls") is False
        and int(metadata.get("n_frames_files", 0)) == 1
        and int(carrier.get("dvb_n_dummy_frames", -1)) == 1
        and int(carrier.get("dvb_n_frames", -1)) == 3
        and abs(float(carrier.get("dvb_dummy_frame_ratio", -1.0)) - (1.0 / 3.0)) < 1e-12
        and carrier.get("dvb_null_packet_ratio") is None
    )
    if ok:
        for item, start, length, pilots in zip(
            stored, expected_starts, expected_lens, expected_pilots
        ):
            ok = ok and (
                int(item.get("sof_symbol_index", -1)) == start
                and int(item.get("frame_len_symbols", -1)) == length
                and bool(item.get("pilots")) is pilots
            )
    print(
        f"  {'OK' if ok else 'ÉCHEC'}    fichier={rel_path} "
        f"trames={len(stored)} majoritaire="
        f"{carrier.get('dvb_majority_modcod')} "
        f"dummy={carrier.get('dvb_dummy_present')} "
        f"multi={carrier.get('dvb_multi_pls')}"
    )
    return ok


def check_integration() -> bool:
    print("\n=== Intégration detect_carriers_dvb ===")
    directory = tempfile.mkdtemp(prefix="dvb_list_")
    symbols_dir = os.path.join(directory, "symbols")
    os.makedirs(symbols_dir, exist_ok=True)
    stream = np.concatenate([
        _frame(1, seed=30),
        _frame(12, seed=31),
        _frame(18, seed=32),
    ])
    stream.astype(np.complex64).tofile(
        os.path.join(symbols_dir, "carrier_00.iq")
    )
    data: Dict[str, Any] = {
        "source": {"f0_hz": 0.0, "sample_rate_hz": 1.0e6},
        "carriers": [{
            "id": 0,
            "measured_modulation": "QPSK",
            "measured_symbol_rate_hz": 1.0e6,
            "demodulation": {"symbols_file": "symbols/carrier_00.iq"},
        }],
    }
    carriers, metadata = Dvb.detect_carriers_dvb(
        data, directory, progress=False, dvbs=False
    )
    carrier = carriers[0]
    modcods = carrier.get("dvb_modcod_list") or []
    expected = {"QPSK 1/4", "8PSK 3/5", "16APSK 2/3"}
    ok = (
        carrier.get("is_dvb") is True
        and expected.issubset(set(modcods))
        and carrier.get("dvb_multi_modcod") is True
        and carrier.get("dvb_multi_pls") is True
        and carrier.get("dvb_dummy_present") is False
        and int(metadata.get("n_multi_modcod", 0)) == 1
    )
    print(
        f"  {'OK' if ok else 'ÉCHEC'}    liste={modcods} "
        f"multi={carrier.get('dvb_multi_pls')} "
        f"n_multi={metadata.get('n_multi_modcod')}"
    )
    return ok


def main() -> int:
    print("=" * 74)
    print("test_dvb_modcod_list.py — inventaire MODCOD / VCM / dummy")
    print("=" * 74)
    checks = [
        ("indexation MODCOD", check_modcod_indexing()),
        ("liste VCM", check_vcm_list()),
        ("dummy dans la liste", check_dummy_in_list()),
        ("liste VCM S2X", check_s2x_vcm_list()),
        ("dummy S2X", check_s2x_dummy()),
        ("inventaire des trames", check_frame_inventory()),
        ("flags majoritaire", check_majority_flags()),
        ("fichier JSON des trames", check_frames_json()),
        ("intégration", check_integration()),
    ]
    failures = [name for name, ok in checks if not ok]
    print("\n" + "=" * 74)
    if failures:
        print(f"RÉSULTAT : {len(failures)} échec(s) — {', '.join(failures)}")
        return 1
    print("RÉSULTAT : liste des MODCOD et dummy conforme.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
