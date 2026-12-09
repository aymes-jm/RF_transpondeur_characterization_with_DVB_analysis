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
- l'intégration `dvb_detect.detect_carriers_dvb` expose
  `dvb_modcod_list`, `dvb_modcod_counts` et `dvb_multi_modcod`.

Exécution :
    python3 test_dvb_modcod_list.py
"""

from __future__ import annotations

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
    frame_length,
    modulate_plheader,
)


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
        _frame(0, seed=10),    # QPSK 1/4
        _frame(11, seed=11),   # 8PSK 3/5
        _frame(17, seed=12),   # 16APSK 2/3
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
        _frame(0, seed=20),
        _dummy_frame(),
        _frame(0, seed=21),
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


def check_integration() -> bool:
    print("\n=== Intégration detect_carriers_dvb ===")
    directory = tempfile.mkdtemp(prefix="dvb_list_")
    symbols_dir = os.path.join(directory, "symbols")
    os.makedirs(symbols_dir, exist_ok=True)
    stream = np.concatenate([
        _frame(0, seed=30),
        _frame(11, seed=31),
        _frame(17, seed=32),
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
        and int(metadata.get("n_multi_modcod", 0)) == 1
    )
    print(
        f"  {'OK' if ok else 'ÉCHEC'}    liste={modcods} "
        f"multi={carrier.get('dvb_multi_modcod')} "
        f"n_multi={metadata.get('n_multi_modcod')}"
    )
    return ok


def main() -> int:
    print("=" * 74)
    print("test_dvb_modcod_list.py — inventaire MODCOD / VCM / dummy")
    print("=" * 74)
    checks = [
        ("liste VCM", check_vcm_list()),
        ("dummy dans la liste", check_dummy_in_list()),
        ("liste VCM S2X", check_s2x_vcm_list()),
        ("dummy S2X", check_s2x_dummy()),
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
